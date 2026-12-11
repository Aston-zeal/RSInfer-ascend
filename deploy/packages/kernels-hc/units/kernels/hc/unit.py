"""HyperConnection mix with branch-wise normalization and block injection logits."""
from functools import partial
from importlib import import_module

import torch.nn.functional as F

from .output_head import output_logits

from core.contracts.kernels import Definition, Implementation, Solution


def reference_mix(x, norm, up, down_inject, streams, eps):
    groups = x.unflatten(-1, (streams, -1)).float()
    inv = (groups.square().mean(-1, keepdim=True) + eps).rsqrt()
    normalized = ((groups * inv).flatten(-2) * (1 + norm.float())).to(x.dtype)
    down, inject = down_inject.split((up.shape[1], streams))
    low = F.linear(normalized, down)
    injection = F.linear(normalized, inject)
    low = F.silu(low.float() / streams).to(x.dtype)
    gate = F.linear(low, up).float().sigmoid()
    block = (normalized.float() * gate).unflatten(-1, (streams, -1)).mean(-2).to(x.dtype)
    return block, x, injection


def cloud_mix(x, norm, up, down_inject, streams, eps, *, op):
    return op(x, norm, up, None, down_inject, True, streams, eps, weights_packed=0)


def reference_combine(residual, block, injection, streams):
    gate = 2 * (injection.float() / streams).sigmoid()
    grouped = residual.unflatten(-1, (streams, -1)).float()
    return (grouped + gate.unsqueeze(-1) * block.float().unsqueeze(-2)).flatten(-2).to(residual.dtype)


class Unit:
    def __init__(self, ctx, config):
        ctx.provide("hc.output_logits@1", output_logits)
        name, ref = "hc.mix@1", "reference.hc_mix"
        register = partial(ctx.register, "kernels.catalog@1")
        register(Definition(name, "Mix BF16 residual streams and return block input, residual and injection", ref))
        register(Implementation(Solution(ref, name, __name__ + ":reference_mix"), reference_mix))
        combine = "hc.combine@1"
        register(Definition(combine, "Inject a BF16 block output into the residual streams", "reference.hc_combine"))
        register(Implementation(Solution("reference.hc_combine", combine, __name__ + ":reference_combine"),
                                reference_combine))
        npu = any("npu" in dev.capabilities for dev in ctx.platform.devices())
        if npu and config.get("hc.cloud_combine"):
            op = import_module("cloud_ops_turbo").cloud_combine
            register(Implementation(Solution("ascend.cloud_hc_combine", combine, "cloud_ops_turbo:cloud_combine",
                                             requires=["npu"], shapes={"streams":[4], "hidden":[2560], "bf16":[1]}), op))
        if config["hc.cloud_mix"] and npu:
            op = import_module("cloud_ops_turbo").cloud_mix
            register(Implementation(Solution("ascend.cloud_hc_mix", name, __name__ + ":cloud_mix", requires=["npu"],
                                             shapes={"streams": [4], "hidden": [2560], "rank": [320], "bf16": [1]}),
                                    partial(cloud_mix, op=op)))
