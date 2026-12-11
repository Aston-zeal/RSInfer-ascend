"""HyperConnection mix with branch-wise normalization and block injection logits."""
from functools import partial
from importlib import import_module

import torch.nn.functional as F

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


class Unit:
    def __init__(self, ctx, config):
        name, ref = "hc.mix@1", "reference.hc_mix"
        register = partial(ctx.register, "kernels.catalog@1")
        register(Definition(name, "Mix BF16 residual streams and return block input, residual and injection", ref))
        register(Implementation(Solution(ref, name, __name__ + ":reference_mix"), reference_mix))
        if config["hc.cloud_mix"] and any("npu" in dev.capabilities for dev in ctx.platform.devices()):
            op = import_module("cloud_ops_turbo").cloud_mix
            register(Implementation(Solution("ascend.cloud_hc_mix", name, __name__ + ":cloud_mix", requires=["npu"],
                                             shapes={"streams": [4], "hidden": [2560], "rank": [320], "bf16": [1]}),
                                    partial(cloud_mix, op=op)))
