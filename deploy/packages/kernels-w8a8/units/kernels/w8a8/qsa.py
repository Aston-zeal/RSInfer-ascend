"""Symmetric W8A8 QSA projections with a shared activation quantizer."""

from functools import partial
from importlib import import_module

import torch

from core.contracts.kernels import Definition, Implementation, Solution


def project(x, separate, packed, widths, *, fused, ops):
    q, step = ops.npu_dynamic_quant(x)

    def mm(weight, scale):
        return ops.npu_quant_matmul(
            q, weight, scale, pertoken_scale=step, output_dtype=torch.bfloat16
        )

    if fused:
        return mm(*packed).split(widths, dim=-1)
    return tuple(mm(w, s) for w, s in separate)


def register_qsa(register):
    name, ref = "qsa.w8a8_projections@1", "reference.qsa_w8a8_split"
    ops = import_module("torch_npu")
    register(
        Definition(name, "Symmetric BF16-to-W8A8 Q, K, V and indexer projections", ref)
    )
    register(
        Implementation(
            Solution(ref, name, __name__ + ":project", requires=["npu"]),
            partial(project, fused=False, ops=ops),
        )
    )
    register(
        Implementation(
            Solution(
                "ascend.qsa_w8a8_packed",
                name,
                __name__ + ":project",
                requires=["npu"],
                shapes={"hidden": [2560], "bf16": [1]},
            ),
            partial(project, fused=True, ops=ops),
        )
    )
