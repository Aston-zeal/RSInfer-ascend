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


def attend_groups(query, cache, page_map, groups, token_count, *, grouped):
    """Attend to ordered four-token groups; token_count trims the last incomplete group."""
    pages, page_size, pair, kv_heads, dim = cache.shape
    if (
        not pages
        or page_size % 4
        or pair != 2
        or not cache.is_contiguous()
        or query.ndim != 3
        or query.shape[0] != 1
        or query.shape[-1] != dim
        or query.shape[1] % kv_heads
        or page_map.ndim != 1
        or groups.ndim != 1
        or not (4 * (groups.numel() - 1) < token_count <= 4 * groups.numel())
    ):
        raise ValueError("invalid single-row grouped-attention layout")
    if grouped:
        per_page = page_size // 4
        physical = (
            page_map.index_select(0, groups // per_page) * per_page + groups % per_page
        )
        rows = (
            cache.view(-1, 4, 2, kv_heads, dim)
            .index_select(0, physical)
            .flatten(0, 1)[:token_count]
        )
    else:
        slots = (groups[:, None] * 4 + torch.arange(4, device=groups.device)).flatten()[
            :token_count
        ]
        physical = page_map[slots // page_size].long() * page_size + slots % page_size
        rows = cache.flatten(0, 1)[physical]
    key, value = rows.unbind(1)
    return torch.nn.functional.scaled_dot_product_attention(
        query.reshape(kv_heads, -1, dim),
        key.transpose(0, 1),
        value.transpose(0, 1),
        scale=dim**-0.5,
    ).reshape_as(query)


def register_group_attention(register):
    name, ref = "qsa.group_attention@1", "reference.qsa_token_gather"
    register(
        Definition(
            name,
            "Single-row sparse attention over four-token groups in a paired KV page pool",
            ref,
        )
    )
    register(
        Implementation(
            Solution(ref, name, __name__ + ":attend_groups"),
            partial(attend_groups, grouped=False),
        )
    )
    register(
        Implementation(
            Solution(
                "ascend.qsa_group_gather",
                name,
                __name__ + ":attend_groups",
                requires=["npu"],
                shapes={
                    "page_size": [128],
                    "dim": [256],
                    "kv_heads": [2],
                    "heads": [24],
                    "bf16": [1],
                },
            ),
            partial(attend_groups, grouped=True),
        )
    )
