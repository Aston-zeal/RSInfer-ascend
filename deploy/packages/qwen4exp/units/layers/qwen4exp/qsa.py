"""Qwen4Exp QSA layer orchestration over public catalog definitions and paged state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from . import qsa_decode_batch


@dataclass(frozen=True)
class QsaMetadata:
    req_to_token: torch.Tensor
    token_slots: torch.Tensor
    token_rows: torch.Tensor
    positions: torch.Tensor
    phase: str
    layout: tuple[dict[str, int], ...] = ()
    """Per request: its row, the step tokens' offset into the packed order, their count and start
    position — the host values the batched arm needs so it never reads a device scalar back."""
    group_ends: torch.Tensor | None = None
    decode_cache: dict[Any, Any] = field(default_factory=dict, compare=False)


def _flat_pool(pool: torch.Tensor) -> torch.Tensor:
    """Slots are the rows the kernel sees.

    ``kv.paged`` binds ``[(pages + 1) * entries, *tail]`` (``state.kv_paged`` declares a page as
    ``entries`` rows and allocates them flat), so the buffer already is slot-major and must not be
    flattened again - doing so merged the KV-head axis into the rows and handed a ``[kv_heads,
    dim]`` value to a ``[dim]`` row copy (the NPU reported it as an aclnnInplaceCopy broadcast
    error). A four-dimensional ``[items + 1, page, *tail]`` buffer (the shape older stores and the
    test doubles use) is item-major and still needs the flatten."""
    return pool.flatten(0, 1) if pool.ndim == 4 else pool


class QsaLayer:
    NATIVE_ATTENTION = "qwen4exp.qsa_attention_batched@1"
    REFERENCE_ATTENTION = "qwen4exp.qsa_attention@1"
    CACHE_UPDATE = "qwen4exp.qsa_cache_update@1"
    BATCH_SPLIT = "qsa.group_attention_batch_split@1"
    GATE = "qwen4exp.qsa_gate@1"

    def __init__(self, catalog: Any, kernels: Any, states: Any, text: Any, *, native: bool,
                 native_attention: bool = False, batch_kernel: bool = False,
                 page_size: int = 128, batch: int = 32, bf16: bool = True,
                 gate_fused: bool = False, metadata_fast: bool = False) -> None:
        self.catalog, self.kernels, self.states, self.text = catalog, kernels, states, text
        self.native = native
        self.gate_fused, self.metadata_fast = gate_fused, metadata_fast
        self.native_attention = native_attention
        """The opt-in batched QSA attention arm (``qwen4exp.qsa_native``); the default keeps the
        per-token reference transaction so a staged baseline keeps its solution identity."""
        self.batch_kernel = batch_kernel
        """Decode on the split-pool batch kernel (``qwen4exp.qsa_batch_kernel``); prefill keeps
        the t34 chunked masked arm, and the flag requires ``qwen4exp.qsa_native``."""
        self.page_size, self.batch, self.bf16 = page_size, batch, bf16
        """The worker's real page geometry, largest scheduler plan and QSA activation/KV dtype.
        Catalog selection happens before a step, so ``batch`` is the plan's upper bound, not a
        fabricated per-chunk width; values outside the registered caps fall back explicitly."""
        self.metadata: QsaMetadata | None = None

    def prepare(self, batch: Any, plan: Any, key: Any) -> None:
        table = batch.binding.buffers()["req_to_token"]
        device = table.device
        rows = [int(v) for v in plan.rows.values()]
        counts = [int(v) for v in plan.num_tokens.values()]
        starts = [int(v) for v in plan.positions.values()]
        layout: list[dict[str, int]] = []
        offset = 0
        for row, count, start in zip(rows, counts, starts, strict=True):
            # ``row + 1``: the batch's ``req_to_token`` has a padding row at index 0, like
            # ``token_rows``, and the batched kernel indexes the table with that value.
            if self.batch_kernel and plan.phase == "decode" and count > 1:
                # Each candidate sees its own causal prefix in the same paged row.
                layout.extend({"row": row + 1, "begin": offset + i, "tokens": 1, "start": start + i}
                              for i in range(count))
            else:
                layout.append({"row": row + 1, "begin": offset, "tokens": count, "start": start})
            offset += count
        ends = None
        if (self.metadata_fast and self.batch_kernel and plan.phase == "decode"
                and 0 < offset <= 32 and all(counts)):
            # Decode layout already has a host entry per candidate, including MTP.
            token_rows, positions = torch.tensor(
                [[item["row"] for item in layout], [item["start"] for item in layout]],
                device=device, dtype=torch.long).unbind()
            ends = torch.tensor([i for i, item in enumerate(layout)
                                 if (item["start"] + 1) % self.text.indexer_compress == 0],
                                device=device, dtype=torch.long)
        else:
            token_rows = torch.repeat_interleave(
                torch.tensor(rows, device=device, dtype=torch.long) + 1,
                torch.tensor(counts, device=device, dtype=torch.long),
            )
            positions = torch.cat([
                torch.arange(start, start + count, device=device, dtype=torch.long)
                for start, count in zip(starts, counts, strict=True)
            ])
        self.metadata = QsaMetadata(
            table, table[token_rows, positions].long(), token_rows, positions,
            "decode" if plan.phase == "decode" else "prefill", tuple(layout), ends,
        )

    def resolve(self, states: Sequence[Any]) -> dict[str, Any]:
        shape = {"hidden": self.text.hidden, "bf16": int(self.text.mamba_ssm_dtype == "float32")}
        attention = self.NATIVE_ATTENTION if self.native_attention else self.REFERENCE_ATTENTION
        calls = {
            "prefill": {"qwen4exp.project@1": shape, "qwen4exp.qsa_prolog@1": shape, attention: shape},
            "decode": {"qwen4exp.project@1": shape, "qwen4exp.qsa_prolog@1": shape,
                       (self.CACHE_UPDATE if self.batch_kernel else attention): shape},
        }
        if self.batch_kernel:
            # The native split solution declares every one of these dimensions. Keep the flag
            # independent of mamba_ssm_dtype: QSA W8A8 projections and its KV pools are BF16 even
            # though the recurrent GDN state is FP32. ``budget + 1`` includes the incomplete tail
            # group that decode_batch.build appends after the selected complete groups.
            calls["decode"][self.BATCH_SPLIT] = {
                **shape,
                "page_size": self.page_size,
                "dim": self.text.head_dim,
                "kv_heads": self.text.kv_heads,
                "heads": self.text.heads,
                "bf16": int(self.bf16),
                "batch": self.batch,
                "max_groups": self.text.indexer_budget + 1,
            }
        if self.gate_fused:
            for table in calls.values():
                table[self.GATE] = {"bf16": int(self.bf16)}
        if self.native:
            for table in calls.values():
                table["qsa.w8a8_projections@1"] = shape
        return self.kernels.resolve(calls)

    def _decode_batch(self, m: QsaMetadata, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      index_q: torch.Tensor, index_k: torch.Tensor, pools: Sequence[torch.Tensor],
                      cache: Mapping[str, torch.Tensor], weights: Mapping[str, torch.Tensor], text: Any,
                      rope: dict[str, Any]) -> torch.Tensor:
        """Decode: the shared cache transaction, then the split-pool batch kernel per <=32 rows.

        Prefill (many tokens per request) stays on the t34 chunked masked path: the batch kernel
        is decode-only. A batch larger than the kernel's 32-request cap is chunked here, so the
        path never falls back to per-request attention.
        """
        if m.phase != "decode":
            return self.kernels(m.phase, self.NATIVE_ATTENTION)(
                q, k, v, index_q, index_k, pools, m.req_to_token, m.token_slots, m.token_rows, m.positions,
                index_q_norm=weights["self_attn.indexer.q_layernorm.weight"],
                index_k_norm=weights["self_attn.indexer.k_layernorm.weight"], eps=text.eps, rope=rope,
                rotary_dim_source=text.head_dim, compress=text.indexer_compress, budget=text.indexer_budget,
                layout=m.layout,
            )
        # The deployed flat [slots, kv_heads, head_dim] pool has no page axis.
        page_size = int(cache["k"].shape[1]) if cache["k"].ndim == 4 else self.page_size
        self.kernels(m.phase, self.CACHE_UPDATE)(
            q, k, v, index_q, index_k, pools, m.req_to_token, m.token_slots, m.token_rows, m.positions,
            index_q_norm=weights["self_attn.indexer.q_layernorm.weight"],
            index_k_norm=weights["self_attn.indexer.k_layernorm.weight"], eps=text.eps, rope=rope,
            rotary_dim_source=text.head_dim, compress=text.indexer_compress, budget=text.indexer_budget,
            layout=m.layout, **({"group_ends": m.group_ends} if m.group_ends is not None else {}),
        )
        # Reuse causal indices across layers only when every complete group fits.
        # Keep the split kernel's 3D SDPA layout, including four-token tail padding.
        if (m.group_ends is not None and text.indexer_compress == 4 and page_size % 4 == 0
                and 0 < q.shape[0] <= 32 and max(r["start"] for r in m.layout) < min(8192, 4 * text.indexer_budget)):
            n, heads, dim = q.shape
            kv = k.shape[1]
            if "dense" not in m.decode_cache:
                width = (max(r["start"] for r in m.layout) // 4 + 1) * 4
                cols = torch.arange(width, device=q.device)
                valid = cols[None, :] <= m.positions[:, None]
                pages = m.req_to_token[m.token_rows[:, None], (cols // page_size * page_size)[None, :]].long()
                slots = pages // page_size * page_size + cols % page_size
                padding = cols[None, :] >= (m.positions[:, None] // 4 + 1) * 4
                mask = valid[:, None, None, :].expand(n, kv, heads // kv, width).reshape(n * kv, heads // kv, width)
                m.decode_cache["dense"] = slots.masked_fill(padding, 0), mask, padding
            slots, mask, padding = m.decode_cache["dense"]

            def gather(pool: torch.Tensor) -> torch.Tensor:
                raw = pool[slots].masked_fill(padding[:, :, None, None], 0)
                return raw.transpose(1, 2).reshape(n * kv, -1, dim)

            return torch.nn.functional.scaled_dot_product_attention(
                q.reshape(n * kv, -1, dim), gather(pools[0]), gather(pools[1]),
                attn_mask=mask, scale=dim ** -0.5,
            ).reshape_as(q)
        key_flat, value_flat = pools[0], pools[1]
        case = {
            "q": q, "index_q": index_q, "compressed": pools[3],
            "req_to_token": m.req_to_token, "token_rows": m.token_rows,
            "key_flat": key_flat, "value_flat": value_flat, "layout": m.layout,
        }
        meta = qsa_decode_batch.build(case, page_size=page_size, budget=text.indexer_budget,
                                      compress=text.indexer_compress,
                                      step_cache=m.decode_cache if m.group_ends is not None else None)
        # Sparse groups depend on the layer. Only the offsets, padding and mask are shared.
        if (m.group_ends is not None and text.indexer_compress == 4 and page_size % 4 == 0
                and 0 < q.shape[0] <= 4 and text.indexer_budget <= 2048
                and min(r["start"] for r in m.layout) >= 4 * text.indexer_budget):
            n, heads, dim = q.shape
            kv = k.shape[1]
            if "sparse" not in m.decode_cache:
                width = meta["max_groups"]
                offsets = torch.tensor(meta["offsets"][:-1], device=q.device)
                lengths = torch.tensor(meta["token_counts"], device=q.device)
                col = torch.arange(width, device=q.device)
                pad = col[None, :] * 4 >= lengths[:, None]
                ids = (offsets[:, None] + col[None, :]).masked_fill(pad, 0)
                valid = torch.arange(width * 4, device=q.device)[None, :] < lengths[:, None]
                mask = valid[:, None, None, :].expand(n, kv, heads // kv, width * 4)
                m.decode_cache["sparse"] = (ids, mask.reshape(n * kv, heads // kv, width * 4),
                                            pad.repeat_interleave(4, dim=1), torch.arange(4, device=q.device))
            ids, mask, pad, cols = m.decode_cache["sparse"]
            groups = meta["groups"][ids]
            starts = m.req_to_token[m.token_rows[:, None], groups * 4].long()
            slots = (starts[:, :, None] + cols).flatten(1)

            def gather_sparse(pool: torch.Tensor) -> torch.Tensor:
                raw = pool[slots].masked_fill(pad[:, :, None, None], 0)
                return raw.transpose(1, 2).reshape(n * kv, -1, dim)

            return torch.nn.functional.scaled_dot_product_attention(
                q.reshape(n * kv, -1, dim), gather_sparse(key_flat), gather_sparse(value_flat),
                attn_mask=mask, scale=dim ** -0.5,
            ).reshape_as(q)
        return qsa_decode_batch.attend(case, meta, self.kernels(m.phase, self.BATCH_SPLIT),
                                       page_size=page_size)

    def _project(self, phase: str, x: torch.Tensor, weights: list[torch.Tensor],
                 scales: list[torch.Tensor | None], widths: list[int]) -> tuple[torch.Tensor, ...]:
        if self.native and all(w.dtype == torch.int8 for w in weights):
            if any(scale is None for scale in scales):
                raise ValueError("native QSA W8A8 projections need a per-channel scale for every bank")
            banks = [(weight, scale) for weight, scale in zip(weights, scales) if scale is not None]
            separate = [(weight.t().contiguous(), scale) for weight, scale in banks]
            project = self.kernels(phase, "qsa.w8a8_projections@1")
            packed = None
            if getattr(project, "requires_packed_bank", True):
                packed = (torch.cat([weight for weight, _ in banks]).t().contiguous(),
                          torch.cat([scale for _, scale in banks]))
            return project(x, separate, packed, widths)
        return self.kernels(phase, "qwen4exp.project@1")(x, weights, scales, widths)

    def forward(self, layer: int, x: torch.Tensor, positions: torch.Tensor,
                weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
        m = self.metadata
        if m is None:
            raise RuntimeError("QSA layer ran before prepare")
        text = self.text
        names = ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")
        banks = [weights["self_attn." + name + ".weight"] for name in names]
        scales = [weights.get("self_attn." + name + ".weight_scale") for name in names]
        widths = [text.q_projection_width, text.kv_projection_width, text.kv_projection_width,
                  text.indexer_projection_width]
        qg, k, v, index = self._project(m.phase, x, banks, scales, widths)
        rope = {
            "rope_theta": text.mtp.rope_theta if layer >= text.layers else text.rope.theta,
            "partial_rotary_factor": text.rope.partial_factor,
            "mrope_section": text.rope.mrope_section,
            "mrope_interleaved": text.rope.interleaved,
        }
        q, k, v, gate, iq, ik = self.kernels(m.phase, "qwen4exp.qsa_prolog@1")(
            qg, k, v, index, positions,
            weights["self_attn.q_norm.weight"], weights["self_attn.k_norm.weight"],
            weights["self_attn.indexer.q_layernorm.weight"], weights["self_attn.indexer.k_layernorm.weight"],
            heads=text.heads, kv_heads=text.kv_heads, head_dim=text.head_dim,
            index_heads=text.indexer_heads, index_dim=text.indexer_dim, eps=text.eps, rope=rope,
            rotary_dim_source=text.head_dim,
        )
        cache = self.states.bind(layer).buffers()
        pools = tuple(_flat_pool(cache[name]) for name in ("k", "v", "index_raw", "index_compressed"))
        if self.batch_kernel:
            attended = self._decode_batch(m, q, k, v, iq, ik, pools, cache, weights, text, rope)
        else:
            attention = self.NATIVE_ATTENTION if self.native_attention else self.REFERENCE_ATTENTION
            attended = self.kernels(m.phase, attention)(
                q, k, v, iq, ik, pools, m.req_to_token, m.token_slots, m.token_rows, m.positions,
                index_q_norm=weights["self_attn.indexer.q_layernorm.weight"],
                index_k_norm=weights["self_attn.indexer.k_layernorm.weight"], eps=text.eps, rope=rope,
                rotary_dim_source=text.head_dim, compress=text.indexer_compress, budget=text.indexer_budget,
                layout=m.layout,
            )
        flat = (self.kernels(m.phase, self.GATE)(attended.flatten(1), gate.flatten(1))
                if self.gate_fused else attended.flatten(1) * gate.flatten(1).sigmoid())
        out_w = weights["self_attn.o_proj.weight"]
        out_s = weights.get("self_attn.o_proj.weight_scale")
        if self.native and out_w.dtype == torch.int8:
            if out_s is None:
                raise ValueError("native QSA W8A8 output projection needs a per-channel scale")
            # O has a different input width (6144); deliberately resolve it independently of QKV.
            packed = (out_w.t().contiguous(), out_s)
            return self.catalog.call("qsa.w8a8_projections@1", {"hidden": flat.shape[-1], "bf16": 1},
                                     flat, [packed], packed, [text.hidden])[0]
        return self.kernels(m.phase, "qwen4exp.project@1")(flat, [out_w], [out_s], [text.hidden])[0]
