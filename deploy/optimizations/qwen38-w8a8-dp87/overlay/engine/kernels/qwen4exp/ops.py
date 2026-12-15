"""Pure PyTorch reference operations for Qwen4Exp model/layer contract tests."""

from __future__ import annotations

import math
from importlib import import_module
from typing import Any, Sequence

import torch
import torch.nn.functional as F

_positions = import_module("models.qwen4exp_positions")
apply_rotary = _positions.apply_rotary
rotary_table = _positions.rotary_table


def gemma_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    normalized = x.float() * (x.float().square().mean(-1, keepdim=True) + eps).rsqrt()
    return (normalized * (1 + weight.float())).to(dtype)


GDN_GATE_ACTIVATIONS = ("sigmoid", "silu")
"""``RMSNormGated`` activations the deployment's ``output_gate_type`` can select."""


def gdn_norm(x: torch.Tensor, weight: torch.Tensor, z: torch.Tensor, eps: float,
             activation: str = "sigmoid") -> torch.Tensor:
    """The deployment's ``RMSNormGated`` for the GDN output gate (``norm_before_gate=True``).

    The reference kernel hardcodes ``F.silu``; the Qwen4Exp checkpoint sets
    ``output_gate_type="sigmoid"`` and the reference ``RMSNormGated`` passes it as
    ``activation``, so the gate is ``sigmoid(z)`` in the deployed model. The order matches
    the reference: upcast, RMS normalise, multiply by ``weight`` (not ``1 + weight``), then
    multiply by the activation of ``z``.
    """
    if activation not in GDN_GATE_ACTIVATIONS:
        raise ValueError(f"unsupported GDN output gate activation {activation!r}; "
                         f"expected one of {GDN_GATE_ACTIVATIONS}")
    dtype = x.dtype
    if z.shape != x.shape:
        z = z.reshape(x.shape)
    weight = weight.float()
    xf = x.float()
    zf = z.float()
    rstd = (xf.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    out = xf * rstd * weight
    gate = torch.sigmoid(zf) if activation == "sigmoid" else F.silu(zf)
    return (out * gate).to(dtype)


def dynamic_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = x.float().abs().amax(-1, keepdim=True) / 127
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return (x.float() / scale).round().clamp(-127, 127).to(torch.int8), scale


def project(x: torch.Tensor, weights: Sequence[torch.Tensor], scales: Sequence[torch.Tensor | None],
            widths: Sequence[int]) -> tuple[torch.Tensor, ...]:
    """Reference split projections; INT8 uses integer accumulation before per-channel rescale."""
    if not len(weights) == len(scales) == len(widths) or sum(widths) != sum(w.shape[0] for w in weights):
        raise ValueError("projection widths and weight banks disagree")
    if any(w.shape[1] != x.shape[-1] for w in weights):
        raise ValueError("projection input width mismatch")
    if all(w.dtype != torch.int8 for w in weights):
        return tuple(F.linear(x, w) for w in weights)
    if any(w.dtype != torch.int8 for w in weights) or any(s is None for s in scales):
        raise ValueError("W8A8 projections require INT8 weights and FP32 scales")
    q, token_scale = dynamic_quant(x)
    out = []
    for weight, scale in zip(weights, scales, strict=True):
        assert scale is not None
        if scale.ndim == 2 and scale.shape[1] == 1:
            scale = scale.squeeze(-1)
        if scale.shape != (weight.shape[0],):
            raise ValueError("projection scale must be per output channel")
        # Integer accumulation with the same wrap-around as the INT8 GEMM it stands in for: the
        # dot products of a 2560-wide projection stay far inside INT32.
        acc = torch.matmul(q.to(torch.int32), weight.to(torch.int32).t())
        out.append((acc.float() * token_scale * scale.float()).to(x.dtype))
    return tuple(out)


def _table67(pos,constants,dtype):
    axes,inv=constants[:2]
    if pos.ndim!=2 or pos.shape[0]!=3:
        raise ValueError("DP67 invalid rotary positions")
    angles=pos.index_select(0,axes).T.float()*inv
    return angles.cos().to(dtype),angles.sin().to(dtype)


def _norm67(x,gain,eps):
    normalized=x.float()*(x.float().square().mean(-1,keepdim=True)+eps).rsqrt()
    return (normalized*gain).to(x.dtype)


def qsa_prolog(qg: torch.Tensor, key: torch.Tensor, value: torch.Tensor, index_qk: torch.Tensor,
               positions: torch.Tensor, q_norm: torch.Tensor, k_norm: torch.Tensor,
               index_q_norm: torch.Tensor, index_k_norm: torch.Tensor, *, heads: int, kv_heads: int,
               head_dim: int, index_heads: int, index_dim: int, eps: float, rope: dict[str, Any],
               rotary_dim_source: int) -> tuple[torch.Tensor, ...]:
    """Split per-head Q/gate and apply the exact partial interleaved mRoPE reference."""
    tokens = qg.shape[0]
    if qg.shape != (tokens, 2 * heads * head_dim) or key.shape != value.shape or key.shape != (tokens, kv_heads * head_dim):
        raise ValueError("invalid QSA main projection shapes")
    if positions.ndim == 1:
        positions = positions.unsqueeze(0).expand(3, -1)
    constants=rope['_constants67'] if rope.get('_prolog67') else None
    table=(_table67(positions,constants,qg.dtype) if constants is not None
           else rotary_table(positions,rotary_dim_source,rope,qg.dtype))
    def norm(x,w,i):
        return _norm67(x,constants[i],eps) if constants is not None else gemma_norm(x,w,eps)
    q, gate = qg.view(tokens, heads, 2 * head_dim).chunk(2, dim=-1)
    k = key.view(tokens, kv_heads, head_dim)
    q = apply_rotary(norm(q, q_norm, 2), table)
    k = apply_rotary(norm(k, k_norm, 3), table)
    iq, ik = index_qk.split((index_heads * index_dim, index_dim), dim=-1)
    iq = apply_rotary(norm(iq.view(tokens, index_heads, index_dim), index_q_norm, 4), table)
    return q, k, value.view(tokens, kv_heads, head_dim), gate, iq, ik


def qsa_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return x * gate.sigmoid()


def qsa_gate_fused(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if (x.device.type != "npu" or x.dtype != torch.bfloat16 or gate.dtype != x.dtype
            or x.ndim != 2 or x.shape != gate.shape):
        return qsa_gate(x, gate)
    from .qsa_gate_triton import launch
    return launch(x, gate)


def _write_token(pool: torch.Tensor, slot: int, value: torch.Tensor) -> None:
    pool[slot].copy_(value)


def _logical_positions(positions: torch.Tensor, layout: Sequence[dict[str, int]] | None,
                       device: torch.device) -> torch.Tensor:
    """Logical token positions for KV/group bookkeeping; never infer them from spatial mRoPE."""
    if positions.ndim == 1:
        return positions
    if positions.ndim != 2 or positions.shape[0] != 3:
        raise ValueError("QSA positions must be [T] or canonical mRoPE [3, T]")
    if layout is None:
        raise ValueError("multimodal QSA needs the logical step layout")
    return torch.cat([torch.arange(int(item["tokens"]), dtype=torch.long, device=device) + int(item["start"])
                      for item in layout])


def _group_rope_positions(positions: torch.Tensor, ends: torch.Tensor, compress: int,
                          token_rows: torch.Tensor | None = None) -> torch.Tensor:
    """Canonical rotary positions of each compressed group's first token.

    Text keeps the historical logical-position broadcast. Multimodal [3, T] positions instead
    gather the actual group-start row from the full-prompt mRoPE slice; decode falls back to the
    constant signed offset of its contiguous text suffix. No device scalar is read on this path.
    """
    if positions.ndim == 1:
        starts = positions[ends] + 1 - compress
        return starts.unsqueeze(0).expand(3, -1)
    if positions.ndim != 2 or positions.shape[0] != 3:
        raise ValueError("QSA positions must be [T] or canonical mRoPE [3, T]")
    gathered = positions[:, (ends - (compress - 1)).clamp_min(0)]
    suffix = positions[:, ends] - (compress - 1)
    available = ends >= compress - 1
    if token_rows is not None:
        available = available & (token_rows[ends] == token_rows[(ends - compress + 1).clamp_min(0)])
    return torch.where(available.unsqueeze(0), gathered, suffix)


def qsa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, index_q: torch.Tensor, index_k: torch.Tensor,
                  pools: Sequence[torch.Tensor], req_to_token: torch.Tensor, token_slots: torch.Tensor,
                  token_rows: torch.Tensor, positions: torch.Tensor, *, index_q_norm: torch.Tensor,
                  index_k_norm: torch.Tensor, eps: float, rope: dict[str, Any], rotary_dim_source: int,
                  compress: int, budget: int, layout: Sequence[dict[str, int]] | None = None,
                  query_chunk: int = 256) -> torch.Tensor:
    """Sequential reference transaction for packed requests, including all cache writes.

    This is intentionally a correctness oracle, not a production batched attention kernel.
    Paged rejection needs no rollback: rejected positions are absent from subsequent logical reads.

    ``query_chunk`` is part of the shared call signature with the batched arm and is ignored here.
    ``layout`` supplies logical positions when canonical mRoPE is two-dimensional; text can omit it.
    """
    del query_chunk
    main_k, main_v, raw, compressed = pools
    logical_positions = _logical_positions(positions, layout, q.device)
    tokens = q.shape[0]
    if not tokens:
        return q
    if compress != 4 or budget < 1:
        raise ValueError("QSA reference requires four-token compression and a positive budget")
    outputs = []
    for at in range(tokens):
        row = int(token_rows[at].item())
        pos = int(logical_positions[at].item())
        slot = int(token_slots[at].item())
        _write_token(main_k, slot, k[at])
        _write_token(main_v, slot, v[at])
        _write_token(raw, slot, index_k[at])
        if (pos + 1) % compress == 0:
            start = pos + 1 - compress
            logical = torch.arange(start, pos + 1, device=req_to_token.device)
            physical = req_to_token[row, logical].long()
            pooled = raw[physical].float().mean(0, keepdim=True).to(q.dtype)
            group_positions = _rope16_group(rope,positions,positions.new_tensor([at]),compress,token_rows)
            table = rotary_table(group_positions, rotary_dim_source, rope, q.dtype)
            # One indexer KV head: the pooled row is that head's width, rotated like a token.
            group = apply_rotary(gemma_norm(pooled, index_k_norm, eps).view(1, 1, -1), table)[0, 0]
            compressed[int(physical[0].item()) // compress].copy_(group)
        complete = (pos + 1) // compress
        if complete:
            group_positions = torch.arange(complete, device=req_to_token.device) * compress
            group_slots = req_to_token[row, group_positions].long() // compress
            keys = compressed[group_slots].float()
            scores = index_q[at].float() @ keys.t()
            scores = scores.clamp_min(0).sum(0)
            count = min(budget, complete)
            selected = scores.topk(count).indices.sort().values
            logical = (selected[:, None] * compress + torch.arange(compress, device=req_to_token.device)).flatten()
        else:
            logical = torch.empty(0, dtype=torch.long, device=req_to_token.device)
        tail = torch.arange(complete * compress, pos + 1, device=req_to_token.device)
        logical = torch.cat((logical, tail))
        physical = req_to_token[row, logical].long()
        kk, vv = main_k[physical], main_v[physical]
        kv_heads = kk.shape[1]
        query = q[at].reshape(1, kv_heads, -1, q.shape[-1])
        result = F.scaled_dot_product_attention(
            query, kk.transpose(0, 1).unsqueeze(0), vv.transpose(0, 1).unsqueeze(0), scale=q.shape[-1] ** -0.5
        )
        outputs.append(result.reshape(1, q.shape[1], q.shape[2]))
    return torch.cat(outputs)


def _qsa_attend_request(query: torch.Tensor, position: torch.Tensor, start: int, row: int,
                        main_k: torch.Tensor, main_v: torch.Tensor, index_q: torch.Tensor,
                        compressed: torch.Tensor, req_to_token: torch.Tensor, index_q_norm: torch.Tensor,
                        index_k_norm: torch.Tensor, eps: float, rope: dict[str, Any], rotary_dim_source: int,
                        compress: int, budget: int, query_chunk: int) -> torch.Tensor:
    """One request's step tokens: indexer selection and masked SDPA over its own key prefix.

    Everything stays on the device: no ``.item()``, no host round trip. The selection is the
    reference's (clamp the index scores at zero, sum over index heads, top-k complete groups,
    sorted); masked keys carry ``-inf`` so the softmax is over exactly the reference's key set,
    in the same ascending logical order.
    """
    del index_q_norm  # index_q was normalized in the prolog; kept for a shared signature
    dim = query.shape[-1]
    kv_heads = main_k.shape[1]
    total_tokens = int(query.shape[0])
    group_count = (start + total_tokens) // compress if start + total_tokens else 0
    # These gathers depend only on the request prefix.  Keeping them outside the prefill
    # chunk loop avoids repeating the same page-map work for every 256-token chunk.
    groups = torch.arange(group_count, device=query.device)
    group_slots = torch.div(req_to_token[row, groups * compress], compress, rounding_mode="floor")
    group_keys = compressed[group_slots].float()
    full_length = start + total_tokens
    logical_all = torch.arange(full_length, device=query.device)
    physical_all = req_to_token[row, logical_all].long()
    key_all = main_k[physical_all]
    value_all = main_v[physical_all]
    group_of_key_all = torch.div(logical_all, compress, rounding_mode="floor")
    in_group_all = (group_of_key_all < group_count) & (group_count > 0)
    outputs: list[torch.Tensor] = []
    for offset in range(0, total_tokens, max(1, query_chunk)):
        qc = query[offset:offset + query_chunk]
        pc = position[offset:offset + query_chunk]
        length = start + offset + int(qc.shape[0])
        complete = torch.div(pc + 1, compress, rounding_mode="floor")          # [c]
        scores = torch.einsum("nhd,gd->hng", index_q[offset:offset + query_chunk].float(),
                              group_keys).clamp_min(0).sum(0)                   # [c, G]
        scores = scores.masked_fill(groups.unsqueeze(0) >= complete.unsqueeze(-1), float("-inf"))
        count = min(budget, group_count)
        selected = scores.topk(count, dim=-1).indices if count else scores[:, :0].long()
        keep = torch.zeros(scores.shape, dtype=torch.bool, device=query.device)
        if count:
            valid = selected < complete.unsqueeze(-1)
            keep[torch.arange(selected.shape[0], device=query.device).unsqueeze(-1).expand_as(selected)[valid],
                 selected[valid]] = True
        logical = logical_all[:length]
        key = key_all[:length]
        value = value_all[:length]
        group_of_key = group_of_key_all[:length]
        in_group = in_group_all[:length]
        if group_count:
            allowed = keep[:, torch.where(in_group, group_of_key, torch.zeros_like(group_of_key))] & \
                in_group.unsqueeze(0)
        else:
            allowed = torch.zeros((int(qc.shape[0]), length), dtype=torch.bool, device=query.device)
        tail = (logical.unsqueeze(0) >= (complete * compress).unsqueeze(-1)) & \
            (logical.unsqueeze(0) <= pc.unsqueeze(-1))
        mask = (allowed | tail).repeat_interleave(int(query.shape[1]) // kv_heads, dim=0)
        grouped = qc.reshape(int(qc.shape[0]), kv_heads, -1, dim).permute(1, 0, 2, 3).reshape(
            kv_heads, -1, dim)
        result = F.scaled_dot_product_attention(
            grouped.unsqueeze(0), key.transpose(0, 1).unsqueeze(0), value.transpose(0, 1).unsqueeze(0),
            attn_mask=mask.unsqueeze(0).unsqueeze(0), scale=dim ** -0.5,
        )
        attended = result.reshape(kv_heads, int(qc.shape[0]), -1, dim).permute(1, 0, 2, 3)
        outputs.append(attended.reshape(int(qc.shape[0]), query.shape[1], dim))
    return torch.cat(outputs)


def qsa_cache_update(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, index_q: torch.Tensor,
                     index_k: torch.Tensor, pools: Sequence[torch.Tensor], req_to_token: torch.Tensor,
                     token_slots: torch.Tensor, token_rows: torch.Tensor, positions: torch.Tensor, *,
                     index_q_norm: torch.Tensor, index_k_norm: torch.Tensor, eps: float,
                     rope: dict[str, Any], rotary_dim_source: int, compress: int, budget: int,
                     layout: Sequence[dict[str, int]] | None = None,
                     query_chunk: int = 256, group_ends: torch.Tensor | None = None, step_cache=None) -> None:
    """The step's cache transaction alone: k/v/index writes and four-token group compression.

    One batched call each across every token of the step (no per-token host round trip); the
    attention that follows reads what this wrote. Split out so the decode batch-kernel path can
    reuse exactly the writes the reference and the t34 arm produce (bitwise equal).
    """
    del index_q, query_chunk, budget
    main_k, main_v, raw, compressed = pools
    if int(q.shape[0]) and compress == 4:
        device = q.device
        main_k.index_copy_(0, token_slots, k)
        main_v.index_copy_(0, token_slots, v)
        raw.index_copy_(0, token_slots, index_k)
        logical_positions = _logical_positions(positions, layout, device)
        ends = group_ends
        if ends is None:
            finished = torch.remainder(logical_positions + 1, compress) == 0
            ends = finished.nonzero().flatten()
        if int(ends.numel()):
            constants=(rope.get('_constants67') if rope.get('_draft59') and step_cache is None else None)
            cache_key=("compression",q.dtype,rotary_dim_source,rope["rope_theta"])
            if step_cache is not None and cache_key in step_cache:
                physical,table=step_cache[cache_key]
            else:
                draft59 = rope.get("_draft59", False)
                if draft59:
                    if (layout is not None or group_ends is None or ends.shape != (1,)
                            or q.shape[0] not in (1, 4) or positions.ndim != 1):
                        raise RuntimeError("DE59 invalid draft group")
                    starts = logical_positions.index_select(0, ends.long()) + 1 - compress
                else:
                    starts = logical_positions[ends] + 1 - compress
                logical = starts.unsqueeze(-1) + torch.arange(compress, device=device)
                if draft59:
                    # The request row changes on replay. Keep both coordinates
                    # device-resident and checked independently of one another.
                    row59 = token_rows.index_select(0, ends.long()).long()
                    physical = req_to_token.index_select(0, row59).index_select(
                        1, logical.flatten().long()).long()
                elif (group_ends is not None and layout and len(layout)<=4
                        and all(item["row"]==layout[0]["row"] for item in layout)):
                    # Decode: select in a single request row. Preserve any physical
                    # page permutation, including a group completed across steps.
                    physical = req_to_token[layout[0]["row"]].index_select(
                        0, logical.flatten()).reshape_as(logical).long()
                else:
                    physical = req_to_token[token_rows[ends].unsqueeze(-1), logical].long()
                group_positions = _rope16_group(rope,positions,ends,compress,token_rows)
                table=(_table67(group_positions,constants,q.dtype) if constants is not None
                       else rotary_table(group_positions,rotary_dim_source,rope,q.dtype))
                if step_cache is not None:
                    step_cache[cache_key]=physical,table
            if constants is not None:
                if raw.ndim!=2 or raw.shape[1]!=128 or physical.shape!=(1,4):
                    raise RuntimeError("DP67 incompatible compression")
                selected=raw.index_select(0,physical.flatten()).reshape(1,4,128)
                pooled=selected.float().mean(1).to(q.dtype)
                normalized=_norm67(pooled,constants[5],eps)
            else:
                pooled=raw[physical].float().mean(1).to(q.dtype)
                normalized=gemma_norm(pooled,index_k_norm,eps)
            group=apply_rotary(normalized.unsqueeze(1),table)[:,0]
            compressed.index_copy_(0, torch.div(physical[:, 0], compress, rounding_mode="floor"), group)


def qsa_attention_batched(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, index_q: torch.Tensor,
                          index_k: torch.Tensor, pools: Sequence[torch.Tensor], req_to_token: torch.Tensor,
                          token_slots: torch.Tensor, token_rows: torch.Tensor, positions: torch.Tensor, *,
                          index_q_norm: torch.Tensor, index_k_norm: torch.Tensor, eps: float,
                          rope: dict[str, Any], rotary_dim_source: int, compress: int, budget: int,
                          layout: Sequence[dict[str, int]] | None = None,
                          query_chunk: int = 256) -> torch.Tensor:
    """Device-side batched/paged QSA attention with the reference's exact semantics.

    The cache writes and the four-token indexer compression of a step are one batched call each
    across every request (``index_copy_`` / gather+mean+norm+rope), and each request's attention
    is one or a few chunks of masked SDPA over its own logical key prefix. No per-token host
    round trip and no ``.item()``: the only Python loop is per request (and per query chunk in a
    long prefill), never per token.
    """
    main_k, main_v, _raw, compressed = pools
    logical_positions = _logical_positions(positions, layout, q.device)
    tokens = int(q.shape[0])
    if not tokens:
        return q
    if compress != 4 or budget < 1:
        raise ValueError("QSA native attention requires four-token compression and a positive budget")
    if not layout:
        raise ValueError("the batched QSA kernel needs the step layout (row/begin/tokens/start)")
    qsa_cache_update(q, k, v, index_q, index_k, pools, req_to_token, token_slots, token_rows, positions,
                     index_q_norm=index_q_norm, index_k_norm=index_k_norm, eps=eps, rope=rope,
                     rotary_dim_source=rotary_dim_source, compress=compress, budget=budget,
                     layout=layout)
    outputs: list[torch.Tensor] = []
    for request in layout:
        begin, count = int(request["begin"]), int(request["tokens"])
        if count <= 0:
            continue
        outputs.append(_qsa_attend_request(
            q[begin:begin + count], logical_positions[begin:begin + count], int(request["start"]), int(request["row"]),
            main_k, main_v, index_q[begin:begin + count], compressed, req_to_token, index_q_norm, index_k_norm,
            eps, rope, rotary_dim_source, compress, budget, query_chunk,
        ))
    return torch.cat(outputs)


def shared_float(x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor,
                 router: torch.Tensor) -> torch.Tensor:
    hidden = x.float()
    mid = F.silu(F.linear(hidden, gate)) * F.linear(hidden, up)
    return F.linear(mid, down) * F.linear(hidden, router).sigmoid()


def route(x: torch.Tensor, router: torch.Tensor, top_k: int, normalize: bool) -> tuple[torch.Tensor, torch.Tensor]:
    selected, ids = F.linear(x.float(), router.float()).softmax(-1).topk(top_k, dim=-1)
    if normalize:
        selected = selected / selected.sum(-1, keepdim=True)
    return ids, selected


def float_moe(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor,
              ids: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """Batched all-route floating MoE; no per-expert Python loop or quantization."""
    rows, slots = ids.shape
    flat_rows = torch.arange(rows, device=x.device).repeat_interleave(slots)
    flat_routes = ids.flatten()
    valid = flat_routes >= 0
    flat_rows, flat_routes, weights = flat_rows[valid], flat_routes[valid], probs.flatten()[valid]
    if not flat_rows.numel():
        return x.new_zeros(x.shape)
    inputs = x.index_select(0, flat_rows)
    if rows>512 and flat_routes.numel()>384:
        def project(inputs, flat_routes):
            gu = gate_up.index_select(0, flat_routes)
            mixed = torch.bmm(inputs.unsqueeze(1), gu.transpose(1, 2)).squeeze(1)
            del gu
            left, right = mixed.chunk(2, dim=-1)
            mid = F.silu(left) * right
            return torch.bmm(mid.unsqueeze(1), down.index_select(0, flat_routes).transpose(1, 2)).squeeze(1)
        output=torch.cat([project(inputs[a:a+384], flat_routes[a:a+384])
                          for a in range(0,flat_routes.numel(),384)],dim=0)
    else:
        gu = gate_up.index_select(0, flat_routes)
        mixed = torch.bmm(inputs.unsqueeze(1), gu.transpose(1, 2)).squeeze(1)
        left, right = mixed.chunk(2, dim=-1)
        mid = F.silu(left) * right
        output = torch.bmm(mid.unsqueeze(1), down.index_select(0, flat_routes).transpose(1, 2)).squeeze(1)
    output = output * weights.to(output.dtype).unsqueeze(-1)
    result = x.new_zeros(x.shape)
    return result.index_add(0, flat_rows, output)


def _shift_precompute(tokens: torch.Tensor, eos: int) -> tuple[torch.Tensor, torch.Tensor]:
    positions = torch.arange(tokens.shape[1], device=tokens.device, dtype=torch.int64)
    eos_positions = torch.where(tokens == eos, positions, -1)
    previous = torch.cummax(eos_positions, dim=1).values
    previous = torch.cat((eos_positions.new_full((tokens.shape[0], 1), -1), previous[:, :-1]), dim=1)
    return positions, positions.unsqueeze(0) - previous - 1


def _shift(tokens: torch.Tensor, positions: torch.Tensor, segment: torch.Tensor, amount: int, eos: int) -> torch.Tensor:
    source = positions - amount
    shifted = tokens.gather(1, source.clamp_min(0).unsqueeze(0).expand(tokens.shape[0], -1))
    valid = (source.unsqueeze(0) >= 0) & (segment >= amount)
    return torch.where(valid, shifted, tokens.new_full((), eos))


def ple_hash(input_ids: torch.Tensor, query_start: torch.Tensor, context: torch.Tensor, multipliers: torch.Tensor,
             sizes: torch.Tensor, offsets: torch.Tensor, eos: int, heads_per_ngram: int, ngram: int) -> torch.Tensor:
    """Vectorized request-aware ngram hashing from the fixed upstream implementation."""
    ids = input_ids.reshape(-1).long()
    starts = query_start.long()
    count = starts.numel() - 1
    positions = torch.arange(ids.numel(), device=ids.device)
    request = torch.searchsorted(starts, positions, right=True) - 1
    request.clamp_(max=count - 1)
    columns = (positions - starts[request]).clamp(0, max(ids.numel() - 1, 0))
    packed = torch.full((count, ids.numel()), eos, device=ids.device, dtype=torch.long)
    packed[request, columns] = ids
    sequence = torch.cat((context[:count].long(), packed), dim=1)
    pos2d, segment = _shift_precompute(sequence, eos)
    shifted = [sequence] + [_shift(sequence, pos2d, segment, n, eos) for n in range(1, ngram)]
    blocks = []
    for size in range(2, ngram + 1):
        start = (size - 2) * heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for index in range(1, size):
            mixed = torch.bitwise_xor(mixed, shifted[index] * multipliers[index])
        part = torch.remainder(mixed.unsqueeze(-1), sizes[start:start + heads_per_ngram])
        part += offsets[start:start + heads_per_ngram]
        blocks.append(part[request, columns + ngram - 1])
    return torch.cat(blocks, dim=-1)


def ple_lookup(ids: torch.Tensor, shards: Sequence[torch.Tensor]) -> torch.Tensor:
    if not shards or ids.ndim != 2:
        raise ValueError("PLE lookup needs sharded tables and token/head ids")
    rows = shards[0].shape[0]
    if any(s.shape != shards[0].shape for s in shards):
        raise ValueError("PLE reference expects equal shard shapes")
    flat = ids.flatten()
    which = torch.div(flat, rows, rounding_mode="floor")
    out = shards[0].new_empty((flat.numel(), shards[0].shape[1]))
    for index, shard in enumerate(shards):
        mask = which == index
        if mask.any():
            out[mask] = shard[(flat[mask] - index * rows).long()]
    return out.view(*ids.shape, -1).flatten(-2)


def ple_group_norm(x: torch.Tensor, weight: torch.Tensor, streams: int, eps: float) -> torch.Tensor:
    dtype = x.dtype
    grouped = x.unflatten(-1, (streams, -1)).float()
    normalized = grouped * (grouped.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (normalized.flatten(-2) * (1 + weight.float())).to(dtype)


def ple_project(hidden: torch.Tensor, embeddings: torch.Tensor, weights: Sequence[torch.Tensor], *, streams: int,
                hidden_size: int, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    key_w, value_w, norm_key, norm_query, norm_conv = weights
    key = F.linear(embeddings, key_w)
    value = F.linear(embeddings, value_w)
    key = ple_group_norm(key, norm_key, streams, eps).view(-1, streams, hidden_size)
    query = ple_group_norm(hidden, norm_query, streams, eps).view(-1, streams, hidden_size)
    dot = (key * query).sum(-1, keepdim=True) / math.sqrt(hidden_size)
    gate = torch.sigmoid(dot.sign() * dot.abs().clamp_min(1e-6).sqrt())
    value = gate * value.unsqueeze(-2)
    normalized = ple_group_norm(value.flatten(-2), norm_conv, streams, eps)
    return normalized, value.flatten(-2)


def ple_conv(inputs: torch.Tensor, pool: torch.Tensor, slots: torch.Tensor, starts: torch.Tensor,
             initial: torch.Tensor, weights: torch.Tensor, *, dilation: int, decode: bool) -> torch.Tensor:
    """Batched dilated short convolution with independent request histories."""
    channels, history = inputs.shape[1], pool.shape[-1]
    cached = pool.index_select(0, slots.long())[..., :history].to(inputs.dtype)
    initial_state = torch.where(initial.view(-1, 1, 1), cached, torch.zeros_like(cached))
    if decode:
        past = torch.cat((initial_state, inputs.unsqueeze(-1)), dim=-1)
        output = F.conv1d(past, weights.unsqueeze(1), groups=channels, dilation=dilation).squeeze(-1)
        pool[slots.long(), :, :history] = past[..., -history:].to(pool.dtype)
        return F.silu(output)
    counts = starts[1:] - starts[:-1]
    max_len = int(counts.max().item())
    rows = starts.numel() - 1
    positions = torch.arange(inputs.shape[0], device=inputs.device)
    request = torch.searchsorted(starts[1:], positions, right=True)
    columns = positions - starts[request]
    packed = inputs.new_zeros((rows, max_len, channels))
    packed[request, columns] = inputs
    past = torch.cat((initial_state, packed.transpose(1, 2)), dim=-1)
    output = F.silu(F.conv1d(past, weights.unsqueeze(1), groups=channels, dilation=dilation)).transpose(1, 2)
    result = output[request, columns]
    if history:
        offsets = torch.arange(history, device=inputs.device).view(1, 1, -1)
        next_state = past.gather(2, (counts.view(-1, 1, 1) + offsets).expand(-1, channels, -1))
        pool[slots.long(), :, :history] = next_state.to(pool.dtype)
    return result


def ple_conv_verify(inputs: torch.Tensor, pool: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor, *,
                    dilation: int, steps: int) -> torch.Tensor:
    """Keep every candidate window for the later accepted-length commit.

    The pool holds the convolution state of the token before the step (``base`` inputs, the
    just-processed token included) followed by this step's ``steps`` inputs, so the whole
    ``past`` window fits exactly and the window after candidate ``j`` is ``past[j + 1:]``.
    """
    rows = slots.numel()
    history = pool.shape[-1]
    base_len = history - steps
    if base_len < 1 or inputs.shape[0] != rows * steps:
        raise ValueError("the convolution pool does not hold this step's verify window")
    base = pool.index_select(0, slots.long())[..., :base_len].to(inputs.dtype)
    packed = inputs.view(rows, steps, -1).transpose(1, 2)
    past = torch.cat((base, packed), dim=-1)
    output = F.silu(F.conv1d(past, weights.unsqueeze(1), groups=inputs.shape[1], dilation=dilation)).transpose(1, 2)
    pool[slots.long()] = past.to(pool.dtype)
    return output.reshape_as(inputs)


def ple_commit(pool: torch.Tensor, slots: torch.Tensor, steps: torch.Tensor, track_slots: torch.Tensor,
               track_steps: torch.Tensor, *, verify_width: int) -> None:
    """Commit running and optional prefix-track convolution windows without aliasing.

    ``steps[i]`` is the accepted candidate's index ``a - 1`` (doc/specs/mtp.md): its window is
    the ``verify_width``-long suffix of the pool after that many verify inputs, moved to the
    front so the next decode starts from it.
    """
    history = pool.shape[-1] - verify_width
    if history < 1:
        raise ValueError("the convolution pool is shorter than the verify window")
    window = pool.index_select(0, slots.long())
    for destination, indices in ((slots, steps), (track_slots, track_steps)):
        valid = indices >= 0
        if not valid.any():
            continue
        start = indices.clamp_min(0).view(-1, 1, 1) + 1
        offsets = start + torch.arange(history, device=pool.device).view(1, 1, -1)
        selected = window.gather(2, offsets.expand(-1, pool.shape[1], -1))
        pool[destination[valid].long(), :, :history] = selected[valid].to(pool.dtype)


def context_after(context: torch.Tensor, tokens: torch.Tensor, lengths: Sequence[int], eos: int) -> torch.Tensor:
    """Update each request's bounded pre-token context, resetting after EOS."""
    out = []
    offset = 0
    for base, length in zip(context, lengths, strict=True):
        seq = tokens[offset:offset + length].tolist()
        offset += length
        current = [int(v) for v in base.tolist()]
        for token in seq:
            current = [] if token == eos else (current + [token])[-context.shape[1]:]
        padded = [eos] * (context.shape[1] - len(current)) + current
        out.append(padded)
    return context.new_tensor(out)


def _rope16_group(rope,positions,ends,compress,token_rows):
    starts=rope.get("_rope16_starts")
    if starts is None:
        return _group_rope_positions(positions,ends,compress,token_rows)
    return starts.index_select(1,ends.long())
