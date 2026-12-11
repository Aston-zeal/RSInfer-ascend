"""Routed W8A8 experts for CPU-resident activations and weights."""

from functools import partial
from importlib import import_module
from pathlib import Path

import torch

from core.contracts.kernels import Definition, Implementation, Solution, Tolerance


def integer_matmul(rows, weights):
    return rows.int() @ weights.int().T


def npu_matmul(lhs, weights):
    torch_npu = import_module("torch_npu")

    rhs = weights.T.contiguous().to(lhs.device)
    scale = torch.ones(rhs.shape[1], dtype=torch.float32, device=lhs.device)
    accum = torch_npu.npu_quant_matmul(lhs, rhs, scale, output_dtype=torch.int32)
    if accum.device != lhs.device or accum.dtype != torch.int32:
        raise RuntimeError("expected an int32 accumulator on the input NPU")
    return accum


def ascend_matmul(rows, weights):
    return npu_matmul(rows.to("npu"), weights).cpu()


def per_expert_routes(ids, active, experts):
    if ((ids[active] < -1) | (ids[active] >= experts)).any():
        raise ValueError("active route contains an unknown expert")
    for expert in range(experts):
        rows, slots = ((ids == expert) & active[:, None]).nonzero(as_tuple=True)
        yield expert, rows, slots


def host_buckets(ids, active, experts):
    assignments = torch.where(active[:, None], ids, -1).cpu().tolist()
    buckets = [[] for _ in range(experts)]
    for row, choices in enumerate(assignments):
        for slot, expert in enumerate(choices):
            if expert == -1:
                continue
            if not 0 <= expert < experts:
                raise ValueError("active route contains an unknown expert")
            buckets[expert].append((row, slot))
    return buckets


def grouped_routes(ids, active, experts):
    """Group a small decode batch on the host and upload its compact route table once."""
    buckets = host_buckets(ids, active, experts)
    pairs = [pair for bucket in buckets for pair in bucket]
    if not pairs:
        return
    indices = torch.tensor(pairs, dtype=torch.long).T.contiguous().to(ids.device)
    offset = 0
    for expert, bucket in enumerate(buckets):
        if bucket:
            end = offset + len(bucket)
            rows, slots = indices[:, offset:end].unbind()
            yield expert, rows, slots
            offset = end


def validate_experts(tokens, scales, expert_ids, probabilities, active, weights):
    if tokens.ndim != 2 or scales.shape != tokens.shape[:1] or active.shape != scales.shape:
        raise ValueError("tokens, token scales and active mask must agree on rows")
    if tokens.dtype != torch.int8 or active.dtype != torch.bool:
        raise ValueError("expected int8 tokens and a boolean active mask")
    if (expert_ids.ndim != 2 or expert_ids.shape != probabilities.shape
            or expert_ids.shape[0] != len(tokens) or expert_ids.dtype != torch.long):
        raise ValueError("expected matching [tokens, top_k] route weights and int64 IDs")
    if scales.dtype != torch.float32 or probabilities.dtype != torch.float32:
        raise ValueError("expected FP32 token scales and routing probabilities")
    experts, inner, width = weights["gate"].shape
    if width != tokens.shape[1] or min(inner, width, experts) < 1:
        raise ValueError("gate shape does not match the token width or has an empty dimension")
    for name, shape in (("gate", (experts, inner, width)), ("up", (experts, inner, width)),
                        ("down", (experts, width, inner))):
        matrix, channels = weights[name], weights[name + "_scales"]
        if matrix.shape != shape or matrix.dtype != torch.int8:
            raise ValueError(f"{name} must be int8 with shape {shape}")
        if channels.shape != shape[:2] or channels.dtype != torch.float32:
            raise ValueError(f"{name}_scales must have one FP32 scale per expert output channel")
    return experts


@torch.inference_mode()
def routed_experts(tokens, scales, expert_ids, probabilities, active, weights, *, matmul=integer_matmul, paired=None, group_routes=False):
    """Return FP32 combined rows and assignment counts. A route ID of -1 pads a top-k slot.

    Weights are batched [experts, out, in] int8; each *_scales is [experts, out].
    Router tensors [tokens, top_k] may include repeated IDs; every live slot contributes.
    """
    experts = validate_experts(tokens, scales, expert_ids, probabilities, active, weights)
    output = torch.zeros(tokens.shape, dtype=torch.float32, device=tokens.device)
    counts = [0] * experts
    routes = grouped_routes(expert_ids, active, experts) if group_routes else per_expert_routes(expert_ids, active, experts)
    for expert, rows, slots in routes:
        counts[expert] = rows.numel()
        if rows.numel() == 0:
            continue

        def project(values, step, name):
            return (matmul(values, weights[name][expert]).float() * step
                    * weights[name + "_scales"][expert])

        values, steps = tokens[rows], scales[rows, None]
        if paired is None:
            gate, up = project(values, steps, "gate"), project(values, steps, "up")
        else:
            gate_acc, up_acc = paired(values, weights["gate"][expert], weights["up"][expert], expert)
            gate = gate_acc.float() * steps * weights["gate_scales"][expert]
            up = up_acc.float() * steps * weights["up_scales"][expert]
        hidden = torch.nn.functional.silu(gate) * up
        step = hidden.abs().amax(dim=1, keepdim=True) / 127
        step = torch.where(step == 0, 1.0, step)
        quantized = (hidden / step).round().clamp(-127, 127).to(torch.int8)
        down = project(quantized, step, "down")
        output.index_add_(0, rows, probabilities[rows, slots, None] * down)
    return output, counts


def offloaded_experts(*args):
    return routed_experts(*args, matmul=ascend_matmul)


def paired_tiles(rows, gate, up, launch):
    if rows.shape[1] != 2560 or gate.shape != (640, 2560) or up.shape != gate.shape:
        raise ValueError("P71 expects K=2560 and 640 channels per projection")
    tiles = []
    for batch in rows.split(16):
        size = batch.shape[0]
        padded = torch.nn.functional.pad(batch, (0, 0, 0, 16 - size)).contiguous()
        acc = launch(padded, gate, up)
        if acc.dtype != torch.int32 or acc.device != rows.device or acc.shape != (16, 1280):
            raise RuntimeError("invalid P71 accumulator")
        tiles.append(acc[:size])
    return torch.cat(tiles).chunk(2, dim=1)


def cpu_p71_experts(*args):
    def launch(rows, gate, up):
        return integer_matmul(rows, torch.cat((gate, up)))

    return routed_experts(*args, paired=lambda rows, gate, up, expert: paired_tiles(rows, gate, up, launch))


def p71_pair(rows, gate, up, expert=None):
    torch_npu = import_module("torch_npu")

    def nd(t):
        return torch_npu.npu_format_cast(t.contiguous(), 2)

    return paired_tiles(nd(rows), nd(gate), nd(up), launch=torch.ops.rsinfer_ascend.p71_gate_up)


def p71_experts(*args):
    return routed_experts(*args, matmul=npu_matmul, paired=p71_pair)


def packed_experts(tokens, scales, expert_ids, probabilities, active, weights, *, group_routes=False):
    packed = weights["gate_up"]
    torch_npu = import_module("torch_npu")
    ones = torch.ones(packed.size(1), dtype=torch.float32, device=packed.device)

    def pair(rows, gate, up, expert):
        acc = torch_npu.npu_quant_matmul(rows, packed[expert].T, ones, output_dtype=torch.int32)
        return acc.chunk(2, dim=1)

    return routed_experts(tokens, scales, expert_ids, probabilities, active, weights,
                          matmul=npu_matmul, paired=pair, group_routes=group_routes)


def host_gmm_plan(ids, active, experts):
    buckets = host_buckets(ids, active, experts)
    counts = [len(bucket) for bucket in buckets]
    if not any(counts):
        return counts, None
    rows, slots, assigned, ends = [], [], [], []
    positions = [[] for _ in range(len(ids))]
    for expert, bucket in enumerate(buckets):
        for row, slot in bucket:
            positions[row].append(len(rows))
            rows.append(row)
            slots.append(slot)
            assigned.append(expert)
        ends.append(len(rows))
    # Sentinel indexes a zero contribution. Each row reduces in expert/slot order.
    routes = len(rows)
    width = max(map(len, positions))
    inverse = [idx for row in positions for idx in row + [routes] * (width - len(row))]
    table = torch.tensor(rows + slots + assigned + ends + inverse, dtype=torch.long).to(ids.device)
    rows, slots, assigned, ends, inverse = table.split([routes, routes, routes, experts, len(inverse)])
    return counts, (rows, slots, assigned, ends, inverse.reshape(len(ids), width))


def quantize_expert_hidden(pair, step, weights, assigned):
    if "gate_up_scales" in weights:
        gate, up = (pair * step * weights["gate_up_scales"][assigned]).chunk(2, dim=1)
    else:
        gate, up = pair.chunk(2, dim=1)
        gate = gate * step * weights["gate_scales"][assigned]
        up = up * step * weights["up_scales"][assigned]
    hidden = torch.nn.functional.silu(gate) * up
    scale = hidden.abs().amax(dim=1, keepdim=True) / 127
    scale = torch.where(scale == 0, 1.0, scale)
    quantized = (hidden / scale).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


def grouped_contributions(tokens, scales, probabilities, weights, rows, slots, assigned, ends, *, fused=False):
    torch_npu = import_module("torch_npu")

    def project(x, matrices):
        return torch_npu.npu_grouped_matmul(
            [x], [matrices.transpose(1, 2)], group_list=ends,
            split_item=3, group_type=0, output_dtype=torch.int32)[0]

    if fused:
        quantized, scale = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
            tokens[rows], [weights["fused_gate_up_nz"]], [weights["gate_up_scales"]],
            scales[rows], ends, dequant_dtype=torch.float32, quant_dtype=torch.int8)
        scale = scale.reshape(-1, 1)
    else:
        pair = project(tokens[rows], weights["gate_up"]).float()
        quantized, scale = quantize_expert_hidden(pair, scales[rows, None], weights, assigned)
    down = project(quantized, weights["down"]).float() * scale * weights["down_scales"][assigned]
    return down * probabilities[rows, slots, None]


@torch.inference_mode()
def gmm_experts(tokens, scales, expert_ids, probabilities, active, weights, *, host_plan=False, fused=False):
    experts = validate_experts(tokens, scales, expert_ids, probabilities, active, weights)
    bank = weights["gate_up"]
    if bank.shape != (experts, 2 * weights["gate"].size(1), tokens.size(1)) or bank.dtype != torch.int8:
        raise ValueError("expected packed gate/up weights")
    output = torch.zeros_like(tokens, dtype=torch.float32)
    if host_plan:
        counts, plan = host_gmm_plan(expert_ids, active, experts)
        if plan is None:
            return output, counts
        rows, slots, assigned, ends, inverse = plan
        contributions = grouped_contributions(tokens, scales, probabilities, weights, rows, slots, assigned, ends,
                                              fused=fused)
        values = torch.cat((contributions, contributions.new_zeros((1, tokens.size(1)))))
        # Bound the FP32 gather to 4 MiB and preserve the reference addition order.
        if inverse.numel() * tokens.size(1) <= 1024 * 1024:
            for contribution in values[inverse].unbind(1):
                output += contribution
        else:
            for indices in inverse.unbind(1):
                output += values[indices]
        return output, counts
    ids = torch.where(active[:, None], expert_ids, -1)
    if ((ids < -1) | (ids >= experts)).any():
        raise ValueError("active route contains an unknown expert")
    rows, slots = (ids >= 0).nonzero(as_tuple=True)
    if not rows.numel():
        return output, [0] * experts
    assigned = ids[rows, slots]
    order = assigned.argsort(stable=True)
    rows, slots, assigned = rows[order], slots[order], assigned[order]
    device_counts = torch.bincount(assigned, minlength=experts)
    ends = device_counts.cumsum(0)
    contributions = grouped_contributions(tokens, scales, probabilities, weights, rows, slots, assigned, ends,
                                          fused=fused)
    parts = contributions.new_zeros((*ids.shape, tokens.size(1)))
    parts[rows, slots] = contributions
    # Add in the same expert order as the reference without concurrent writes to a row.
    by_expert = ids.argsort(dim=1, stable=True)
    batch = torch.arange(len(output), device=output.device)
    for slot in range(ids.size(1)):
        output += parts[batch, by_expert[:, slot]]
    return output, device_counts.cpu().tolist()


def planned_experts(*args):
    return gmm_experts(*args, host_plan=True)


def planned_fused_experts(*args):
    """Replay candidate requiring NZ gate/up weights and contiguous channel scales."""
    return gmm_experts(*args, host_plan=True, fused=True)


def planned_paired_experts(tokens, scales, expert_ids, probabilities, active, weights):
    if "gate_up_scales" not in weights:
        raise ValueError("paired-scale replay requires a prepacked gate/up scale bank")
    return gmm_experts(tokens, scales, expert_ids, probabilities, active, weights, host_plan=True)


def grouped_experts(*args):
    return packed_experts(*args, group_routes=True)


def native_experts(*args):
    return routed_experts(*args, matmul=npu_matmul)


def skip_routed(tokens, scales, expert_ids, probabilities, active, weights):
    """Diagnostic bypass of the routed contribution at every W8A8 catalog call."""
    return torch.zeros_like(tokens, dtype=torch.float32), [0] * weights["gate"].shape[0]


def guarded_gdn_decode(mixed_qkv, a, b, A_log, dt_bias, scale, ssm_states, cache_indices,
                     num_v_heads, head_v_dim, *, catalog, kernel):
    """Select the candidate only for validated active BF16 decode rows."""
    batch = mixed_qkv.shape[0]
    nk = num_v_heads // 3
    eligible = (
        mixed_qkv.device.type == "npu" and mixed_qkv.dtype == a.dtype == b.dtype == torch.bfloat16
        and A_log.dtype == ssm_states.dtype == torch.float32 and dt_bias.dtype in (torch.bfloat16, torch.float32)
        and num_v_heads in (12, 48) and head_v_dim == 128 and scale == 128 ** -0.5
        and 1 <= batch <= 14 and mixed_qkv.shape == (batch, (2 * nk + num_v_heads) * 128)
        and ssm_states.shape[1:] == (num_v_heads, 128, 128) and ssm_states.is_contiguous()
        and cache_indices.shape == (batch,) and cache_indices.dtype in (torch.int32, torch.int64)
    )
    if eligible:
        slots = cache_indices.tolist()
        eligible = len(set(slots)) == batch and min(slots) >= 0 and max(slots) < len(ssm_states)
    if not eligible:
        reference = catalog.resolve("reference.gdn.packed_decode@1")
        return reference(
            mixed_qkv, a, b, A_log, dt_bias, scale, ssm_states, cache_indices, num_v_heads, head_v_dim)

    return kernel(mixed_qkv, a, b, A_log, dt_bias, scale, ssm_states, cache_indices, nk, num_v_heads, head_v_dim)


def aligned_gdn_decode(mixed_qkv, a, b, A_log, dt_bias, scale, ssm_states, cache_indices, nk, nv, dim):
    """One-token recurrence with the reference reduction order and BF16 normalization."""
    batch = mixed_qkv.shape[0]
    qk, value = mixed_qkv.split([2 * nk * dim, nv * dim], dim=-1)
    qk = qk.reshape(batch, 2, nk, dim).contiguous()
    qk = qk * torch.rsqrt((qk * qk).sum(-1, keepdim=True) + 1e-6)
    query, key = qk.float().repeat_interleave(nv // nk, dim=2).unbind(1)
    decay = (-A_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias)).exp()
    slots = cache_indices.long()
    state = ssm_states[slots].transpose(-1, -2).contiguous() * decay[..., None, None]
    key = key.unsqueeze(-1)
    delta = (value.reshape(batch, nv, dim).float() - (state * key).sum(-2)) * b.sigmoid().float()[..., None]
    state = state + key * delta.unsqueeze(-2)
    ssm_states[slots] = state.transpose(-1, -2).contiguous()
    return (state * (query * scale).unsqueeze(-1)).sum(-2).to(mixed_qkv.dtype).unsqueeze(0)


def cloud_gdn_decode(mixed_qkv, a, b, A_log, dt_bias, scale, ssm_states, cache_indices, nk,
                     num_v_heads, head_v_dim, *, recurrent):
    batch = mixed_qkv.shape[0]
    g = -A_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias)
    # V2 takes one length per active sequence, including when batch > 1.
    lengths = torch.ones(batch, dtype=torch.int32, device=mixed_qkv.device)
    out = recurrent(
        mixed_qkv.contiguous(), ssm_states, b.sigmoid().contiguous(), lengths,
        cache_indices.to(torch.int32).contiguous(), g.contiguous(), nk, num_v_heads, scale)
    return out.reshape(1, batch, num_v_heads, head_v_dim)


def batched_attention_decode(query, output, k_cache, v_cache, req_to_token, req_pool_indices,
                             seq_lens, scaling=None, enable_gqa=False, causal=False, *, catalog):
    """Group decode rows into one SDPA call while preserving their token-slot maps."""
    batch, heads, dim = query.shape
    eligible = (2 <= batch <= 14 and (heads, k_cache.shape[1], dim) == (6, 1, 256)
                and not causal and enable_gqa and query.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16)
    lengths = seq_lens.tolist() if eligible else []
    if eligible:
        # Bound the padded gather to the tested 12K input + generation envelope.
        eligible = len(lengths) == batch and min(lengths) > 0 and max(lengths) <= 13100
    if not eligible:
        return catalog.resolve("reference.attn.decode@1")(
            query, output, k_cache, v_cache, req_to_token, req_pool_indices, seq_lens,
            scaling, enable_gqa, causal)

    columns = torch.arange(max(lengths), device=query.device)
    valid = columns[None, :] < seq_lens[:, None]
    slots = req_to_token[req_pool_indices.long()[:, None], columns]
    # Unused positions may contain stale slot ids. Gather a valid token and mask it.
    slots = torch.where(valid, slots, slots[:, :1]).long()
    keys = k_cache[slots].transpose(1, 2)
    values = v_cache[slots].transpose(1, 2)
    result = torch.nn.functional.scaled_dot_product_attention(
        query.unsqueeze(2), keys, values, attn_mask=valid[:, None, None, :], enable_gqa=True, scale=scaling)
    output.copy_(result.squeeze(2))
    return output


def ascend_gemma_rms_norm(x, weight, eps, residual=None, *, op, catalog):
    """Preserve the BF16 residual sum and apply Gemma's FP32 scale."""
    if x.dtype != torch.bfloat16 or x.shape[-1] not in (64, 256, 2560):
        return catalog.resolve("reference.norm.gemma_rms@1")(x, weight, eps, residual)
    value = x if residual is None else x + residual
    normalized, _ = op(value.float(), 1 + weight.float(), epsilon=eps)
    output = normalized.to(x.dtype)
    return output if residual is None else (output, value)


class Unit:
    def __init__(self, ctx, config):
        name = "moe.w8a8_experts@1"
        reference = "reference.w8a8_experts"
        register = partial(ctx.register, "kernels.catalog@1")
        register(Definition(name, routed_experts.__doc__ or "Routed W8A8 experts", reference, Tolerance(1e-6, 1e-6)))
        register(Implementation(Solution(reference, name, __name__ + ":routed_experts"), routed_experts))
        shared = "moe.w8a8_shared@1"
        ref_shared = "reference.w8a8_shared"
        register(Definition(shared, "Single sigmoid-gated W8A8 shared expert", ref_shared, Tolerance(1e-6, 1e-6)))
        register(Implementation(Solution(ref_shared, shared, __name__ + ":routed_experts"), routed_experts))
        mode = config["w8a8.p71_mode"]
        if mode not in ("auto", "baseline", "p71", "skip_routed", "packed", "grouped", "gmm", "planned"):
            raise ValueError(f"unknown w8a8.p71_mode: {mode}")
        npu = any("npu" in dev.capabilities for dev in ctx.platform.devices())
        if npu and config.get("qsa.paired_kv"):
            from .qsa import register_group_attention
            register_group_attention(register)
        if npu and config.get("qsa.w8a8_projections"):
            from .qsa import register_qsa
            register_qsa(register)
        if npu and config.get("attn.batched_sdpa"):
            register(Implementation(Solution("ascend.batched_sdpa", "attn.decode@1",
                                             __name__ + ":batched_attention_decode", requires=["npu"]),
                                    partial(batched_attention_decode, catalog=ctx.use("kernels.catalog@1"))))
        if npu and config.get("norm.ascend_gemma_rms"):
            op = import_module("torch_npu").npu_rms_norm
            register(Implementation(Solution("ascend.gemma_rms", "norm.gemma_rms@1", __name__ + ":ascend_gemma_rms_norm",
                                             requires=["npu"]),
                                    partial(ascend_gemma_rms_norm, catalog=ctx.use("kernels.catalog@1"), op=op)))
        cloud = config.get("gdn.cloud_v2")
        aligned = config.get("gdn.aligned_decode")
        if cloud and aligned:
            raise ValueError("select one GDN decode candidate at a time")
        if npu and (cloud or aligned):
            name_gdn = "ascend.aligned_gdn"
            kernel = aligned_gdn_decode
            if cloud:
                recurrent = import_module("cloud_ops_turbo").cloud_recurrent_gated_delta_rule_v2
                if not callable(recurrent):
                    raise RuntimeError("gdn.cloud_v2 requires cloud_recurrent_gated_delta_rule_v2")
                kernel = partial(cloud_gdn_decode, recurrent=recurrent)
                name_gdn = "ascend.cloud_gdn_v2"
            register(Implementation(Solution(name_gdn, "gdn.packed_decode@1", __name__ + ":guarded_gdn_decode",
                                             requires=["npu"]),
                                    partial(guarded_gdn_decode, catalog=ctx.use("kernels.catalog@1"), kernel=kernel)))
        cpu_candidate = config["w8a8.cpu_p71_replay"]
        path = config["w8a8.p71_library"]
        if mode == "p71" and not (path if npu else cpu_candidate):
            raise ValueError("p71 mode requires a P71 library on NPU or cpu_p71_replay on CPU")
        if mode in ("packed", "grouped", "gmm", "planned"):
            if not npu:
                raise ValueError("packed mode requires an NPU and packed Qwen expert weights")
            if mode == "planned":
                register(Implementation(Solution("ascend.planned_gmm", name, __name__ + ":planned_experts",
                                                 requires=["npu"]), planned_experts))
            elif mode == "gmm":
                register(Implementation(Solution("ascend.grouped_matmul", name, __name__ + ":gmm_experts",
                                                 requires=["npu"]), gmm_experts))
            elif mode == "grouped":
                register(Implementation(Solution("ascend.grouped_routes", name, __name__ + ":grouped_experts",
                                                 requires=["npu"]), grouped_experts))
            else:
                register(Implementation(Solution("ascend.packed_gate_up", name, __name__ + ":packed_experts",
                                                 requires=["npu"]), packed_experts))
        if mode == "skip_routed":
            register(Implementation(Solution("diagnostic.skip_routed", name, __name__ + ":skip_routed"), skip_routed))
        if cpu_candidate and mode in ("p71", "auto"):
            register(Implementation(Solution("cpu.p71_tiles", name, __name__ + ":cpu_p71_experts",
                                             requires=["cpu"]), cpu_p71_experts))
        if config["w8a8.offload_gemm"] and mode in ("auto", "baseline"):
            register(Implementation(Solution("ascend.w8a8_experts", name, __name__ + ":offloaded_experts",
                                             requires=["cpu"]), offloaded_experts))
        if npu:
            register(Implementation(Solution("ascend.native_shared", shared, __name__ + ":native_experts",
                                             requires=["npu"]), native_experts))
            if path:
                library = str(Path(path).resolve(strict=True))
                if (hasattr(torch.ops.rsinfer_ascend, "p71_gate_up")
                        and library not in torch.ops.loaded_libraries):
                    raise RuntimeError("a P71 operator is already registered; start a new worker for a new library")
                if library not in torch.ops.loaded_libraries:
                    torch.ops.load_library(library)
                if not torch._C._dispatch_has_kernel_for_dispatch_key(
                        "rsinfer_ascend::p71_gate_up", "PrivateUse1"):
                    raise RuntimeError("P71 library lacks a PrivateUse1 kernel")
            if path and mode in ("auto", "p71"):
                register(Implementation(Solution("ascend.p71_gate_up", name, __name__ + ":p71_experts",
                                                 requires=["npu"]), p71_experts))
            elif mode in ("auto", "baseline"):
                register(Implementation(Solution("ascend.native_experts", name, __name__ + ":native_experts",
                                                 requires=["npu"]), native_experts))
