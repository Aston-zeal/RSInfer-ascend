"""Reference-op tests: QSA, MoE, PLE and ngram hashing against independent oracles.

These exercise ``kernels.qwen4exp``'s reference implementations, which are the correctness
oracle the native kernels are compared against. They run on CPU with synthetic tensors; real
weights, the NPU and the full 48-layer model are verified elsewhere.
"""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "units"))

ops = import_module("kernels.qwen4exp.ops")
_positions = import_module("models.qwen4exp_positions")
apply_rotary, rotary_table = _positions.apply_rotary, _positions.rotary_table

ROPE = {
    "rope_theta": 10000.0,
    "partial_rotary_factor": 0.5,
    "mrope_section": (1, 1, 1),
    "mrope_interleaved": True,
}


def test_dynamic_quant_keeps_scale_when_row_is_zero():
    x = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.0, 0.5]], dtype=torch.bfloat16)
    quantized, scale = ops.dynamic_quant(x)
    assert quantized.dtype is torch.int8
    assert torch.equal(scale[0], torch.ones_like(scale[0]))
    torch.testing.assert_close(x.float(), quantized.float() * scale, atol=0.02, rtol=0.02)


def test_project_requires_scales_and_matching_widths():
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    int8 = (torch.randint(-127, 128, (4, 8), dtype=torch.int8),)
    with pytest.raises(ValueError):
        ops.project(x, int8, (None,), [4])
    with pytest.raises(ValueError):
        ops.project(x, int8, (torch.ones(4),), [5])


def test_project_int8_is_close_to_the_float_projection():
    torch.manual_seed(0)
    x = torch.randn(5, 8, dtype=torch.bfloat16)
    weight = 0.1 * torch.randn(4, 8)
    scale = weight.abs().amax(-1) / 127
    quantized = (weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    (actual,) = ops.project(x, [quantized], [scale.reshape(4, 1)], [4])
    dequantized = F.linear(x.float(), quantized.float() * scale[:, None])
    torch.testing.assert_close(actual.float(), dequantized, atol=0.02, rtol=0.02)
    assert actual.dtype is torch.bfloat16


def _qsa_inputs(tokens: int, heads: int = 2, kv_heads: int = 1, head_dim: int = 12, index_heads: int = 2,
                index_dim: int = 8):
    generator = torch.Generator().manual_seed(3)
    qg = torch.randn(tokens, 2 * heads * head_dim, generator=generator)
    key = torch.randn(tokens, kv_heads * head_dim, generator=generator)
    value = torch.randn(tokens, kv_heads * head_dim, generator=generator)
    index = torch.randn(tokens, (index_heads + 1) * index_dim, generator=generator)
    positions = torch.arange(tokens, dtype=torch.long).unsqueeze(0).expand(3, -1).contiguous()
    return qg, key, value, index, positions


def _prolog(qg, key, value, index, positions, *, heads, kv_heads, head_dim, index_heads, index_dim):
    return ops.qsa_prolog(
        qg, key, value, index, positions, torch.zeros(head_dim), torch.zeros(head_dim),
        torch.zeros(index_dim), torch.zeros(index_dim), heads=heads, kv_heads=kv_heads, head_dim=head_dim,
        index_heads=index_heads, index_dim=index_dim, eps=1e-6, rope=ROPE, rotary_dim_source=head_dim,
    )


def test_qsa_prolog_splits_gate_and_rotates_only_the_partial_width():
    tokens, heads, kv_heads, head_dim, index_heads, index_dim = 6, 2, 1, 12, 2, 8
    qg, key, value, index, positions = _qsa_inputs(tokens)
    q_norm = torch.randn(head_dim)
    q, k, v, gate, iq, _ = ops.qsa_prolog(
        qg, key, value, index, positions, q_norm, torch.zeros(head_dim), torch.zeros(index_dim),
        torch.zeros(index_dim), heads=heads, kv_heads=kv_heads, head_dim=head_dim, index_heads=index_heads,
        index_dim=index_dim, eps=1e-6, rope=ROPE, rotary_dim_source=head_dim,
    )
    assert q.shape == (tokens, heads, head_dim) and k.shape == (tokens, kv_heads, head_dim)
    assert gate.shape == (tokens, heads, head_dim) and iq.shape == (tokens, index_heads, index_dim)
    table = rotary_table(positions, head_dim, ROPE, torch.float32)
    grouped, gate_expected = qg.view(tokens, heads, 2 * head_dim).chunk(2, dim=-1)
    torch.testing.assert_close(gate, gate_expected, atol=0, rtol=0)
    torch.testing.assert_close(q, apply_rotary(ops.gemma_norm(grouped, q_norm, 1e-6), table), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k, apply_rotary(ops.gemma_norm(key.view(tokens, kv_heads, head_dim),
                                                             torch.zeros(head_dim), 1e-6), table),
                               atol=1e-5, rtol=1e-5)
    # Gemma's (1 + w) parameterization: a zero weight is the plain RMSNorm, a nonzero one is not.
    plain = grouped * grouped.square().mean(-1, keepdim=True).add(1e-6).rsqrt() * (1 + q_norm)
    assert torch.allclose(q, apply_rotary(plain, table), atol=1e-5)
    torch.testing.assert_close(v, value.view(tokens, kv_heads, head_dim), atol=0, rtol=0)


def _pools(pages: int, page_size: int, kv_heads: int, head_dim: int, index_dim: int, compress: int):
    main_k = torch.zeros(pages, page_size, kv_heads, head_dim)
    main_v = torch.zeros_like(main_k)
    raw = torch.zeros(pages, page_size, index_dim)
    compressed = torch.zeros(pages, page_size // compress, index_dim)
    return [main_k.flatten(0, 1), main_v.flatten(0, 1), raw.flatten(0, 1), compressed.flatten(0, 1)]


def _attention(q, k, v, iq, ik, pools, req_to_token, token_slots, token_rows, positions, *, budget, compress=4):
    index_dim = iq.shape[-1]
    return ops.qsa_attention(
        q, k, v, iq, ik, pools, req_to_token, token_slots, token_rows, positions,
        index_q_norm=torch.zeros(index_dim), index_k_norm=torch.zeros(index_dim), eps=1e-6, rope=ROPE,
        rotary_dim_source=q.shape[-1], compress=compress, budget=budget,
    )


def test_qsa_attention_matches_full_causal_attention_without_a_budget():
    tokens, heads, kv_heads, head_dim, index_heads, index_dim = 9, 2, 1, 12, 2, 8
    qg, key, value, index, positions = _qsa_inputs(tokens, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
                                                   index_heads=index_heads, index_dim=index_dim)
    q, k, v, _, iq, ik = _prolog(qg, key, value, index, positions, heads=heads, kv_heads=kv_heads,
                                 head_dim=head_dim, index_heads=index_heads, index_dim=index_dim)
    pools = _pools(3, 8, kv_heads, head_dim, index_dim, 4)
    req_to_token = torch.arange(24, dtype=torch.int64).reshape(2, 12)
    token_rows = torch.full((tokens,), 1, dtype=torch.long)
    out = _attention(q, k, v, iq, ik, pools, req_to_token, req_to_token[1, :tokens], token_rows, positions[0],
                     budget=8)
    assert out.shape == (tokens, heads, head_dim)
    scores = torch.einsum("thd,shd->hts", q, k) / head_dim**0.5
    scores = scores.masked_fill(torch.triu(torch.ones(tokens, tokens, dtype=torch.bool), diagonal=1), float("-inf"))
    expected = torch.einsum("hts,shd->thd", scores.softmax(-1), v)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


def test_qsa_attention_reads_only_the_indexer_selected_groups():
    tokens, heads, kv_heads, head_dim, index_heads, index_dim = 9, 2, 1, 12, 2, 8
    qg, key, value, index, positions = _qsa_inputs(tokens, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
                                                   index_heads=index_heads, index_dim=index_dim)
    q, k, v, _, iq, ik = _prolog(qg, key, value, index, positions, heads=heads, kv_heads=kv_heads,
                                 head_dim=head_dim, index_heads=index_heads, index_dim=index_dim)
    pools = _pools(4, 8, kv_heads, head_dim, index_dim, 4)
    req_to_token = torch.arange(32, dtype=torch.int64).reshape(2, 16)
    token_rows = torch.full((tokens,), 1, dtype=torch.long)
    token_slots = req_to_token[1, :tokens]
    out = _attention(q, k, v, iq, ik, pools, req_to_token, token_slots, token_rows, positions[0], budget=1)
    # The reference left the caches it wrote behind: positions 0..7 are two complete groups at
    # physical slots 16..23, position 8 is the tail at slot 24.
    compressed, main_k, main_v = pools[3], pools[0], pools[1]
    group_slots = torch.tensor([16, 20]) // 4
    scores = (iq[tokens - 1].float() @ compressed[group_slots].t()).clamp_min(0).sum(0)
    chosen = int(scores.argmax())
    kept = list(range(4 * chosen, 4 * chosen + 4)) + [8]
    physical = req_to_token[1, kept]
    query = q[tokens - 1].reshape(1, kv_heads, -1, head_dim)
    keys = main_k[physical].transpose(0, 1).unsqueeze(0)
    values = main_v[physical].transpose(0, 1).unsqueeze(0)
    expected = F.scaled_dot_product_attention(query, keys, values, scale=head_dim**-0.5).reshape(heads, head_dim)
    torch.testing.assert_close(out[tokens - 1], expected, atol=1e-6, rtol=1e-6)
    # Had the other complete group been kept, the last row would attend to more than the tail.
    wider = req_to_token[1, [*range(8), 8]]
    keys = main_k[wider].transpose(0, 1).unsqueeze(0)
    values = main_v[wider].transpose(0, 1).unsqueeze(0)
    both = F.scaled_dot_product_attention(query, keys, values, scale=head_dim**-0.5).reshape(heads, head_dim)
    assert not torch.allclose(out[tokens - 1], both)


def test_qsa_attention_requires_four_token_compression():
    q, k, v, iq, ik = (torch.zeros(4, 1, 4) for _ in range(5))
    pools = _pools(1, 8, 1, 4, 4, 4)
    with pytest.raises(ValueError):
        _attention(q, k, v, iq, ik, pools, torch.zeros(2, 8, dtype=torch.long), torch.arange(4),
                   torch.ones(4, dtype=torch.long), torch.arange(4).unsqueeze(0).expand(3, -1), budget=4, compress=2)


def test_route_and_float_moe_match_a_per_slot_loop():
    tokens, hidden, experts, top_k, inner = 5, 6, 4, 2, 3
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(tokens, hidden, generator=generator, dtype=torch.bfloat16)
    router = torch.randn(experts, hidden, generator=generator)
    gate_up = torch.randn(experts, 2 * inner, hidden, generator=generator, dtype=torch.bfloat16)
    down = torch.randn(experts, hidden, inner, generator=generator, dtype=torch.bfloat16)
    ids, probs = ops.route(x, router, top_k, True)
    torch.testing.assert_close(probs.sum(-1), torch.ones(tokens), atol=1e-6, rtol=0)
    out = ops.float_moe(x, gate_up, down, ids, probs)
    expected = torch.zeros(tokens, hidden, dtype=torch.bfloat16)
    for row in range(tokens):
        for slot in range(top_k):
            expert = int(ids[row, slot])
            mixed = F.linear(x[row].float(), gate_up[expert].float()).to(torch.bfloat16)
            left, right = mixed.chunk(2)
            expected[row] += (probs[row, slot].to(torch.bfloat16) *
                              F.linear(F.silu(left) * right, down[expert]).to(torch.bfloat16))
    torch.testing.assert_close(out.float(), expected.float(), atol=1e-2, rtol=1e-2)
    padded = ids.clone()
    padded[0, 0] = -1
    dropped = ops.float_moe(x, gate_up, down, padded, probs)
    assert not torch.allclose(dropped[0], out[0])
    torch.testing.assert_close(dropped[1:], out[1:], atol=0, rtol=0)


def test_shared_float_matches_its_formula():
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(4, 6, generator=generator, dtype=torch.bfloat16)
    gate = torch.randn(3, 6, generator=generator)
    up = torch.randn(3, 6, generator=generator)
    down = torch.randn(6, 3, generator=generator)
    router = torch.randn(1, 6, generator=generator)
    out = ops.shared_float(x, gate, up, down, router)
    hidden = x.float()
    expected = F.linear(F.silu(F.linear(hidden, gate)) * F.linear(hidden, up), down) * \
        F.linear(hidden, router).sigmoid()
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)


def _scalar_hash(starts: list[int], tokens: list[int], context: list[list[int]], multipliers: list[int],
                 sizes: list[int], offsets: list[int], eos: int, heads_per_ngram: int,
                 ngram: int) -> list[list[int]]:
    """Independent per-token implementation of the ngram hash the kernel vectorizes."""
    out: list[list[int]] = []
    for request in range(len(starts) - 1):
        prompt = tokens[starts[request]:starts[request + 1]]
        sequence = [int(v) for v in context[request]] + [int(v) for v in prompt]
        segments, last_eos = [], -1
        for position, token in enumerate(sequence):
            segments.append(position - last_eos - 1)
            if token == eos:
                last_eos = position
        for column in range(len(prompt)):
            position = ngram - 1 + column
            row = []
            for size in range(2, ngram + 1):
                start = (size - 2) * heads_per_ngram
                mixed = sequence[position] * multipliers[0]
                for offset in range(1, size):
                    source = position - offset
                    value = sequence[source] if source >= 0 and segments[position] >= offset else eos
                    mixed = int(mixed) ^ (value * multipliers[offset])
                for head in range(heads_per_ngram):
                    row.append(int(mixed % sizes[start + head] + offsets[start + head]))
            out.append(row)
    return out


def test_ple_hash_matches_a_scalar_reference_with_eos_resets():
    tokens = [3, 4, 5, 6, 7, 9, 2, 3]
    starts = [0, 3, 5, 8]
    context = [[9, 9], [4, 5], [6, 7]]
    heads_per_ngram, ngram = 2, 3
    multipliers, sizes, offsets = [3, 5, 7], [11, 13, 17, 19], [0, 11, 24, 41]
    actual = ops.ple_hash(
        torch.tensor(tokens, dtype=torch.long), torch.tensor(starts, dtype=torch.long),
        torch.tensor(context, dtype=torch.long), torch.tensor(multipliers, dtype=torch.int64),
        torch.tensor(sizes, dtype=torch.int64), torch.tensor(offsets, dtype=torch.int64),
        eos=9, heads_per_ngram=heads_per_ngram, ngram=ngram,
    )
    expected = _scalar_hash(starts, tokens, context, multipliers, sizes, offsets, 9, heads_per_ngram, ngram)
    assert actual.tolist() == expected
    for row in expected:
        for index, value in enumerate(row):
            assert offsets[index] <= value < offsets[index] + sizes[index]


def test_ple_lookup_spans_shards():
    rows, width, parts = 4, 2, 3
    shards = [torch.arange(rows * width, dtype=torch.float32).reshape(rows, width) + 100 * part
              for part in range(parts)]
    ids = torch.tensor([[0, 1], [rows - 1, rows], [2 * rows + 1, 3 * rows - 1]], dtype=torch.long)
    out = ops.ple_lookup(ids, shards)
    expected = torch.stack([
        torch.stack([shards[0][0], shards[0][1]]),
        torch.stack([shards[0][rows - 1], shards[1][0]]),
        torch.stack([shards[2][1], shards[2][rows - 1]]),
    ])
    torch.testing.assert_close(out, expected.reshape(3, 4), atol=0, rtol=0)


def _manual_conv(inputs: torch.Tensor, state: torch.Tensor, weights: torch.Tensor, dilation: int):
    """Sliding dilated convolution over one row: out[t] = taps ending at input t, and the state."""
    kernel = weights.shape[-1]
    taps = torch.tensor([index * dilation for index in range(kernel)], dtype=torch.long)
    past = torch.cat((state, inputs.transpose(0, 1)), dim=1)
    outputs = []
    for step in range(inputs.shape[0]):
        window_end = state.shape[-1] + step
        columns = window_end - (kernel - 1) * dilation + taps
        outputs.append(F.silu((past[:, columns] * weights.squeeze(1)).sum(-1)))
    return torch.stack(outputs), past[:, -state.shape[-1]:]


def test_ple_conv_decode_matches_a_manual_dilated_window():
    channels, window, dilation = 3, 3, 2
    history = (window - 1) * dilation
    generator = torch.Generator().manual_seed(13)
    weights = torch.randn(channels, 1, window, generator=generator)
    pool = torch.zeros(3, channels, history)
    rows = torch.randn(2, channels, generator=generator)
    slots = torch.tensor([0], dtype=torch.long)
    state = torch.zeros(channels, history)
    for index in range(rows.shape[0]):
        out = ops.ple_conv(rows[index:index + 1], pool, slots, torch.tensor([0, 1], dtype=torch.long),
                           torch.tensor([index > 0]), weights.squeeze(1), dilation=dilation, decode=True)
        expected, state = _manual_conv(rows[index:index + 1], state, weights, dilation)
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(pool[0], state, atol=1e-6, rtol=1e-6)


def test_ple_conv_prefill_equals_decode_over_the_same_tokens():
    channels, tokens = 2, 5
    generator = torch.Generator().manual_seed(17)
    weights = torch.randn(channels, 1, 3, generator=generator)
    inputs = torch.randn(tokens, channels, generator=generator)
    prefill_pool, decode_pool = torch.zeros(2, channels, 2), torch.zeros(2, channels, 2)
    slots = torch.tensor([0], dtype=torch.long)
    prefill = ops.ple_conv(inputs, prefill_pool, slots, torch.tensor([0, tokens], dtype=torch.long),
                           torch.tensor([False]), weights.squeeze(1), dilation=1, decode=False)
    decoded = [ops.ple_conv(inputs[index:index + 1], decode_pool, slots,
                            torch.tensor([0, 1], dtype=torch.long), torch.tensor([True]), weights.squeeze(1),
                            dilation=1, decode=True) for index in range(tokens)]
    expected, state = _manual_conv(inputs, torch.zeros(channels, 2), weights, 1)
    torch.testing.assert_close(prefill, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(prefill, torch.cat(decoded), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(prefill_pool, decode_pool, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(prefill_pool[0], state, atol=1e-6, rtol=1e-6)


def test_ple_conv_verify_and_commit_keep_the_accepted_window():
    channels, steps, dilation, window = 2, 3, 1, 3
    generator = torch.Generator().manual_seed(19)
    weights = torch.randn(channels, 1, window, generator=generator)
    inputs = torch.randn(steps, channels, generator=generator)
    base = (window - 1) * dilation
    pool = torch.zeros(2, channels, base + steps)
    slots = torch.tensor([0], dtype=torch.long)
    state = torch.randn(channels, base)
    pool[0, :, :base] = state
    out = ops.ple_conv_verify(inputs, pool, slots, weights.squeeze(1), dilation=dilation, steps=steps)
    expected, _ = _manual_conv(inputs, state, weights, dilation)
    assert out.shape == inputs.shape
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
    for accepted in range(steps):
        ops.ple_commit(pool, slots, torch.tensor([accepted], dtype=torch.long),
                       torch.tensor([-1], dtype=torch.long), torch.tensor([-1], dtype=torch.long),
                       verify_width=steps)
        # The committed window ends at the accepted token, so the next decode starts from it.
        window = torch.cat((state, inputs[:accepted + 1].transpose(0, 1)), dim=1)[:, -base:]
        torch.testing.assert_close(pool[0, :, :base], window, atol=1e-6, rtol=1e-6)
        following = torch.randn(1, channels, generator=torch.Generator().manual_seed(23))
        expected_next, _ = _manual_conv(following, window, weights, dilation)
        actual_next = ops.ple_conv(following, pool[..., :base], slots, torch.tensor([0, 1], dtype=torch.long),
                                   torch.tensor([True]), weights.squeeze(1), dilation=dilation, decode=True)
        torch.testing.assert_close(actual_next, expected_next, atol=1e-6, rtol=1e-6)
        pool[0, :, :base] = state


def test_context_after_resets_at_eos_and_keeps_the_tail():
    context = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
    out = ops.context_after(context, torch.tensor([5, 6, 9, 7, 8]), [2, 3], eos=9)
    assert out.tolist() == [[5, 6], [7, 8]]
    trimmed = ops.context_after(context, torch.tensor([1, 2, 3, 4]), [4, 0], eos=9)
    assert trimmed.tolist() == [[3, 4], [3, 4]]
