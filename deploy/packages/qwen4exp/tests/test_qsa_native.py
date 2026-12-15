"""Equivalence and structure of the opt-in batched QSA attention arm.

The batched arm (``ascend.qsa_group_attention``) must return exactly what the per-token
reference transaction returns, for both phases and for the same cache side effects. The
structural assertions count the host round trips (``Tensor.item``) and the Python iterations of
each arm: the reference reads three scalars back per token and loops per token, the batched arm
must read none back and loop only per request (plus one iteration per query chunk in a long
prefill). No performance numbers are claimed here; these are call-count facts on CPU.
"""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "units"))

ops = import_module("kernels.qwen4exp.ops")
KernelUnit = import_module("kernels.qwen4exp.unit").Unit
catalog_module = import_module("core.kernels.unit")

HEADS, KV_HEADS, HEAD_DIM, INDEX_HEADS, INDEX_DIM = 2, 1, 12, 2, 8


def test_projection_builds_packed_bank_only_when_needed(monkeypatch):
    qsa = import_module("layers.qwen4exp.qsa")
    weights = [torch.arange(n * 4, dtype=torch.int8).reshape(n, 4) for n in (4, 2, 2, 4)]
    scales = [torch.ones(len(w)) for w in weights]
    widths = [len(w) for w in weights]
    x = torch.ones((2, 4), dtype=torch.bfloat16)
    expected = torch.cat(weights).t().contiguous(), torch.cat(scales)

    def split(x, separate, packed, widths):
        assert packed is None
        return tuple(w for w, _ in separate)

    def other(x, separate, packed, widths):
        assert all(torch.equal(a, b) for a, b in zip(packed, expected))
        return packed[0].split(widths, dim=1)

    setattr(split, "requires_packed_bank", False)
    impl = [split]
    layer = qsa.QsaLayer(None, lambda phase, key: impl[0], None, None, native=True)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "cat", lambda *a, **kw: pytest.fail("unexpected concatenation"))
        actual = layer._project("decode", x, weights, scales, widths)
    impl[0] = other
    reloaded = layer._project("decode", x, weights, scales, widths)
    assert len(actual) == len(reloaded) == 4
    assert all(torch.equal(a, b) for a, b in zip(actual, reloaded))


PAGE, PAGES_PER_REQUEST = 8, 3
BUDGET = 8
ROPE = {
    "rope_theta": 10000.0,
    "partial_rotary_factor": 0.5,
    "mrope_section": (1, 1, 1),
    "mrope_interleaved": True,
}


def scenario(lengths: tuple[int, ...], *, budget: int = BUDGET, starts: tuple[int, ...] | None = None,
             seed: int = 3, dtype: torch.dtype = torch.float32, chunk: int = 256):
    """Packed tokens of several requests, their paged cache and the host step layout."""
    device = torch.device("cpu")
    starts = tuple(0 for _ in lengths) if starts is None else starts
    generator = torch.Generator().manual_seed(seed)
    total = sum(lengths)
    qg = torch.randn(total, 2 * HEADS * HEAD_DIM, generator=generator)
    key = torch.randn(total, KV_HEADS * HEAD_DIM, generator=generator)
    value = torch.randn(total, KV_HEADS * HEAD_DIM, generator=generator)
    index = torch.randn(total, (INDEX_HEADS + 1) * INDEX_DIM, generator=generator)
    positions = torch.cat([torch.arange(start, start + count, dtype=torch.long)
                           for start, count in zip(starts, lengths, strict=True)])
    token_rows = torch.cat([torch.full((count,), request + 1, dtype=torch.long)
                            for request, count in enumerate(lengths)])
    rows = len(lengths) + 1
    pages = max(PAGES_PER_REQUEST, -(-max(start + count for start, count in zip(starts, lengths, strict=True)) // PAGE))
    req_to_token = torch.zeros(rows, pages * PAGE, dtype=torch.long)
    for request in range(len(lengths)):
        for page in range(pages):
            item = request * pages + page + 1
            req_to_token[request + 1, page * PAGE:(page + 1) * PAGE] = \
                torch.arange(item * PAGE, item * PAGE + PAGE)
    token_slots = req_to_token[token_rows, positions]
    q, k, v, _, iq, ik = ops.qsa_prolog(
        qg, key, value, index, positions.unsqueeze(0).expand(3, -1).contiguous(),
        torch.zeros(HEAD_DIM), torch.zeros(HEAD_DIM), torch.zeros(INDEX_DIM), torch.zeros(INDEX_DIM),
        heads=HEADS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, index_heads=INDEX_HEADS, index_dim=INDEX_DIM,
        eps=1e-6, rope=ROPE, rotary_dim_source=HEAD_DIM,
    )
    if dtype != torch.float32:
        q, k, v, iq, ik = (tensor.to(dtype) for tensor in (q, k, v, iq, ik))
    pools = [
        torch.zeros((rows - 1) * pages + 1, PAGE, KV_HEADS, HEAD_DIM, dtype=q.dtype),
        torch.zeros((rows - 1) * pages + 1, PAGE, KV_HEADS, HEAD_DIM, dtype=q.dtype),
        torch.zeros((rows - 1) * pages + 1, PAGE, INDEX_DIM, dtype=q.dtype),
        torch.zeros((rows - 1) * pages + 1, PAGE // 4, INDEX_DIM, dtype=q.dtype),
    ]
    pools = [tensor.flatten(0, 1) for tensor in pools]
    layout = []
    offset = 0
    for request, count in enumerate(lengths):
        layout.append({"row": request + 1, "begin": offset, "tokens": count, "start": starts[request]})
        offset += count
    call = dict(
        q=q, k=k, v=v, index_q=iq, index_k=ik, req_to_token=req_to_token, token_slots=token_slots,
        token_rows=token_rows, positions=positions, index_q_norm=torch.zeros(INDEX_DIM),
        index_k_norm=torch.zeros(INDEX_DIM), eps=1e-6, rope=ROPE, rotary_dim_source=HEAD_DIM,
        compress=4, budget=budget, layout=tuple(layout), query_chunk=chunk,
    )
    return SimpleNamespace(device=device, pools=pools, call=call, lengths=lengths, layout=layout)


def _reference(case: SimpleNamespace):
    pools = [tensor.clone() for tensor in case.pools]
    return ops.qsa_attention(pools=pools, **case.call), pools


def _batched(case: SimpleNamespace):
    pools = [tensor.clone() for tensor in case.pools]
    return ops.qsa_attention_batched(pools=pools, **case.call), pools


def _close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Attention math is not bitwise comparable to the per-token gather (different reduction
    order: masked full prefix vs gathered selected keys). Measured 2.4e-7 in float32; bf16 uses
    its own rounding. Cache writes below are compared exactly."""
    if actual.dtype is torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    else:
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("lengths", [(9,), (9, 5), (2, 3, 4)])
def test_prefill_is_numerically_equal_and_writes_the_same_cache(lengths):
    case = scenario(lengths)
    reference, reference_pools = _reference(case)
    batched, batched_pools = _batched(case)
    _close(batched, reference)
    for actual, wanted in zip(batched_pools, reference_pools, strict=True):
        assert torch.equal(actual, wanted)


@pytest.mark.parametrize("budget", [1, 2, 4])
def test_budget_limited_selection_is_numerically_equal(budget):
    case = scenario((13, 9), budget=budget)
    reference, _ = _reference(case)
    batched, _ = _batched(case)
    _close(batched, reference)


def test_group_compression_is_equal_after_one_and_many_steps():
    # A second prefill step continues both requests: the indexer groups of the first step are
    # read by the second, so compression must match too.
    first = scenario((6, 3))
    reference, reference_pools = _reference(first)
    batched, batched_pools = _batched(first)
    _close(batched, reference)
    assert torch.equal(batched_pools[3], reference_pools[3])
    second = scenario((4, 5), starts=(6, 3), seed=9)
    second.pools = reference_pools
    reference_second, reference_pools = _reference(second)
    second.pools = batched_pools
    batched_second, batched_pools = _batched(second)
    _close(batched_second, reference_second)
    for actual, wanted in zip(batched_pools, reference_pools, strict=True):
        assert torch.equal(actual, wanted)


def test_decode_step_is_numerically_equal():
    prefill = scenario((9, 5))
    _, pools = _reference(prefill)
    decode = scenario((1, 1), starts=(9, 5), seed=11)
    decode.pools = [tensor.clone() for tensor in pools]
    reference, reference_pools = _reference(decode)
    decode.pools = [tensor.clone() for tensor in pools]
    batched, batched_pools = _batched(decode)
    assert reference.shape == batched.shape == (2, HEADS, HEAD_DIM)
    _close(batched, reference)
    for actual, wanted in zip(batched_pools, reference_pools, strict=True):
        assert torch.equal(actual, wanted)


def test_bf16_prefill_stays_within_bf16_rounding_of_the_reference():
    case = scenario((9, 5), dtype=torch.bfloat16)
    reference = _reference(case)[0]
    batched = _batched(case)[0]
    assert batched.dtype is torch.bfloat16
    _close(batched, reference)


def test_chunked_prefill_is_numerically_equal():
    case = scenario((13, 9), chunk=4)
    reference = _reference(case)[0]
    batched = _batched(case)[0]
    _close(batched, reference)


def test_tail_and_incomplete_groups_are_equal():
    # Lengths 1 and 2 leave one incomplete group and no tail beyond it; 5 and 7 mix both.
    for lengths in [(1,), (2,), (5,), (7,), (5, 7)]:
        case = scenario(lengths)
        reference = _reference(case)[0]
        batched = _batched(case)[0]
        _close(batched, reference)


def test_batched_arm_reads_no_device_scalar_back(monkeypatch):
    case = scenario((9, 5))
    calls = {"item": 0}
    original = torch.Tensor.item

    def counting(self):
        calls["item"] += 1
        return original(self)

    monkeypatch.setattr(torch.Tensor, "item", counting)
    _reference(case)
    reference_items = calls["item"]
    calls["item"] = 0
    _batched(case)
    batched_items = calls["item"]
    # Three scalars per token (row, position, slot) plus one per completed group; zero for the
    # batched arm, which is the whole point of the arm.
    assert reference_items >= 3 * sum(case.lengths)
    assert batched_items == 0


def test_batched_arm_iterates_per_request_not_per_token(monkeypatch):
    case = scenario((13, 9, 9))
    writes = {"n": 0}
    requests = {"n": 0}
    original_write = ops._write_token
    original_attend = ops._qsa_attend_request

    def counting_write(pool, slot, value):
        writes["n"] += 1
        return original_write(pool, slot, value)

    def counting_attend(*args, **kwargs):
        requests["n"] += 1
        return original_attend(*args, **kwargs)

    monkeypatch.setattr(ops, "_write_token", counting_write)
    monkeypatch.setattr(ops, "_qsa_attend_request", counting_attend)
    reference = _reference(case)[0]
    reference_writes = writes["n"]
    writes["n"] = 0
    batched = _batched(case)[0]
    _close(batched, reference)
    assert reference_writes == 3 * sum(case.lengths)
    assert writes["n"] == 0
    assert requests["n"] == len(case.lengths)


def test_layer_switches_the_attention_definition_only_when_enabled():
    qsa = import_module("layers.qwen4exp.qsa")
    text = import_module("models.qwen4exp_spec").Qwen4ExpConfig.from_hf(real_config()).text

    class Recording:
        def __init__(self):
            self.calls: dict[str, dict[str, dict[str, int]]] | None = None

        def resolve(self, calls):
            self.calls = calls
            return {}

    for enabled, expected in ((False, "qwen4exp.qsa_attention@1"),
                              (True, "qwen4exp.qsa_attention_batched@1")):
        kernels = Recording()
        layer = qsa.QsaLayer(None, kernels, None, text, native=False, native_attention=enabled)
        layer.resolve([])
        assert kernels.calls is not None
        assert set(kernels.calls["prefill"]) == {
            "qwen4exp.project@1", "qwen4exp.qsa_prolog@1", expected}
        assert expected in kernels.calls["decode"]


def test_batched_arm_requires_a_layout():
    case = scenario((4,))
    with pytest.raises(ValueError, match="step layout"):
        ops.qsa_attention_batched(pools=[tensor.clone() for tensor in case.pools],
                                  **{**case.call, "layout": ()})
    with pytest.raises(ValueError):
        ops.qsa_attention_batched(pools=[tensor.clone() for tensor in case.pools],
                                  **{**case.call, "compress": 2})


def _catalog():
    class Context:
        def __init__(self):
            self.catalog = catalog_module.KernelCatalog([])
            self.services = {"kernels.catalog@1": self.catalog}

        def use(self, name):
            return self.services[name]

        def register(self, registry, item, label=None):
            return self.services[registry].register(item)

    ctx = Context()
    KernelUnit(ctx, {})
    return ctx.catalog


def test_default_selection_keeps_the_reference_solution():
    catalog = _catalog()
    assert catalog.solutions("qwen4exp.qsa_attention@1") == ["reference.qsa_attention"]
    assert catalog.solutions("qwen4exp.qsa_attention_batched@1") == [
        "ascend.qsa_group_attention", "reference.qsa_attention_batched"]
    shape = {"hidden": 2560, "bf16": 1}
    assert catalog.select("qwen4exp.qsa_attention@1", shape).solution == "reference.qsa_attention"
    assert catalog.select("qwen4exp.qsa_attention_batched@1", shape).solution == "ascend.qsa_group_attention"
    # A named reference backend still resolves the batched definition to a working solution.
    assert catalog.select("qwen4exp.qsa_attention_batched@1", shape, "reference").solution == \
        "reference.qsa_attention_batched"


def test_real_shape_gate_of_the_target_qsa():
    """The target's page/head geometry, asserted on the config numbers only (not executed)."""
    config = import_module("models.qwen4exp_spec").Qwen4ExpConfig.from_hf(real_config())
    text = config.text
    assert (text.layers, text.heads, text.kv_heads, text.head_dim) == (48, 24, 2, 256)
    assert text.indexer_heads == 4 and text.indexer_dim == 128
    assert text.indexer_compress == 4 and text.indexer_budget == 2048
    page = 128
    # The layer's page geometry: a page holds whole four-token groups and the packer's gather is
    # page-major; the shape gate of the kernels-w8a8 grouped kernel is page 128 / dim 256 / kv 2.
    assert page % text.indexer_compress == 0
    assert text.head_dim == 256 and text.kv_heads == 2 and text.heads == 24
    # The layer's definition shape dict (`QsaLayer.resolve`) carries hidden and the bf16 flag.
    assert {"hidden": text.hidden, "bf16": int(text.mamba_ssm_dtype == "float32")} == \
        {"hidden": 2560, "bf16": 1}
    # Interleaved partial mRoPE width the prolog uses for both Q/K and the indexer rows.
    assert int(text.head_dim * text.rope.partial_factor) == 64
    assert sum(text.rope.mrope_section) * 2 == 64


def real_config() -> dict[str, Any]:
    kinds = ["full_attention" if (layer + 1) % 4 == 0 else "linear_attention" for layer in range(48)]
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "language_model_only": True,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "text_config": {
            "hidden_size": 2560, "vocab_size": 248320, "eos_token_id": 248044,
            "num_hidden_layers": 48, "layer_types": kinds, "full_attention_interval": 4,
            "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640, "hc_count": 4, "hc_lowrank": 320,
            "rms_norm_eps": 1e-6, "indexer_n_heads": 4, "indexer_kv_heads": 1,
            "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "ngram_size": 3, "ngram_vocab_size_base": 20000000, "split_ngram_parts": 128,
            "heads_per_ngram": 8, "make_ngram_vocab_size_divisible_by": 128,
            "ple_layer_ids": [2], "ple_embed_dim": 2560, "ple_conv_kernel_size": 4,
            "max_position_embeddings": 262144, "mamba_ssm_dtype": "float32",
            "output_gate_type": "sigmoid",
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                "mrope_section": [11, 11, 10], "mrope_interleaved": True},
            "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
            "mtp": {"hybrid": True, "num_hidden_layers": 1, "layer_types": ["full_attention"],
                    "rope_theta": 10000000, "mtp_use_hidden_state_from_layer": None},
        },
    }
