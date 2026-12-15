"""Three QSA attention arms compared on CPU: reference / t34 batched / decode batch kernel.

Gates (reviewer conclusion): cache writes G0 = bitwise equal to the reference transaction;
attention output G1 = every element within the output dtype's ULP budget of the reference.
The third arm is decode-only: it runs the split-pool batch kernel
(``qsa.group_attention_batch_split@1``) over host-built selection metadata, with the batch
chunked by the kernel's 32-request cap. Synthetic tensors on CPU; the NPU solution
(``ascend.qsa_group_gather_batch_split``) is unverified here.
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
decode_batch = import_module("layers.qwen4exp.qsa_decode_batch")
qsa = import_module("layers.qwen4exp.qsa")
catalog_module = import_module("core.kernels.unit")
solutions_module = import_module("layers.solutions")
w8a8_qsa = import_module("kernels.w8a8.qsa")

HEADS, KV_HEADS, HEAD_DIM, INDEX_HEADS, INDEX_DIM = 24, 2, 256, 4, 128
PAGE, BUDGET = 8, 8
ROPE = {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
        "mrope_section": (11, 11, 10), "mrope_interleaved": True}


def _prolog(qg, key, value, index, positions):
    return ops.qsa_prolog(
        qg, key, value, index, positions.unsqueeze(0).expand(3, -1).contiguous(),
        torch.zeros(HEAD_DIM), torch.zeros(HEAD_DIM), torch.zeros(INDEX_DIM), torch.zeros(INDEX_DIM),
        heads=HEADS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, index_heads=INDEX_HEADS, index_dim=INDEX_DIM,
        eps=1e-6, rope=ROPE, rotary_dim_source=HEAD_DIM,
    )


def _random_inputs(total: int, seed: int):
    generator = torch.Generator().manual_seed(seed)

    def draw(rows: int, width: int) -> torch.Tensor:
        return torch.randn(rows, width, generator=generator).bfloat16()

    return (draw(total, 2 * HEADS * HEAD_DIM), draw(total, KV_HEADS * HEAD_DIM),
            draw(total, KV_HEADS * HEAD_DIM), draw(total, (INDEX_HEADS + 1) * INDEX_DIM))


class Case:
    """A step over packed requests whose pool already holds ``starts`` prompt tokens each."""

    def __init__(self, lengths: tuple[int, ...], starts: tuple[int, ...], *, budget: int = BUDGET,
                 seed: int = 3) -> None:
        self.lengths, self.starts, self.budget = lengths, starts, budget
        requests = len(lengths)
        rows = requests + 1
        self.pages = max(3, -(-max(start + count for start, count in zip(starts, lengths, strict=True))
                              // PAGE))
        self.req_to_token = torch.zeros(rows, self.pages * PAGE, dtype=torch.long)
        for request in range(requests):
            for page in range(self.pages):
                item = request * self.pages + page + 1
                self.req_to_token[request + 1, page * PAGE:(page + 1) * PAGE] = \
                    torch.arange(item * PAGE, item * PAGE + PAGE)
        self.items = requests * self.pages + 1
        self.pools = [torch.zeros(self.items, PAGE, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16),
                      torch.zeros(self.items, PAGE, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16),
                      torch.zeros(self.items, PAGE, INDEX_DIM, dtype=torch.bfloat16),
                      torch.zeros(self.items, PAGE // 4, INDEX_DIM, dtype=torch.bfloat16)]
        self.pools = [tensor.flatten(0, 1) for tensor in self.pools]
        # Prompt step first, through the t34 arm, so every later arm starts from the same cache.
        prompt = self.step(tuple(starts), tuple(0 for _ in starts), arm="batched")
        assert prompt.shape[0] == sum(starts)

    def step(self, lengths: tuple[int, ...], starts: tuple[int, ...], *, arm: str = "reference", kernel=None):
        total = sum(lengths)
        qg, key, value, index = _random_inputs(total, seed=3 + sum(starts) + total)
        positions = torch.cat([torch.arange(start, start + count, dtype=torch.long)
                               for start, count in zip(starts, lengths, strict=True)])
        token_rows = torch.cat([torch.full((count,), request + 1, dtype=torch.long)
                                for request, count in enumerate(lengths)])
        q, k, v, _gate, iq, ik = _prolog(qg, key, value, index, positions)
        layout = []
        offset = 0
        for request, count in enumerate(lengths):
            layout.append({"row": request + 1, "begin": offset, "tokens": count, "start": starts[request]})
            offset += count
        call = dict(q=q, k=k, v=v, index_q=iq, index_k=ik, req_to_token=self.req_to_token,
                    token_slots=self.req_to_token[token_rows, positions], token_rows=token_rows,
                    positions=positions, index_q_norm=torch.zeros(INDEX_DIM),
                    index_k_norm=torch.zeros(INDEX_DIM), eps=1e-6, rope=ROPE,
                    rotary_dim_source=HEAD_DIM, compress=4, budget=self.budget, layout=tuple(layout))
        self.last_call = call
        return self.run(call, arm, kernel)

    def run(self, call: dict[str, Any], arm: str, kernel=None):
        pools = [tensor.clone() for tensor in self.pools]
        call = {**call, "pools": pools}
        if arm == "reference":
            out = ops.qsa_attention(**call)
        elif arm == "batched":
            out = ops.qsa_attention_batched(**call)
        elif arm == "kernel":
            assert kernel is not None
            ops.qsa_cache_update(**call)
            case = {"q": call["q"], "index_q": call["index_q"], "compressed": pools[3],
                    "req_to_token": call["req_to_token"], "token_rows": call["token_rows"],
                    "key_flat": pools[0], "value_flat": pools[1], "layout": call["layout"]}
            meta = decode_batch.build(case, page_size=PAGE, budget=call["budget"], compress=4)
            out = decode_batch.attend(case, meta, kernel, page_size=PAGE, keyword_max_groups=True)
            self.last_meta = meta
        else:
            raise AssertionError(arm)
        self.last_pools = pools
        return out


@pytest.mark.parametrize("width", [2, 4])
def test_verify_split_candidates_have_independent_causal_prefixes(width):
    starts = (7, 10)
    lengths = (width, width)
    case = Case(lengths, starts)
    # Case.run clones its input pools. Carry the actual prompt KV into both arms.
    case.pools = case.last_pools
    case.step(lengths, starts, arm="reference")
    original = case.last_pools
    layer = qsa.QsaLayer(None, None, None, None, native=True, native_attention=True, batch_kernel=True)
    def column(xs):
        return SimpleNamespace(values=lambda: xs)
    plan = SimpleNamespace(rows=column([0, 1]), num_tokens=column(lengths), positions=column(starts), phase="decode")
    layer.prepare(SimpleNamespace(binding=SimpleNamespace(buffers=lambda: {"req_to_token": case.req_to_token})),
                  plan, None)
    call = {**case.last_call, "layout": layer.metadata.layout}
    actual = case.run(call, "kernel", _kernel(_catalog()))
    assert case.last_meta["token_counts"] == [s + i + 1 for s in starts for i in range(width)]
    assert all(torch.equal(x, y) for x, y in zip(original, case.last_pools, strict=True))
    # Replay the deployed one-token kernel with no future keys in the cache.
    packed = {"q", "k", "v", "index_q", "index_k", "token_slots", "token_rows", "positions"}
    serial = []
    for i, entry in enumerate(layer.metadata.layout):
        row = {key: (value[i:i + 1] if key in packed else value) for key, value in call.items()}
        row["layout"] = [dict(entry, begin=0)]
        serial.append(case.run(row, "kernel", _kernel(_catalog())))
        case.pools = case.last_pools
    assert all(torch.equal(x, y) for x, y in zip(original, case.pools, strict=True))
    _g1(actual, torch.cat(serial))


def _catalog(capabilities=()):
    class Context:
        def __init__(self):
            self.catalog = catalog_module.KernelCatalog(capabilities)
            self.services = {"kernels.catalog@1": self.catalog}

        def use(self, name):
            return self.services[name]

        def register(self, registry, item, label=None):
            return self.services[registry].register(item)

    ctx = Context()
    KernelUnit(ctx, {})
    w8a8_qsa.register_group_attention_split(ctx.catalog.register)
    return ctx.catalog


def _kernel(catalog):
    """The native split-batch kernel body (its registration is NPU-gated; the function is plain
    torch, so CPU tests exercise its real chunking/masking, and the catalog fallback is checked
    in ``test_catalog_fallback_is_the_explicit_reference``)."""
    del catalog
    return w8a8_qsa.attend_groups_batch_split


def _ulp(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    finfo = torch.finfo(expected.dtype)
    spacing = torch.where(expected == 0, torch.full_like(expected, finfo.tiny),
                          finfo.eps * expected.abs())
    return (actual - expected).abs() / spacing


def _g1(actual: torch.Tensor, expected: torch.Tensor, *, ulps: float = 1.0) -> dict[str, Any]:
    ulp = _ulp(actual, expected)
    report = {"max_ulp": float(ulp.max().item()), "over_budget": int((ulp > ulps).sum().item()),
              "elements": int(ulp.numel()), "budget_ulps": ulps}
    assert report["max_ulp"] <= ulps, report
    return report


@pytest.mark.parametrize(
    "starts",
    [
        (9, 5, 2),      # mixed complete counts and tails
        (7, 11),        # tail length 0: the just-completed group is selectable
        (0, 1, 2, 3),   # zero complete groups: tail only (budget has nothing to select)
    ],
)
def test_decode_batch_kernel_matches_the_reference(starts):
    catalog = _catalog()
    case = Case(tuple(1 for _ in starts), starts)
    reference = case.step(tuple(1 for _ in starts), starts, arm="reference")
    reference_pools = case.last_pools
    batched = case.step(tuple(1 for _ in starts), starts, arm="batched")
    batched_pools = case.last_pools
    kernel_out = case.step(tuple(1 for _ in starts), starts, arm="kernel", kernel=_kernel(catalog))
    kernel_pools, meta = case.last_pools, case.last_meta
    for actual, wanted in zip(kernel_pools, reference_pools, strict=True):
        assert torch.equal(actual, wanted), "cache writes must stay bitwise equal (G0)"
    for actual, wanted in zip(batched_pools, reference_pools, strict=True):
        assert torch.equal(actual, wanted)
    _g1(batched, reference)
    report = _g1(kernel_out, reference)
    assert meta["chunks"] == [len(starts)] and meta["max_groups"] >= 1
    assert report["elements"] == len(starts) * HEADS * HEAD_DIM


@pytest.mark.parametrize("budget", [1, 2, 4])
def test_budget_limited_decode_matches(budget):
    catalog = _catalog()
    case = Case((1, 1, 1), (9, 5, 2), budget=budget)
    reference = case.step((1, 1, 1), (9, 5, 2), arm="reference")
    kernel_out = case.step((1, 1, 1), (9, 5, 2), arm="kernel", kernel=_kernel(catalog))
    _g1(kernel_out, reference)
    assert case.last_meta["max_groups"] <= budget + 1


@pytest.mark.parametrize("count", [31, 32])
def test_wide_decode_batches_use_one_kernel_call(count):
    catalog = _catalog()
    starts = tuple(5 + (request % 4) for request in range(count))
    case = Case(tuple(1 for _ in range(count)), starts, budget=2)
    reference = case.step(tuple(1 for _ in range(count)), starts, arm="reference")
    kernel_out = case.step(tuple(1 for _ in range(count)), starts, arm="kernel", kernel=_kernel(catalog))
    assert case.last_meta["chunks"] == [count]
    _g1(kernel_out, reference)


def test_batch_over_the_request_cap_is_chunked_not_per_request():
    catalog = _catalog()
    count = 40
    starts = tuple(5 + (request % 4) for request in range(count))
    case = Case(tuple(1 for _ in range(count)), starts, budget=2)
    reference = case.step(tuple(1 for _ in range(count)), starts, arm="reference")
    kernel_out = case.step(tuple(1 for _ in range(count)), starts, arm="kernel", kernel=_kernel(catalog))
    assert case.last_meta["chunks"] == [32, 8]
    assert decode_batch.expected_calls(count) == 2
    _g1(kernel_out, reference)


def _resolve_batch_selection(capabilities, *, batch=32, page_size=128, budget=2048, bf16=True):
    """Resolve through the production catalog/wrapper, without executing a device kernel."""
    text = SimpleNamespace(hidden=2560, mamba_ssm_dtype="float32", head_dim=HEAD_DIM,
                           kv_heads=KV_HEADS, heads=HEADS, indexer_budget=budget)
    catalog = _catalog(capabilities)
    config = {"qwen4exp.backend": "auto", "qwen4exp.prefill_backend": "",
              "qwen4exp.decode_backend": ""}
    kernels = solutions_module.Kernels(catalog, config, "qwen4exp")
    layer = qsa.QsaLayer(catalog, kernels, None, text, native=False, native_attention=True,
                         batch_kernel=True, page_size=page_size, batch=batch, bf16=bf16)
    resolution = layer.resolve([])
    return resolution["decode"][qsa.QsaLayer.BATCH_SPLIT], kernels.calls["decode"][qsa.QsaLayer.BATCH_SPLIT]


def test_target_shape_selects_the_native_split_kernel_on_npu():
    selected, shape = _resolve_batch_selection(["npu"])
    assert selected == "ascend.qsa_group_gather_batch_split"
    assert shape == {
        "hidden": 2560,
        "page_size": 128,
        "dim": 256,
        "kv_heads": 2,
        "heads": 24,
        "bf16": 1,
        "batch": 32,
        "max_groups": 2049,
    }


def test_the_same_target_shape_stays_on_the_cpu_eligible_reference():
    selected, shape = _resolve_batch_selection([])
    assert selected == "reference.qsa_group_batch_split (fallback)"
    assert shape["batch"] == 32 and shape["max_groups"] == 2049 and shape["bf16"] == 1


@pytest.mark.parametrize("batch", [0, 33, 64])
def test_batch_outside_the_native_cap_falls_back_explicitly(batch):
    selected, shape = _resolve_batch_selection(["npu"], batch=batch)
    assert selected == "reference.qsa_group_batch_split (fallback)"
    assert shape["batch"] == batch


@pytest.mark.parametrize(
    ("field", "value"),
    [("page_size", 64), ("budget", 4096), ("bf16", False)],
)
def test_other_shape_mismatches_also_fall_back_explicitly(field, value):
    selected, shape = _resolve_batch_selection(["npu"], **{field: value})
    assert selected == "reference.qsa_group_batch_split (fallback)"
    if field == "budget":
        assert shape["max_groups"] == 4097
    elif field == "bf16":
        assert shape["bf16"] == 0
    else:
        assert shape[field] == value


def test_catalog_fallback_is_the_explicit_reference():
    """On a worker without an NPU the definition resolves to its per-request reference; the
    native id keeps the ``npu`` requirement so a CPU build never claims the grouped kernel."""
    catalog = _catalog()
    definition = catalog.select("qsa.group_attention_batch_split@1", {})
    assert definition.solution == "reference.qsa_group_batch_split"
    assert "ascend.qsa_group_gather_batch_split" in catalog.solutions("qsa.group_attention_batch_split@1")


def test_chunk_planning_follows_the_kernel_caps():
    assert [decode_batch.expected_calls(n) for n in (1, 32, 33, 64)] == [1, 1, 2, 2]
    assert w8a8_qsa.plan_batch_chunks(32, 2048) == [16, 16]
    assert w8a8_qsa.plan_batch_chunks(32, 4096) == [11, 11, 10]


def test_mode_selection_and_flags():
    text = SimpleNamespace(hidden=2560, mamba_ssm_dtype="float32", head_dim=HEAD_DIM,
                           kv_heads=KV_HEADS, heads=HEADS, indexer_budget=BUDGET)
    class Recording:
        def __init__(self):
            self.calls: dict[str, dict[str, dict[str, int]]] | None = None

        def resolve(self, calls):
            self.calls = calls
            return {}

    expectations = {
        "reference": ("qwen4exp.qsa_attention@1", "qwen4exp.qsa_attention@1"),
        "batched": (qsa.QsaLayer.NATIVE_ATTENTION, qsa.QsaLayer.NATIVE_ATTENTION),
        "kernel": (qsa.QsaLayer.NATIVE_ATTENTION, qsa.QsaLayer.CACHE_UPDATE),
    }
    for mode, (prefill, decode) in expectations.items():
        kernels = Recording()
        qsa.QsaLayer(None, kernels, None, text, native=False,
                     native_attention=mode != "reference",
                     batch_kernel=mode == "kernel").resolve([])
        assert kernels.calls is not None
        assert prefill in kernels.calls["prefill"]
        assert decode in kernels.calls["decode"]
        if mode == "kernel":
            assert qsa.QsaLayer.BATCH_SPLIT in kernels.calls["decode"]
            assert qsa.QsaLayer.BATCH_SPLIT not in kernels.calls["prefill"]
        else:
            assert qsa.QsaLayer.BATCH_SPLIT not in kernels.calls["decode"]

    unit = import_module("layers.qwen4exp.unit")
    with pytest.raises(ValueError, match="needs qwen4exp.qsa_native"):
        unit.validate_flags({"qwen4exp.qsa_native": False, "qwen4exp.qsa_batch_kernel": True})
    unit.validate_flags({"qwen4exp.qsa_native": True, "qwen4exp.qsa_batch_kernel": True})
    unit.validate_flags({"qwen4exp.qsa_native": False, "qwen4exp.qsa_batch_kernel": False})


@pytest.mark.parametrize("budget", [2, 64])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("starts", [(3, 15), (11, 19)])
def test_layer_flat_cache_decode_page_geometry_and_fast_metadata(budget, fast, starts):
    lengths = (2, 2)
    case = Case(lengths, starts, budget=budget)
    case.pools = case.last_pools
    reference = case.step(lengths, starts, arm="reference")
    reference_pools = case.last_pools
    call = case.last_call
    text = SimpleNamespace(indexer_compress=4, indexer_budget=budget, eps=1e-6, head_dim=HEAD_DIM)
    def attend(*args, **kwargs):
        assert kwargs["page_size"] == PAGE
        assert args[3].shape == (4, case.items)
        return w8a8_qsa.attend_groups_batch_split(*args, **kwargs)

    kernels = {qsa.QsaLayer.CACHE_UPDATE: ops.qsa_cache_update, qsa.QsaLayer.BATCH_SPLIT: attend}
    layer = qsa.QsaLayer(None, lambda phase, name: kernels[name], None, text, native=True,
                         native_attention=True, batch_kernel=True, page_size=PAGE, metadata_fast=fast)
    plan = SimpleNamespace(rows={0: 0, 1: 1}, num_tokens=dict(enumerate(lengths)),
                           positions=dict(enumerate(starts)), phase="decode")
    batch = SimpleNamespace(binding=SimpleNamespace(buffers=lambda: {"req_to_token": case.req_to_token}))
    layer.prepare(batch, plan, None)
    meta = layer.metadata
    assert torch.equal(meta.token_rows, call["token_rows"])
    assert torch.equal(meta.positions, call["positions"])
    if fast:
        assert torch.equal(meta.group_ends, torch.tensor([0, 2]))
    # Same-layout BF16 SDPA must be bitwise identical. The sequential oracle
    # uses a different reduction order, so check a separate absolute bound.
    expected = case.run(dict(call, layout=meta.layout), "kernel", _kernel(_catalog()))
    weights = {"self_attn.indexer.q_layernorm.weight": call["index_q_norm"],
               "self_attn.indexer.k_layernorm.weight": call["index_k_norm"]}
    for _ in range(2):
        pools = [x.clone() for x in case.pools]
        out = layer._decode_batch(meta, call["q"], call["k"], call["v"], call["index_q"],
                                  call["index_k"], pools, {"k": pools[0]}, weights, text, ROPE)
        assert all(torch.equal(x, y) for x, y in zip(pools, reference_pools, strict=True))
        assert torch.equal(out, expected)
        torch.testing.assert_close(out, reference, atol=0.015625, rtol=0)
    assert bool(meta.decode_cache) == fast
    layer.prepare(batch, plan, None)
    assert not layer.metadata.decode_cache


def test_fast_metadata_reselects_sparse_groups_for_each_layer():
    case = dict(q=torch.zeros(1), token_rows=torch.tensor([0]), key_flat=torch.zeros(16),
                layout=[dict(row=0, begin=0, tokens=1, start=15)],
                req_to_token=torch.arange(16).unsqueeze(0), compressed=torch.eye(4))
    cache = {}
    for i in (0, 2):
        case["index_q"] = torch.eye(4)[i].reshape(1, 1, 4)
        meta = decode_batch.build(case, page_size=PAGE, budget=1, step_cache=cache)
        assert torch.equal(meta["groups"], torch.tensor([i]))


def test_qsa_gate_cpu_fallback_and_catalog(monkeypatch):
    gate = torch.randn(3, 12, 512, dtype=torch.bfloat16)[..., 256:].flatten(1)
    x = torch.randn_like(gate)
    assert torch.equal(ops.qsa_gate_fused(x, gate), x * gate.sigmoid())
    monkeypatch.setattr(import_module("kernels.qwen4exp.unit"), "find_spec", lambda name: object())
    for devices, bf16, expected in [([], 1, "reference.qsa_gate"),
                                    (["npu"], 0, "reference.qsa_gate"),
                                    (["npu"], 1, "ascend.qsa_gate_fused")]:
        selected = _catalog(devices).select(qsa.QsaLayer.GATE, {"bf16": bf16})
        assert selected.solution == expected
