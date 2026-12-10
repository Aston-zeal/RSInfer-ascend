"""Compare the P71 tile contract with two independent W8A8 integer projections."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from core.kernels.unit import KernelCatalog

ROOT = Path(__file__).resolve().parents[3]
src = ROOT / "deploy/packages/kernels-w8a8/units/kernels/w8a8/unit.py"
spec = importlib.util.spec_from_file_location("p71_package", src)
assert spec and spec.loader
unit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unit)


@pytest.mark.parametrize("rows", [1, 14, 16, 17])
def test_p71_pair_contract(rows):
    g = torch.Generator().manual_seed(71)
    data = [torch.randint(-128, 128, (n, 2560), dtype=torch.int8, generator=g) for n in (rows, 640, 640)]
    a, gate, up = data
    calls = []

    def launch(tile, left, right):
        calls.append(tuple(tile.shape))
        # Two simulated AIVs write disjoint column stripes of the same output.
        stripes = torch.empty((16, 1280), dtype=torch.int32)
        for lane, weight in enumerate((left, right)):
            stripes[:, lane * 640:(lane + 1) * 640] = tile.int() @ weight.int().T
        return stripes

    actual = unit.paired_tiles(a, gate, up, launch)
    assert calls == [(16, 2560)] * ((rows + 15) // 16)
    for observed, weight in zip(actual, (gate, up), strict=True):
        assert torch.equal(observed, a.int() @ weight.int().T)


def test_native_catalog_requires_real_dispatch(tmp_path):
    catalog = KernelCatalog(["npu"])
    ctx = SimpleNamespace(platform=SimpleNamespace(devices=lambda: [SimpleNamespace(capabilities=["npu"])]),
                          register=lambda name, item: catalog.register(item))
    library = tmp_path / "candidate.so"
    library.touch()
    config = {"w8a8.p71_mode": "auto", "w8a8.cpu_p71_replay": False, "w8a8.p71_library": str(library), "w8a8.offload_gemm": False}
    with patch.object(torch.ops, "load_library") as load, patch.object(
        torch._C, "_dispatch_has_kernel_for_dispatch_key", return_value=True
    ) as dispatch:
        unit.Unit(ctx, config)
        load.assert_called_once_with(str(library))
        dispatch.assert_called_once_with("rsinfer_ascend::p71_gate_up", "PrivateUse1")
    assert catalog.select("moe.w8a8_experts@1", {}).solution == "ascend.p71_gate_up"
    with patch.object(torch.ops, "load_library"), patch.object(torch._C, "_dispatch_has_kernel_for_dispatch_key",
                                                              return_value=False):
        ctx.register = lambda *_: None
        with pytest.raises(RuntimeError, match="PrivateUse1"):
            unit.Unit(ctx, config)


def test_preloaded_library_can_switch_without_loading_again(tmp_path):
    library = str(tmp_path / "candidate.so")
    Path(library).touch()
    catalog = KernelCatalog(["npu"])
    undos = []
    ctx = SimpleNamespace(platform=SimpleNamespace(devices=lambda: [SimpleNamespace(capabilities=["npu"])]),
                          register=lambda _, item: undos.append(catalog.register(item)))
    config = {"w8a8.cpu_p71_replay": False, "w8a8.p71_library": library, "w8a8.offload_gemm": False}
    with patch.object(torch.ops, "loaded_libraries", {library}), patch.object(torch.ops, "load_library") as load, \
            patch.object(torch._C, "_dispatch_has_kernel_for_dispatch_key", return_value=True):
        for mode, expected in (("baseline", "native_experts"), ("p71", "p71_gate_up"), ("baseline", "native_experts")):
            unit.Unit(ctx, {**config, "w8a8.p71_mode": mode})
            assert catalog.select("moe.w8a8_experts@1", {}).solution == "ascend." + expected
            while undos:
                undos.pop()()
        load.assert_not_called()
    with pytest.raises(ValueError, match="requires a P71 library"):
        unit.Unit(ctx, {**config, "w8a8.p71_mode": "p71", "w8a8.p71_library": ""})


@pytest.mark.parametrize("enabled", [[True, True, False], [False, False, False]])
def test_grouped_routes_preserve_slots_and_padding(enabled: list[bool]):
    ids = torch.tensor([[2, 2, -1], [0, -1, 2], [7, -2, 99]])
    active = torch.tensor(enabled)
    def records(fn):
        return [(expert, rows.tolist(), slots.tolist())
                for expert, rows, slots in fn(ids, active, 4) if rows.numel()]
    assert records(unit.grouped_routes) == records(unit.per_expert_routes)
    with pytest.raises(ValueError, match="unknown expert"):
        list(unit.grouped_routes(ids, torch.ones_like(active), 4))


@pytest.mark.parametrize("host_plan", [False, True])
def test_grouped_matmul_handles_padding_and_duplicate_routes(monkeypatch: pytest.MonkeyPatch, host_plan: bool):
    def grouped_mm(xs, ws, *, group_list, **kwargs):
        offset = 0
        result = []
        for weight, end in zip(ws[0], group_list.tolist(), strict=True):
            result.append(xs[0][offset:end].int() @ weight.int())
            offset = end
        return [torch.cat(result)]
    monkeypatch.setattr(unit, "import_module", lambda _: SimpleNamespace(npu_grouped_matmul=grouped_mm))
    rng = torch.Generator().manual_seed(71)
    packed = torch.randint(-10, 10, (3, 8, 8), generator=rng, dtype=torch.int8)
    gate, up = packed.chunk(2, dim=1)
    weights = dict(gate_up=packed, gate=gate, up=up, down=gate.transpose(1, 2))
    for name in ("gate", "up", "down"):
        weights[name + "_scales"] = torch.ones(weights[name].shape[:2])
    x = torch.randint(-10, 10, (3, 8), generator=rng, dtype=torch.int8)
    ids = torch.tensor([[2, -1, 0], [2, 2, 0], [99, -2, 1]])
    prob = torch.full_like(ids, .25, dtype=torch.float32)
    for mask in ([True, True, False], [False, False, False]):
        args = (x, torch.ones(3), ids, prob, torch.tensor(mask), weights)
        actual, counts = unit.gmm_experts(*args, host_plan=host_plan)
        expected, ref_counts = unit.routed_experts(*args)
        assert actual.dtype == expected.dtype and torch.equal(actual, expected)
        assert counts == ref_counts


def test_aligned_gdn_keeps_rows_and_state_slots_independent():
    rng = torch.Generator().manual_seed(71)
    nk, nv, dim = 2, 6, 16
    mixed = torch.randn(3, (2 * nk + nv) * dim, generator=rng).bfloat16()
    a, b = torch.randn(2, 3, nv, generator=rng).bfloat16()
    log_decay, bias = torch.randn(2, nv, generator=rng)
    slots = torch.tensor([4, 0, 2])
    batched = torch.randn(5, nv, dim, dim, generator=rng)
    individual = batched.clone()
    original = batched.clone()

    def run(m, x, y, state, idx):
        return unit.aligned_gdn_decode(m, x, y, log_decay, bias, dim ** -0.5, state, idx, nk, nv, dim)

    for _ in range(3):
        output = run(mixed, a, b, batched, slots)
        pieces = [run(m, x, y, individual, idx) for m, x, y, idx in
                  zip(mixed.split(1), a.split(1), b.split(1), slots.split(1), strict=True)]
        assert torch.equal(output, torch.cat(pieces, dim=1))
        torch.testing.assert_close(batched, individual, atol=5e-7, rtol=1e-6)
        assert torch.equal(batched[1::2], original[1::2])


def test_batched_attention_uses_only_the_live_slots_of_each_row():
    rng = torch.Generator().manual_seed(83)
    q = torch.randn(2, 6, 256, generator=rng).bfloat16()
    k, v = torch.randn(2, 12, 1, 256, generator=rng).bfloat16()
    k[0].fill_(float("nan"))
    v[0].fill_(float("nan"))
    table = torch.tensor([[2, 5, 9, 8], [3, 1, 99, -75]])
    rows = torch.tensor([1, 0])
    lengths = torch.tensor([2, 4])
    output = torch.empty_like(q)
    result = unit.batched_attention_decode(q, output, k, v, table, rows, lengths,
                                           enable_gqa=True, catalog=None)
    assert result is output
    for i, length in enumerate(lengths.tolist()):
        slots = table[rows[i], :length]
        expected = torch.nn.functional.scaled_dot_product_attention(
            q[i, :, None], k[slots].transpose(0, 1), v[slots].transpose(0, 1), enable_gqa=True)
        assert torch.allclose(output[i], expected.squeeze(1), atol=.016, rtol=.01)


@pytest.mark.parametrize("use_residual", [False, True])
def test_gemma_rms_native_contract(use_residual):
    x = torch.linspace(-3, 3, 64).bfloat16()
    weight = torch.linspace(-.25, .25, 64).bfloat16()
    residual = x.flip([0]) * .3 if use_residual else None
    summed = x + residual if residual is not None else x
    eps = 1e-6

    def native(value, gamma, *, epsilon):
        assert value.dtype == gamma.dtype == torch.float32
        assert torch.equal(value, summed.float()) and torch.equal(gamma, 1 + weight.float())
        return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon) * gamma, None

    result = unit.ascend_gemma_rms_norm(x, weight, eps, residual, op=native, catalog=None)
    if use_residual:
        result, returned_residual = result
        assert torch.equal(returned_residual, summed)
    expected, _ = native(summed.float(), 1 + weight.float(), epsilon=eps)
    assert torch.equal(result, expected.bfloat16())
