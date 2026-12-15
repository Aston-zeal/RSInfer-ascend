"""Contract tests for the t22 opt-in kernel arms.

The tests exercise catalog selection, explicit fallback and element-wise equivalence on CPU
with a fake ``torch_npu``. They prove the kernel contract and the selection logic only: no NPU
execution, no real checkpoint, and no performance result is claimed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from core.kernels.unit import KernelCatalog

ROOT = Path(__file__).resolve().parents[3]
SOURCES = ROOT / "deploy/packages/kernels-w8a8/units/kernels/w8a8"


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


unit = load_module("w8a8_candidates_unit", SOURCES / "unit.py")
qsa = load_module("w8a8_candidates_qsa", SOURCES / "qsa.py")


def fake_npu_ops() -> SimpleNamespace:
    """Model the three torch_npu calls with CPU integer arithmetic."""

    def dynamic_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values = x.float()
        steps = values.abs().amax(dim=1, keepdim=True) / 127
        steps = torch.where(steps == 0, 1.0, steps)
        quantized = (values / steps).round().clamp(-127, 127).to(torch.int8)
        return quantized, steps

    def quant_matmul(activations: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, *,
                     pertoken_scale: torch.Tensor | None = None,
                     output_dtype: torch.dtype) -> torch.Tensor:
        assert activations.dtype == weight.dtype == torch.int8
        assert scale.dtype == torch.float32
        accum = activations.int() @ weight.int()
        if output_dtype == torch.int32:
            assert pertoken_scale is None
            return accum
        assert pertoken_scale is not None and pertoken_scale.dtype == torch.float32
        return (accum.float() * pertoken_scale * scale).to(output_dtype)

    def grouped_matmul(xs: list[torch.Tensor], ws: list[torch.Tensor], *,
                       group_list: torch.Tensor, split_item: int, group_type: int,
                       output_dtype: torch.dtype) -> list[torch.Tensor]:
        assert split_item == 3 and group_type == 0 and output_dtype == torch.int32
        assert len(xs) == len(ws) == 1
        rows, weight = xs[0], ws[0]
        assert rows.dtype == weight.dtype == torch.int8
        ends = [int(value) for value in group_list.tolist()]
        assert ends and ends[-1] == len(rows)
        output = torch.zeros((len(rows), weight.shape[2]), dtype=torch.int32)
        start = 0
        for expert, end in enumerate(ends):
            if end > start:
                output[start:end] = rows[start:end].int() @ weight[expert].int()
            start = end
        return [output]

    return SimpleNamespace(npu_dynamic_quant=dynamic_quant, npu_quant_matmul=quant_matmul,
                           npu_grouped_matmul=grouped_matmul)


def config(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "w8a8.p71_mode": "baseline",
        "w8a8.cpu_p71_replay": False,
        "w8a8.p71_library": "",
        "w8a8.offload_gemm": False,
        "w8a8.grouped_experts": False,
        "qsa.w8a8_projections": False,
        "qsa.packed_projections": False,
    }
    values.update(overrides)
    return values


def make_catalog(module: ModuleType, values: dict[str, object],
                 capabilities: list[str] | None = None) -> KernelCatalog:
    catalog = KernelCatalog(capabilities or ["npu"])
    ctx = SimpleNamespace(
        platform=SimpleNamespace(
            devices=lambda: [SimpleNamespace(capabilities=capabilities or ["npu"])]
        ),
        register=lambda _name, item: catalog.register(item),
        use=lambda _name: None,
    )
    module.Unit(ctx, values)
    return catalog


def moe_weights(seed: int, *, experts: int = 4, inner: int = 8, width: int = 2560,
                packed_views: bool = True) -> dict[str, torch.Tensor]:
    rng = torch.Generator().manual_seed(seed)
    bank = torch.randint(-9, 9, (experts, 2 * inner, width), generator=rng, dtype=torch.int8)
    if packed_views:
        gate, up = bank[:, :inner], bank[:, inner:]
    else:
        gate, up = bank[:, :inner].clone(), bank[:, inner:].clone()
    weights: dict[str, torch.Tensor] = {
        "gate": gate,
        "up": up,
        "down": torch.randint(-9, 9, (experts, width, inner), generator=rng, dtype=torch.int8),
    }
    for name, channels in (("gate", inner), ("up", inner), ("down", width)):
        weights[name + "_scales"] = (
            0.01 + torch.rand(experts, channels, generator=rng)
        ).float()
    return weights


def test_default_selection_matches_t4_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = make_catalog(unit, config())
    name = "moe.w8a8_experts@1"
    assert catalog.select(name, {"tokens": 4, "width": 2560}).solution == "ascend.native_experts"
    assert catalog.select(name, {"tokens": 4, "width": 1024}).solution == "ascend.native_experts"
    assert catalog.solutions(name) == ["ascend.native_experts", "reference.w8a8_experts"]
    assert (catalog.select("moe.w8a8_shared@1", {"tokens": 1, "width": 2560}).solution
            == "ascend.native_shared")

    monkeypatch.setattr(qsa, "import_module", lambda _name: fake_npu_ops())
    qsa_catalog = KernelCatalog(["npu"])
    qsa.register_qsa(qsa_catalog.register, packed=False)
    qsa_name = "qsa.w8a8_projections@1"
    assert (qsa_catalog.select(qsa_name, {"hidden": 2560, "bf16": 1}).solution
            == "ascend.qsa_w8a8_split")
    assert qsa_catalog.solutions(qsa_name) == ["ascend.qsa_w8a8_split",
                                               "reference.qsa_w8a8_split"]


def test_grouped_opt_in_is_selected_only_when_enabled() -> None:
    catalog = make_catalog(unit, config(**{"w8a8.grouped_experts": True}))
    name = "moe.w8a8_experts@1"
    selected = catalog.select(name, {"tokens": 4, "width": 2560})
    assert selected.solution == "ascend.grouped_experts"
    assert not selected.fallback
    solutions = catalog.solutions(name)
    assert "ascend.grouped_experts" in solutions
    assert "ascend.grouped_host_plan" not in solutions
    assert "ascend.native_experts" in solutions
    assert catalog.select(name, {"tokens": 4, "width": 1024}).solution == "ascend.native_experts"


def test_grouped_host_plan_requires_grouped_and_preserves_width_gate() -> None:
    with pytest.raises(ValueError, match="requires w8a8.grouped_experts=true"):
        make_catalog(unit, config(**{"w8a8.grouped_host_plan": True}))
    catalog = make_catalog(unit, config(**{"w8a8.grouped_experts": True, "w8a8.grouped_host_plan": True}))
    name = "moe.w8a8_experts@1"
    assert "ascend.grouped_experts" not in catalog.solutions(name)
    assert catalog.select(name, {"width": 2560}).solution == "ascend.grouped_host_plan"
    assert catalog.select(name, {"width": 1024}).solution == "ascend.native_experts"
    assert catalog.select(name, {}).solution == "ascend.native_experts"


@pytest.mark.parametrize("mode", ["gmm", "p71"])
def test_grouped_opt_in_rejects_a_legacy_mode(mode: str) -> None:
    with pytest.raises(ValueError, match="auto or baseline"):
        make_catalog(unit, config(**{"w8a8.p71_mode": mode, "w8a8.grouped_experts": True}))


def test_grouped_opt_in_requires_an_npu() -> None:
    with pytest.raises(ValueError, match="requires an NPU worker"):
        make_catalog(unit, config(**{"w8a8.grouped_experts": True}), capabilities=["cpu"])


def test_packed_qsa_flag_requires_the_native_baseline() -> None:
    with pytest.raises(ValueError, match="qsa.w8a8_projections"):
        make_catalog(unit, config(**{"qsa.packed_projections": True}))


@pytest.mark.parametrize("packed_views", [True, False])
def test_grouped_gmm_matches_native_and_reference_exactly(
    monkeypatch: pytest.MonkeyPatch, packed_views: bool
) -> None:
    monkeypatch.setattr(unit, "import_module", lambda _name: fake_npu_ops())
    rng = torch.Generator().manual_seed(2201)
    width, top_k = 2560, 3
    weights = moe_weights(2201, width=width, packed_views=packed_views)
    tokens = torch.randint(-127, 128, (5, width), generator=rng, dtype=torch.int8)
    scales = (0.1 + torch.rand(5, generator=rng)).float()
    ids = torch.tensor([[0, 1, 2], [3, 2, 3], [-1, 0, 1], [2, 2, 0], [1, -1, 3]])
    probabilities = torch.full((5, top_k), 0.2, dtype=torch.float32)
    active = torch.tensor([True, True, False, True, True])
    args = (tokens, scales, ids, probabilities, active, weights)

    grouped, grouped_counts = unit.grouped_gmm_experts(*args)
    planned, planned_counts = unit.grouped_host_plan_experts(*args)
    native, native_counts = unit.native_experts(*args)
    reference, reference_counts = unit.routed_experts(*args)

    assert grouped_counts == planned_counts == native_counts == reference_counts
    assert torch.equal(planned, reference)
    assert "gate_up" not in weights
    torch.testing.assert_close(grouped, reference, rtol=0, atol=0)
    torch.testing.assert_close(grouped, native, rtol=0, atol=0)


def test_grouped_opt_in_catalog_call_is_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(unit, "import_module", lambda _name: fake_npu_ops())
    catalog = make_catalog(unit, config(**{"w8a8.grouped_experts": True}))
    rng = torch.Generator().manual_seed(2206)
    width, top_k = 2560, 3
    weights = moe_weights(2206, width=width)
    tokens = torch.randint(-127, 128, (4, width), generator=rng, dtype=torch.int8)
    scales = (0.1 + torch.rand(4, generator=rng)).float()
    ids = torch.tensor([[0, 1, 2], [3, 2, 3], [1, 1, 0], [2, 0, 3]])
    probabilities = torch.full((4, top_k), 0.25, dtype=torch.float32)
    active = torch.ones(4, dtype=torch.bool)
    args = (tokens, scales, ids, probabilities, active, weights)
    name = "moe.w8a8_experts@1"
    selected = catalog.select(name, {"tokens": 4, "width": width})
    assert selected.solution == "ascend.grouped_experts"
    actual, counts = catalog.call(name, {"tokens": 4, "width": width}, *args)
    expected, expected_counts = unit.routed_experts(*args)
    assert counts == expected_counts
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("empty", [False, True])
def test_grouped_host_plan_routes(monkeypatch: pytest.MonkeyPatch, empty: bool) -> None:
    monkeypatch.setattr(unit, "import_module", lambda _name: fake_npu_ops())
    catalog = make_catalog(unit, config(**{"w8a8.grouped_experts": True, "w8a8.grouped_host_plan": True}))
    ids = torch.tensor([[2, 1, 2], [3, 3, 0]])
    active = torch.tensor([not empty, False])
    args = (torch.ones((2, 2560), dtype=torch.int8), torch.ones(2), ids,
            torch.tensor([[0.1, 0.3, 0.6], [0.4, 0.2, 0.4]]), active, moe_weights(2207))
    actual, counts = catalog.call("moe.w8a8_experts@1", {"tokens": 2, "width": 2560}, *args)
    expected, expected_counts = unit.routed_experts(*args)
    assert counts == expected_counts == ([0] * 4 if empty else [0, 1, 2, 0])
    assert torch.equal(actual, expected)
    assert not actual[~active].count_nonzero()


@pytest.mark.parametrize("key", ["w8a8.grouped_experts", "w8a8.grouped_host_plan"])
def test_grouped_opt_in_is_declared_as_a_default_off_config_key(key: str) -> None:
    import tomllib

    data = tomllib.loads((SOURCES / "unit.toml").read_text(encoding="utf-8"))
    declared = data["config"][key]
    assert declared["default"] is False
    assert declared["type"] == "bool"
    assert declared["binding"] == "startup"



def test_grouped_gmm_packs_adjacent_views_without_copying() -> None:
    weights = moe_weights(2202)
    bank = unit.packed_gate_up(weights)
    original = torch.cat((weights["gate"], weights["up"]), dim=1)
    assert bank.data_ptr() == weights["gate"].data_ptr()
    assert torch.equal(bank, original)

    copied = unit.packed_gate_up(moe_weights(2202, packed_views=False))
    assert copied.data_ptr() != weights["gate"].data_ptr()
    assert torch.equal(copied, original)


def test_grouped_gmm_rejects_unsupported_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(unit, "import_module", lambda _name: fake_npu_ops())
    width, top_k = 2560, 2
    rng = torch.Generator().manual_seed(2203)
    weights = moe_weights(2203, width=width)
    tokens = torch.randint(-127, 128, (2, width), generator=rng, dtype=torch.int8)
    scales = torch.ones(2)
    ids = torch.tensor([[0, 1], [1, 0]])
    probabilities = torch.full((2, top_k), 0.5)
    active = torch.ones(2, dtype=torch.bool)
    args = (tokens, scales, ids, probabilities, active, weights)

    with pytest.raises(ValueError, match="hidden width 2560"):
        unit.grouped_gmm_experts(tokens[:, :128], scales, ids, probabilities, active,
                                 moe_weights(2203, width=128))
    with pytest.raises(ValueError, match="INT8 tokens"):
        unit.grouped_gmm_experts(tokens.bfloat16(), scales, ids, probabilities, active, weights)
    float_weights = dict(weights)
    float_weights["gate"] = weights["gate"].float()
    with pytest.raises(ValueError, match="INT8 gate weights"):
        unit.grouped_gmm_experts(*args[:5], float_weights)
    missing = {name: value for name, value in weights.items() if name != "down"}
    with pytest.raises(ValueError, match="weight banks: down"):
        unit.grouped_gmm_experts(*args[:5], missing)


def test_packed_qsa_matches_split_and_reference_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qsa, "import_module", lambda _name: fake_npu_ops())
    catalog = KernelCatalog(["npu"])
    qsa.register_qsa(catalog.register, packed=True)
    name = "qsa.w8a8_projections@1"
    rng = torch.Generator().manual_seed(2204)
    x = torch.randn(3, 2560, generator=rng).bfloat16()
    x[1].zero_()
    widths = [12288, 512, 512, 640]
    separate: list[tuple[torch.Tensor, torch.Tensor]] = []
    for outputs in widths:
        base = torch.randint(-3, 4, (2560, 1), generator=rng, dtype=torch.int8)
        scale = (0.01 + torch.rand(outputs, generator=rng)).float()
        separate.append((base.expand(2560, outputs), scale))
    packed = (
        torch.cat([weight for weight, _ in separate], dim=1),
        torch.cat([scale for _, scale in separate]),
    )
    shape = {"hidden": 2560, "bf16": 1}
    assert catalog.select(name, shape).solution == "ascend.qsa_w8a8_packed"
    combined = catalog.call(name, shape, x, separate, packed, widths)
    split = catalog.resolve("ascend.qsa_w8a8_split")(x, separate, packed, widths)
    reference = catalog.resolve("reference.qsa_w8a8_split")(x, separate, packed, widths)
    quantized, steps = fake_npu_ops().npu_dynamic_quant(x)
    for candidate, baseline, oracle, (weight, scale) in zip(
            combined, split, reference, separate, strict=True):
        assert torch.equal(candidate, oracle)
        torch.testing.assert_close(candidate, baseline, rtol=0, atol=0)
        expected = ((quantized.int() @ weight.int()).float() * steps * scale).bfloat16()
        assert torch.equal(candidate, expected)


def test_packed_qsa_falls_back_for_the_6144_output_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qsa, "import_module", lambda _name: fake_npu_ops())
    catalog = KernelCatalog(["npu"])
    qsa.register_qsa(catalog.register, packed=True)
    name = "qsa.w8a8_projections@1"
    rng = torch.Generator().manual_seed(2205)
    x = torch.randn(2, 6144, generator=rng).bfloat16()
    weight = torch.randint(-3, 4, (6144, 2560), generator=rng, dtype=torch.int8)
    scale = (0.01 + torch.rand(2560, generator=rng)).float()
    shape = {"hidden": 6144, "bf16": 1}
    selected = catalog.select(name, shape)
    assert selected.solution == "ascend.qsa_w8a8_split" and not selected.fallback
    combined, = catalog.call(name, shape, x, [(weight, scale)], (weight, scale), [2560])
    split, = catalog.resolve("ascend.qsa_w8a8_split")(x, [(weight, scale)], (weight, scale), [2560])
    assert torch.equal(combined, split)


def test_qsa_rejects_non_bf16_and_non_w8a8_inputs() -> None:
    ops = fake_npu_ops()
    weight = torch.zeros((4, 8), dtype=torch.int8)
    scale = torch.ones(8)
    with pytest.raises(ValueError, match="BF16"):
        qsa.project(torch.zeros(1, 4), [(weight, scale)], None, (8,), fused=False, ops=ops)
    with pytest.raises(ValueError, match="INT8 weights"):
        qsa.project(torch.zeros(1, 4).bfloat16(), [(weight.float(), scale)], None, (8,),
                    fused=False, ops=ops)
    with pytest.raises(ValueError, match="FP32 scales"):
        qsa.project(torch.zeros(1, 4).bfloat16(), [(weight, scale.double())], None, (8,),
                    fused=False, ops=ops)
    with pytest.raises(ValueError, match="packed INT8 bank"):
        qsa.project(torch.zeros(1, 4).bfloat16(), [(weight, scale)], None, (8,),
                    fused=True, ops=ops)
