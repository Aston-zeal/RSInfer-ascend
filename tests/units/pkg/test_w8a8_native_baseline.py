"""Contract tests for the native Ascend W8A8 baseline and target shapes.

The target dimensions come from preflight model-config.json (SHA256
889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b).
Expanded synthetic banks avoid allocating a full 512-expert checkpoint. A fake
torch_npu accumulator makes these CPU tests; neither real weight values nor NPU
execution are claimed.
"""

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


unit = load_module("w8a8_native_baseline", SOURCES / "unit.py")
qsa = load_module("w8a8_native_qsa", SOURCES / "qsa.py")


def fake_npu_ops() -> SimpleNamespace:
    """Model the two torch_npu calls with integer CPU accumulation."""

    def dynamic_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values = x.float()
        steps = values.abs().amax(dim=1, keepdim=True) / 127
        steps = torch.where(steps == 0, 1.0, steps)
        quantized = (values / steps).round().clamp(-127, 127).to(torch.int8)
        return quantized, steps

    def quant_matmul(
        activations: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        *,
        pertoken_scale: torch.Tensor | None = None,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        assert activations.dtype == weight.dtype == torch.int8
        assert scale.dtype == torch.float32
        accum = activations.int() @ weight.int()
        if output_dtype == torch.int32:
            assert pertoken_scale is None
            return accum
        assert pertoken_scale is not None and pertoken_scale.dtype == torch.float32
        return (accum.float() * pertoken_scale * scale).to(output_dtype)

    return SimpleNamespace(
        npu_dynamic_quant=dynamic_quant, npu_quant_matmul=quant_matmul
    )


def test_native_moe_baseline_catalog_selection() -> None:
    catalog = KernelCatalog(["npu"])
    ctx = SimpleNamespace(
        platform=SimpleNamespace(
            devices=lambda: [SimpleNamespace(capabilities=["npu"])]
        ),
        register=lambda _, item: catalog.register(item),
    )
    unit.Unit(
        ctx,
        {
            "w8a8.p71_mode": "baseline",
            "w8a8.cpu_p71_replay": False,
            "w8a8.p71_library": "",
            "w8a8.offload_gemm": False,
        },
    )
    shape = {"tokens": 4, "width": 2560}
    assert (
        catalog.select("moe.w8a8_experts@1", shape).solution
        == "ascend.native_experts"
    )
    assert (
        catalog.select("moe.w8a8_shared@1", shape).solution
        == "ascend.native_shared"
    )


def test_native_experts_match_reference_with_padding_and_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = torch.Generator().manual_seed(830)
    experts, hidden, inner = 3, 5, 4
    weights = {
        "gate": torch.randint(
            -8, 9, (experts, inner, hidden), generator=rng, dtype=torch.int8
        ),
        "up": torch.randint(
            -8, 9, (experts, inner, hidden), generator=rng, dtype=torch.int8
        ),
        "down": torch.randint(
            -8, 9, (experts, hidden, inner), generator=rng, dtype=torch.int8
        ),
    }
    for name in ("gate", "up", "down"):
        weights[name + "_scales"] = (
            0.01 + torch.rand(weights[name].shape[:2], generator=rng)
        ).float()
    tokens = torch.randint(-127, 128, (4, hidden), generator=rng, dtype=torch.int8)
    token_scales = torch.rand(4, generator=rng).float() + 0.01
    expert_ids = torch.tensor([[0, 1], [2, 2], [-1, 0], [1, -1]])
    probabilities = torch.tensor(
        [[0.25, 0.75], [0.4, 0.6], [1.0, 1.0], [1.0, 0.0]], dtype=torch.float32
    )
    active = torch.tensor([True, True, False, True])
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    ops = fake_npu_ops()
    original_matmul = ops.npu_quant_matmul

    def checked_matmul(
        activations: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        calls.append((tuple(activations.shape), tuple(weight.shape)))
        assert torch.equal(scale, torch.ones_like(scale))
        return original_matmul(activations, weight, scale, **kwargs)

    monkeypatch.setattr(
        unit,
        "import_module",
        lambda name: SimpleNamespace(npu_quant_matmul=checked_matmul),
    )
    args = (tokens, token_scales, expert_ids, probabilities, active, weights)
    actual, counts = unit.native_experts(*args)
    expected, expected_counts = unit.routed_experts(*args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert counts == expected_counts == [1, 2, 2]
    assert len(calls) == 9
    assert all(len(left) == len(right) == 2 for left, right in calls)


@pytest.mark.parametrize("rows", [1, 4])
def test_target_moe_shape_and_topk_contract(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    """Exercise 512x2560/640, top-k 10 and decode/verify-like row counts."""
    rng = torch.Generator().manual_seed(832)
    experts, hidden, inner, top_k = 512, 2560, 640, 10
    weights: dict[str, torch.Tensor] = {}
    for name, shape in (
        ("gate", (experts, inner, hidden)),
        ("up", (experts, inner, hidden)),
        ("down", (experts, hidden, inner)),
    ):
        base = torch.randint(-3, 4, shape[1:], generator=rng, dtype=torch.int8)
        weights[name] = base.unsqueeze(0).expand(shape)
        scale = (0.01 + torch.rand(shape[1], generator=rng)).float()
        weights[name + "_scales"] = scale.unsqueeze(0).expand(experts, shape[1])
    tokens = torch.randint(-127, 128, (rows, hidden), generator=rng, dtype=torch.int8)
    token_scales = torch.full((rows,), 0.015, dtype=torch.float32)
    expert_ids = torch.arange(top_k, dtype=torch.long).repeat(rows, 1)
    probabilities = torch.full((rows, top_k), 1 / top_k, dtype=torch.float32)
    active = torch.ones(rows, dtype=torch.bool)
    monkeypatch.setattr(unit, "import_module", lambda name: fake_npu_ops())

    args = (tokens, token_scales, expert_ids, probabilities, active, weights)
    actual, counts = unit.native_experts(*args)
    expected, expected_counts = unit.routed_experts(*args)
    assert actual.shape == (rows, hidden) and actual.dtype == torch.float32
    assert counts == expected_counts
    assert counts[:top_k] == [rows] * top_k
    assert sum(counts) == rows * top_k and not any(counts[top_k:])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_target_fp32_shared_expert_cannot_use_w8a8_shared() -> None:
    """The confirmed FP32 shared expert must stay on the model's floating path."""
    weights = {
        "gate": torch.empty((1, 640, 2560), dtype=torch.float32, device="meta"),
        "up": torch.empty((1, 640, 2560), dtype=torch.int8, device="meta"),
        "down": torch.empty((1, 2560, 640), dtype=torch.int8, device="meta"),
        "gate_scales": torch.empty((1, 640), dtype=torch.float32, device="meta"),
        "up_scales": torch.empty((1, 640), dtype=torch.float32, device="meta"),
        "down_scales": torch.empty((1, 2560), dtype=torch.float32, device="meta"),
    }
    args = (
        torch.empty((1, 2560), dtype=torch.int8, device="meta"),
        torch.empty(1, dtype=torch.float32, device="meta"),
        torch.zeros((1, 1), dtype=torch.long, device="meta"),
        torch.ones((1, 1), dtype=torch.float32, device="meta"),
        torch.ones(1, dtype=torch.bool, device="meta"),
        weights,
    )
    with pytest.raises(ValueError, match="gate must be int8"):
        unit.validate_experts(*args)


def register_qsa_catalog(
    monkeypatch: pytest.MonkeyPatch, *, packed: bool
) -> KernelCatalog:
    catalog = KernelCatalog(["npu"])
    monkeypatch.setattr(qsa, "import_module", lambda name: fake_npu_ops())
    qsa.register_qsa(catalog.register, packed=packed)
    return catalog


def test_native_qsa_baseline_has_an_explicit_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = register_qsa_catalog(monkeypatch, packed=False)
    name = "qsa.w8a8_projections@1"
    shape = {"hidden": 4, "bf16": 1}
    selected = catalog.select(name, shape)
    assert selected.solution == "ascend.qsa_w8a8_split"
    assert not selected.fallback
    assert catalog.solutions(name) == [
        "ascend.qsa_w8a8_split",
        "reference.qsa_w8a8_split",
    ]

    rng = torch.Generator().manual_seed(831)
    x = torch.randn(3, 4, generator=rng).bfloat16()
    x[1].zero_()
    separate = []
    for outputs in (3, 2):
        weight = torch.randint(
            -8, 9, (4, outputs), generator=rng, dtype=torch.int8
        )
        scale = (0.01 + torch.rand(outputs, generator=rng)).float()
        separate.append((weight, scale))
    packed = (
        torch.cat([weight for weight, _ in separate], dim=1),
        torch.cat([scale for _, scale in separate]),
    )
    actual = catalog.call(name, shape, x, separate, packed, [3, 2])
    assert len(actual) == 2
    for observed, (weight, scale) in zip(actual, separate, strict=True):
        quantized, steps = fake_npu_ops().npu_dynamic_quant(x)
        expected = (
            (quantized.int() @ weight.int()).float() * steps * scale
        ).bfloat16()
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def test_packed_qsa_is_optional_and_falls_back_to_native_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = register_qsa_catalog(monkeypatch, packed=True)
    name = "qsa.w8a8_projections@1"
    assert (
        catalog.select(name, {"hidden": 4, "bf16": 1}).solution
        == "ascend.qsa_w8a8_split"
    )
    # The confirmed q/k/v/index projections have input width 2560; o_proj is
    # deliberately different and is covered by the target-shape fallback test.
    assert (
        catalog.select(name, {"hidden": 2560, "bf16": 1}).solution
        == "ascend.qsa_w8a8_packed"
    )
    fallback = catalog.select(name, {"hidden": 4, "bf16": 0})
    assert fallback.solution == "reference.qsa_w8a8_split"
    assert fallback.fallback


def test_target_qsa_widths_and_output_projection_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover q/k/v/index 2560 inputs and the distinct 6144-wide o_proj."""
    catalog = register_qsa_catalog(monkeypatch, packed=True)
    name = "qsa.w8a8_projections@1"
    rng = torch.Generator().manual_seed(833)
    x = torch.randn(2, 2560, generator=rng).bfloat16()
    widths = [12288, 512, 512, 640]
    separate = []
    for outputs in widths:
        base = torch.randint(-4, 5, (2560, 1), generator=rng, dtype=torch.int8)
        weight = base.expand(2560, outputs)
        scale = (0.01 + torch.rand(outputs, generator=rng)).float()
        separate.append((weight, scale))
    packed = (
        torch.cat([weight for weight, _ in separate], dim=1),
        torch.cat([scale for _, scale in separate]),
    )
    shape = {"hidden": 2560, "bf16": 1}
    selected = catalog.select(name, shape)
    assert selected.solution == "ascend.qsa_w8a8_packed" and not selected.fallback
    combined = catalog.call(name, shape, x, separate, packed, widths)
    split = catalog.resolve("ascend.qsa_w8a8_split")(
        x, separate, packed, widths
    )
    assert [tuple(value.shape) for value in combined] == [
        (2, width) for width in widths
    ]
    for packed_value, split_value in zip(combined, split, strict=True):
        assert packed_value.dtype == split_value.dtype == torch.bfloat16
        torch.testing.assert_close(packed_value, split_value, rtol=0, atol=0)

    # o_proj is [2560, 6144] in checkpoint orientation, hence its transposed
    # native weight is [6144, 2560]. It must not enter the 2560-only packed path.
    o_x = torch.randn(2, 6144, generator=rng).bfloat16()
    o_base = torch.randint(-4, 5, (6144, 1), generator=rng, dtype=torch.int8)
    o_weight = o_base.expand(6144, 2560)
    o_scale = (0.01 + torch.rand(2560, generator=rng)).float()
    o_shape = {"hidden": 6144, "bf16": 1}
    o_selected = catalog.select(name, o_shape)
    assert o_selected.solution == "ascend.qsa_w8a8_split" and not o_selected.fallback
    o_actual, = catalog.call(
        name, o_shape, o_x, [(o_weight, o_scale)], (o_weight, o_scale), [2560]
    )
    quantized, steps = fake_npu_ops().npu_dynamic_quant(o_x)
    o_expected = (
        (quantized.int() @ o_base.int()).float() * steps * o_scale
    ).bfloat16()
    assert o_actual.shape == (2, 2560)
    torch.testing.assert_close(o_actual, o_expected, rtol=0, atol=0)


def test_qsa_rejects_non_bf16_before_dispatch() -> None:
    with pytest.raises(ValueError, match="require BF16"):
        qsa.project(
            torch.zeros(1, 4),
            separate=(),
            packed=None,
            widths=(),
            fused=False,
            ops=None,
        )


def test_packed_qsa_requires_the_native_baseline() -> None:
    catalog = KernelCatalog([])
    ctx = SimpleNamespace(
        platform=SimpleNamespace(devices=lambda: []),
        register=lambda _, item: catalog.register(item),
    )
    config = {
        "w8a8.p71_mode": "baseline",
        "w8a8.cpu_p71_replay": False,
        "w8a8.p71_library": "",
        "w8a8.offload_gemm": False,
        "qsa.w8a8_projections": False,
        "qsa.packed_projections": True,
    }
    with pytest.raises(ValueError, match="require qsa.w8a8_projections"):
        unit.Unit(ctx, config)
