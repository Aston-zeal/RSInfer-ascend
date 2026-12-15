"""Unit-runtime interface of kernels-w8a8 that ``pkg verify`` static Gates cannot see.

Mirrors the qwen4exp regression: the runtime constructs ``Unit(ctx, config)`` and
``ctx.effect(setup)`` requires setup to return the unload hook. This package currently
registers only catalog entries (no effect), so the recording context proves the
constructor signature and that every registration hands back a working undo.
"""

from __future__ import annotations

import ast
import sys
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, cast

UNITS = Path(__file__).resolve().parents[1] / "units"
sys.path.insert(0, str(UNITS))

KernelsUnit = import_module("kernels.w8a8.unit").Unit


class Context:
    """The UnitContext subset with the runtime's registration/effect undo rules."""

    def __init__(self) -> None:
        self.registered: list[tuple[str, object]] = []
        self.effects: list[str] = []
        self.undos: list[Callable[[], None]] = []
        self.registration_undos: list[Callable[[], None]] = []
        self.platform = Platform()

    def use(self, name: str) -> object:
        raise KeyError(name)

    def provide(self, name: str, obj: object) -> None:
        del name, obj

    def register(self, registry: str, item: object, label: str | None = None) -> Callable[[], None]:
        del label
        self.registered.append((registry, item))

        def undo() -> None:
            self.registered.remove((registry, item))

        self.registration_undos.append(undo)
        return undo

    def effect(self, setup: Callable[[], Any], label: str = "effect") -> Callable[[], None]:
        self.effects.append(label)
        undo = setup()
        if not callable(undo):
            raise TypeError(f"{label} did not return an undo function")
        hook = cast(Callable[[], None], undo)
        self.undos.append(hook)
        return hook


class Platform:
    def devices(self) -> list[Any]:
        return []


CONFIG = {
    "w8a8.p71_mode": "auto",
    "w8a8.cpu_p71_replay": False,
    "w8a8.p71_library": "",
    "w8a8.offload_gemm": False,
}


def test_unit_takes_config_and_registers_undoable_catalog_entries() -> None:
    ctx = Context()
    KernelsUnit(ctx, CONFIG)
    assert ctx.registered, "the kernel unit registered nothing"
    assert {registry for registry, _ in ctx.registered} == {"kernels.catalog@1"}
    names = [getattr(item, "name", getattr(item, "definition", None)) for _, item in ctx.registered]
    assert "moe.w8a8_experts@1" in names
    assert "moe.w8a8_shared@1" in names
    assert "qsa.group_attention_batch_split@1" in names
    solutions = [getattr(getattr(item, "solution", None), "id", None) for _, item in ctx.registered]
    assert "reference.qsa_group_batch_split" in solutions
    assert "ascend.qsa_group_gather_batch_split" in solutions
    assert "ascend.gdn_norm" not in solutions
    undos = list(ctx.registration_undos)
    assert all(callable(undo) for undo in undos)
    for undo in undos:
        undo()
    assert ctx.registered == []
    # This unit has no effect; if a future one adds it, the recording context enforces
    # the runtime's "setup must return a callable undo" contract.
    assert ctx.effects == [] and ctx.undos == []


def test_gdn_norm_registration_and_sigmoid_gate() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    import torch

    kernel = import_module("kernels.w8a8.unit")
    ctx = Context()
    catalog = Mock()
    rms = Mock(return_value=(torch.full((192, 128), 2.5), None))
    with (patch.object(ctx.platform, "devices", return_value=[SimpleNamespace(capabilities=["npu"])]),
          patch.object(ctx, "use", return_value=catalog),
          patch.object(kernel, "import_module", return_value=SimpleNamespace(npu_rms_norm=rms))):
        KernelsUnit(ctx, {**CONFIG, "gdn.ascend_norm": True})
    entry = next(item for _, item in ctx.registered
                 if getattr(getattr(item, "solution", None), "id", "") == "ascend.gdn_norm")
    fn = getattr(entry, "fn")
    x = torch.ones(192, 128, dtype=torch.bfloat16)
    z = torch.randn(4, 16384, dtype=x.dtype)[:, 10240:].view(4, 48, 128)
    weight = torch.full((128,), 2.5, dtype=x.dtype)
    result = fn(x, weight, z, 1e-6)
    assert torch.equal(result, (2.5 * z.float().sigmoid()).reshape_as(x).to(x.dtype))
    assert rms.call_args.kwargs == {"epsilon": 1e-6}
    assert all(value.dtype == torch.float32 for value in rms.call_args.args)
    assert torch.equal(rms.call_args.args[1], weight.float())
    assert fn(x, weight, z, 1e-6, "silu") is catalog.resolve.return_value.return_value
    catalog.resolve.assert_called_once_with("reference.gdn_norm")
    rms.assert_called_once()


def test_every_unit_constructor_matches_the_runtime_call() -> None:
    for path in sorted(UNITS.rglob("unit.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        unit = next((node for node in tree.body
                     if isinstance(node, ast.ClassDef) and node.name == "Unit"), None)
        assert unit is not None, f"{path}: no Unit class"
        init = next((node for node in unit.body
                     if isinstance(node, ast.FunctionDef) and node.name == "__init__"), None)
        assert init is not None, f"{path}: no __init__"
        params = [argument.arg for argument in init.args.args]
        assert params == ["self", "ctx", "config"], f"{path}: Unit.__init__{tuple(params)}"


def test_no_unit_passes_a_bound_teardown_to_effect() -> None:
    for path in sorted(UNITS.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and ast.unparse(node.func).endswith(".effect")):
                continue
            setup = node.args[0] if node.args else None
            assert isinstance(setup, ast.Lambda), f"{path}: ctx.effect(...) is not deferred"
