"""Unit-runtime interface of the package's units, which ``pkg verify`` does not execute.

Two runtime contracts this package must satisfy and static Gates cannot see:

* the runtime builds every unit as ``Unit(ctx, config)`` (``unit.runtime`` loads
  ``cls(ctx, view)``), so a unit that declares only ``ctx`` fails at worker start;
* ``ctx.effect(setup)`` calls ``setup()`` immediately and keeps what it returns as the unload
  hook, so a teardown bound method passed directly frees the store at load and returns ``None``
  (``RevocationError``).

The tests below drive the kernel and PLE-slot units through a small recording context and check
the other units' constructors statically.
"""

from __future__ import annotations

import ast
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch

UNITS = Path(__file__).resolve().parents[1] / "units"
sys.path.insert(0, str(UNITS))

KernelsUnit = import_module("kernels.qwen4exp.unit").Unit
SlotStateUnit = import_module("state.qwen4exp_slots.unit").Unit


class Context:
    """The parts of ``UnitContext`` these units touch, with the runtime's undo rules."""

    def __init__(self, *, platform=None, holder=None) -> None:
        self.registered: list[tuple[str, object]] = []
        self.provided: dict[str, object] = {}
        self.effects: list[str] = []
        self.undos: list[Any] = []
        self.platform = platform
        self._holder = holder

    def use(self, name: str):
        if name == "state.holder@1":
            return self._holder
        raise KeyError(name)

    def provide(self, name: str, obj: object) -> None:
        self.provided[name] = obj

    def register(self, registry: str, item: object, label: str | None = None):
        self.registered.append((registry, item))

        def undo() -> None:
            self.registered.remove((registry, item))

        return undo

    def effect(self, setup, label: str = "effect"):
        self.effects.append(label)
        undo = setup()
        if not callable(undo):
            raise TypeError(f"{label} did not return an undo function")
        self.undos.append(undo)
        return undo


class Platform:
    def __init__(self) -> None:
        self.buffers: list[torch.Tensor] = []

    def alloc(self, nbytes: int, device: int, *, shape: tuple[int, ...] | None = None,
              dtype: str = "u8") -> torch.Tensor:
        torch_dtype = {'bf16': torch.bfloat16, 'f32': torch.float32, 'i64': torch.int64}.get(dtype, torch.uint8)
        tensor = torch.zeros((nbytes,) if shape is None else shape, dtype=torch_dtype)
        self.buffers.append(tensor)
        return tensor

    def tensor(self, buf: torch.Tensor) -> torch.Tensor:
        return buf

    def free(self, buf: torch.Tensor) -> None:
        self.buffers.remove(buf)


class Holder:
    def __init__(self, items: int = 2) -> None:
        self.items_ = items

    def items(self, kind: str) -> int:
        return self.items_


def test_kernel_unit_takes_the_config_argument_and_registers_through_the_catalog():
    ctx = Context()
    # The runtime instantiates every unit as cls(ctx, view); a non-dict view must work too.
    KernelsUnit(ctx, SimpleNamespace())
    assert ctx.registered, "the kernel unit registered nothing"
    registries = {registry for registry, _ in ctx.registered}
    assert registries == {"kernels.catalog@1"}
    names = [getattr(item, "name", getattr(item, "definition", None)) for _, item in ctx.registered]
    assert "qwen4exp.qsa_attention_batched@1" in names
    for _, item in list(ctx.registered):
        undo = ctx.register("kernels.catalog@1", item)
        assert callable(undo)


def test_slot_store_unit_hands_its_teardown_to_the_runtime():
    platform = Platform()
    ctx = Context(platform=platform, holder=Holder())
    SlotStateUnit(ctx, SimpleNamespace())
    assert ctx.effects == ["Qwen4Exp PLE slots"]
    assert "state.qwen4exp.ple@1" in ctx.provided
    store = cast(Any, ctx.provided["state.qwen4exp.ple@1"])
    declaration = SimpleNamespace(kind="qwen4exp.ple", layer=1, tensors={
        "conv": ((4, 3), "bf16"), "context": ((2,), "i64")})
    store.declare([declaration])
    assert len(platform.buffers) == 2
    # The undo the runtime keeps frees the pools; nothing was freed before it ran.
    assert store.capacity() == 2
    ctx.undos[0]()
    assert platform.buffers == [] and store.capacity() == 0


def test_every_unit_constructor_matches_the_runtime_call():
    """The runtime builds units as ``cls(ctx, view)`` (positional); ``kernels-w8a8`` names it
    ``(self, ctx, config)`` and this package follows it."""
    for path in sorted(UNITS.rglob("unit.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        unit = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Unit"), None)
        assert unit is not None, f"{path}: no Unit class"
        init = next((node for node in unit.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"), None)
        assert init is not None, f"{path}: no __init__"
        params = [argument.arg for argument in init.args.args]
        assert params == ["self", "ctx", "config"], f"{path}: Unit.__init__{tuple(params)}"


def test_no_unit_passes_a_bound_teardown_to_effect():
    """``ctx.effect(store.free)`` would free at load and return None; the setup must be deferred."""
    for path in sorted(UNITS.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and ast.unparse(node.func).endswith(".effect")):
                continue
            setup = node.args[0] if node.args else None
            assert isinstance(setup, ast.Lambda), f"{path}: ctx.effect(...) is not deferred"
