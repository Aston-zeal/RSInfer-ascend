"""The planned W8A8 solution must see the same width as MoeLayer.forward."""

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "units"))
LayerBackend = import_module("layers.qwen4exp.unit").LayerBackend


@pytest.mark.parametrize("hidden", [2560, 2048])
def test_w8a8_planned_width(hidden: int) -> None:
    backend = LayerBackend.__new__(LayerBackend)
    backend.moe = SimpleNamespace(text=SimpleNamespace(hidden=hidden, experts=128))
    backend.gdn = backend.qsa = backend.ple = Mock()
    backend.gdn.resolve.return_value = {}
    backend.moe_kernels = Mock()
    backend.moe_kernels.resolve.return_value = {}
    backend.resolve({})
    calls = backend.moe_kernels.resolve.call_args.args[0]
    for phase in ("prefill", "decode"):
        shape = calls[phase]["moe.w8a8_experts@1"]
        assert shape["width"] == shape["hidden"] == hidden
        assert "width" not in calls[phase]["qwen4exp.route@1"]
