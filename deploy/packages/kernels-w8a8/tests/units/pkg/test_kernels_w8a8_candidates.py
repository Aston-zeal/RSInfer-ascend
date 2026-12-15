"""Gate-3 shim for ``tests/units/pkg/test_kernels_w8a8_candidates.py``.

See ``test_w8a8_native_baseline.py`` in this directory for why the repository
suite is mirrored through a package-local shim and why its ``unit``/``qsa``
globals are rebound to this installed package.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

_SUITE = Path.cwd() / "tests/units/pkg/test_kernels_w8a8_candidates.py"
if not _SUITE.is_file():
    raise RuntimeError(
        "Gate-3 shim requires the RSInfer repository as cwd; "
        f"expected {_SUITE}"
    )

_PACKAGE_UNITS = Path(__file__).resolve().parents[3] / "units" / "kernels" / "w8a8"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MODULE = _load("gate3_repo_w8a8_candidates", _SUITE)
for _attribute, _filename in (("unit", "unit.py"), ("qsa", "qsa.py")):
    _installed = _PACKAGE_UNITS / _filename
    if _installed.is_file():
        setattr(_MODULE, _attribute, _load(f"gate3_installed_{_attribute}", _installed))
if hasattr(_MODULE, "SOURCES"):
    setattr(_MODULE, "SOURCES", _PACKAGE_UNITS)

for _name in dir(_MODULE):
    if _name.startswith("test_"):
        globals()[_name] = getattr(_MODULE, _name)
