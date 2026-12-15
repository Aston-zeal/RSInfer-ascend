"""Gate-3 shim for ``tests/units/pkg/test_w8a8_native_baseline.py``.

``deploy/pkg/verify.py`` resolves every ``[verify].pytest`` entry relative to
the installed package root (``<workspace>/.rsinfer/packages/kernels-w8a8``),
and Gate 3 runs pytest with the repository root as its working directory.
The real suite stays in the repository; this shim mirrors the repository path
inside the package, loads the repository test module from cwd, and points its
``unit``/``qsa`` globals at **this installed package** so the assertions run
against the workspace candidate rather than the repository copy.

The suite still imports ``core.*`` from the candidate workspace engine through
Gate 3's ``PYTHONPATH``. This is a contract test, not an NPU test.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

_SUITE = Path.cwd() / "tests/units/pkg/test_w8a8_native_baseline.py"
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


_MODULE = _load("gate3_repo_w8a8_native_baseline", _SUITE)
for _attribute, _filename in (("unit", "unit.py"), ("qsa", "qsa.py")):
    _installed = _PACKAGE_UNITS / _filename
    if _installed.is_file():
        setattr(_MODULE, _attribute, _load(f"gate3_installed_{_attribute}", _installed))
if hasattr(_MODULE, "SOURCES"):
    setattr(_MODULE, "SOURCES", _PACKAGE_UNITS)

for _name in dir(_MODULE):
    if _name.startswith("test_"):
        globals()[_name] = getattr(_MODULE, _name)
