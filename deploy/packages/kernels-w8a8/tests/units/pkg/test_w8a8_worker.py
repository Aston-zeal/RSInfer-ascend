"""Gate-3 shim for ``tests/units/pkg/test_w8a8_worker.py``.

See ``test_w8a8_native_baseline.py`` in this directory for why the repository
suite is mirrored through a package-local shim instead of copying its tests.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SUITE = Path.cwd() / "tests/units/pkg/test_w8a8_worker.py"
if not _SUITE.is_file():
    raise RuntimeError(
        "Gate-3 shim requires the RSInfer repository as cwd; "
        f"expected {_SUITE}"
    )

_SPEC = importlib.util.spec_from_file_location("gate3_repo_w8a8_worker", _SUITE)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"cannot load repository suite {_SUITE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

for _name in dir(_MODULE):
    if _name.startswith("test_"):
        globals()[_name] = getattr(_MODULE, _name)
