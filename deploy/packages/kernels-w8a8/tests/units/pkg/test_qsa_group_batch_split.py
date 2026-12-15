"""Gate-3 shim for ``tests/units/pkg/test_qsa_group_batch_split.py``.

The repository suite stays in ``tests/``; this package-local shim mirrors its
path so ``deploy/pkg/verify.py`` (which resolves ``[verify].pytest`` against the
installed package root) can execute it. The shim loads the real repository test
module from Gate 3's cwd and rebinds its ``qsa`` module to this installed
package's ``qsa.py`` so the split-pool assertions run against the workspace
candidate.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

_SUITE = Path.cwd() / "tests/units/pkg/test_qsa_group_batch_split.py"
if not _SUITE.is_file():
    raise RuntimeError(
        "Gate-3 shim requires the RSInfer repository as cwd; "
        f"expected {_SUITE}"
    )

_INSTALLED_QSA = Path(__file__).resolve().parents[3] / "units" / "kernels" / "w8a8" / "qsa.py"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MODULE = _load("gate3_repo_qsa_group_batch_split", _SUITE)
setattr(_MODULE, "qsa", _load("gate3_installed_qsa_group_batch_split", _INSTALLED_QSA))

for _name in dir(_MODULE):
    if _name.startswith("test_"):
        globals()[_name] = getattr(_MODULE, _name)
