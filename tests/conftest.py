from __future__ import annotations

import sys
from collections.abc import Generator
from types import ModuleType

import pytest

from tests.framework.support import events


@pytest.fixture(autouse=True)
def _isolate_imports() -> Generator[None]:
    """Each test gets back the sys.path, sys.modules (the same module objects) and package search
    paths it started with: units are imported into the test process, and a control plane run in it
    points packages at its snapshots and loads unit code from them only."""
    path = list(sys.path)
    modules = dict(sys.modules)
    # Inspect existing paths without triggering lazy imports through module __getattr__.
    package_paths = {name: list(p) for name, m in modules.items()
                     if isinstance(p := vars(m).get("__path__"), list)}
    events.clear()
    yield
    sys.path[:] = path
    for name in set(sys.modules) - set(modules):
        del sys.modules[name]
    for name, mod in modules.items():  # dropped or replaced by a reload: the test's own copies again
        if sys.modules.get(name) is not mod:
            sys.modules[name] = mod
            parent, _, child = name.rpartition(".")
            if parent in sys.modules:
                setattr(sys.modules[parent], child, mod)
    for name, p in package_paths.items():
        m = sys.modules.get(name)
        if isinstance(m, ModuleType) and isinstance(current := vars(m).get("__path__"), list):
            current[:] = p
