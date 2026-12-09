"""Shared process-cached assembled engine/ tree for unit tests that load packages."""

from __future__ import annotations

import atexit
import functools
import os
import shutil
import tempfile
from pathlib import Path

from deploy.pkg.workspace import assemble_all_engine

REPO = Path(__file__).resolve().parents[3]


@functools.lru_cache(maxsize=1)
def assembled_engine() -> Path:
    """Return ``RSINFER_VERIFY_ENGINE`` during Gate 3 verification, else assemble all packages once."""
    override = os.environ.get("RSINFER_VERIFY_ENGINE", "").strip()
    if override:
        return Path(override).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="rsinfer-test-engine-"))
    atexit.register(shutil.rmtree, tmp, True)
    return assemble_all_engine(tmp, REPO, mode="symlink")
