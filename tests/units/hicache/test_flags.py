"""``deploy/rsinfer.py serve``'s ``--hicache-*`` flags: the shared store sits under host memory, so asking
for it without host memory, or without its master, is an error at once rather than a cache silently off."""

from __future__ import annotations

import argparse
from typing import Any

import pytest


def flags(**given: Any) -> argparse.Namespace:
    return argparse.Namespace(**{"hicache_size": 0.0, "hicache_storage_backend": None, "hicache_mooncake_master": "",
                                 **given})


def test_the_flags_become_the_host_cache_s_config_or_a_clear_error() -> None:
    from deploy.rsinfer import hicache_config

    assert hicache_config(flags()) == {"hicache.capacity_bytes": 0, "hicache.storage": "", "hicache.mooncake_master": ""}
    both = hicache_config(flags(hicache_size=2.0, hicache_storage_backend="mooncake", hicache_mooncake_master="m:5"))
    assert both == {"hicache.capacity_bytes": 2 << 30, "hicache.storage": "mooncake", "hicache.mooncake_master": "m:5"}
    with pytest.raises(SystemExit, match="needs --hicache-size"):
        hicache_config(flags(hicache_storage_backend="mooncake", hicache_mooncake_master="m:5"))
    with pytest.raises(SystemExit, match="--hicache-mooncake-master"):
        hicache_config(flags(hicache_size=1.0, hicache_storage_backend="mooncake"))
    with pytest.raises(SystemExit, match="--hicache-size -1"):
        hicache_config(flags(hicache_size=-1.0))
