"""Tests for static HTTP registry building (GitHub Pages + Releases) and multi-registry fallback."""

from __future__ import annotations

import functools
import http.server
import json
import threading
from pathlib import Path

import pytest

from deploy.pkg.env import TargetProfile
from deploy.pkg.registry import configured_registries, fetch_remote_variants, materialize_package, write_user_config
from deploy.pkg.resolver import resolve_packages
from deploy.pkg.static_registry import build_static_registry
from deploy.pkg.verify import verify_workspace
from deploy.pkg.workspace import assemble_workspace


def _make_static_pkg(root: Path, name: str, version: str, service: str, unit_id: str) -> Path:
    pdir = root / name
    (pdir / "units" / "policies" / unit_id.split(".")[-1]).mkdir(parents=True, exist_ok=True)
    (pdir / "tests").mkdir(parents=True, exist_ok=True)
    mod = unit_id.split(".")[-1]
    (pdir / "package.toml").write_text(
        f'[package]\nname = "{name}"\nversion = "{version}"\ncategory = "policy"\n'
        f'description = "Static registry test package {name}"\ntags = ["policy", "{name}"]\n\n'
        '[compat]\nrsinfer = ">=0.1.0,<1.0.0"\npython = ">=3.12"\ndevices = ["cpu", "cuda"]\n\n'
        f'[provides]\nservices = ["{service}"]\ncapabilities = ["{service}"]\n\n'
        '[entry]\nunits_root = "units"\n\n'
        '[verify]\npytest = ["tests/test_self.py"]\n',
        encoding="utf-8",
    )
    (pdir / "units" / "policies" / mod / "__init__.py").write_text("", encoding="utf-8")
    (pdir / "units" / "policies" / mod / "unit.toml").write_text(
        f'[unit]\nid = "{unit_id}"\nkind = "logic"\n'
        f'process = ["sched"]\nentry = "policies.{mod}.unit:Unit"\n\n'
        f'[provides]\nservices = ["{service}"]\n',
        encoding="utf-8",
    )
    (pdir / "units" / "policies" / mod / "unit.py").write_text(
        "from __future__ import annotations\nfrom typing import Any\n"
        f"VERSION = {version!r}\n"
        "class Unit:\n"
        "    def __init__(self, ctx: Any, config: Any) -> None:\n"
        f"        ctx.provide({service!r}, self)\n",
        encoding="utf-8",
    )
    (pdir / "tests" / "test_self.py").write_text(
        f"def test_installed_version() -> None:\n"
        f"    import policies.{mod}.unit as u\n"
        f"    assert u.VERSION == {version!r}\n",
        encoding="utf-8",
    )
    return pdir


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


def _serve_dir(directory: Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    handler = functools.partial(_QuietHandler, directory=str(directory))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_build_static_registry_serves_and_installs_end_to_end(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    src = tmp_path / "pkgs"
    _make_static_pkg(src, "policy-static-ord", "0.1.0", "policy.order@1", "policies.static_ord")

    site = tmp_path / "site"
    summary = build_static_registry([src], site, public_url="https://example.invalid/rsinfer-packages")
    assert summary.packages_count == 1
    assert summary.releases_count == 1
    assert (site / ".nojekyll").is_file()
    assert (site / "index.html").is_file()
    assert (site / "v1" / "index.json").is_file()
    assert (site / "v1" / "packages" / "policy-static-ord" / "index.json").is_file()
    assert (site / "v1" / "health").is_file()

    srv, base_url = _serve_dir(site)
    try:
        cache = tmp_path / "cache"
        variants = fetch_remote_variants(base_url, cache_dir=cache)
        assert "policy-static-ord" in variants
        res = resolve_packages(["policy-static-ord"], variants, TargetProfile(device="cpu"))
        assert res.ok, res.errors
        mat = [materialize_package(p, cache_dir=cache) for p in res.packages]
        ws = tmp_path / "ws"
        assemble_workspace(ws, repo_root, mat, TargetProfile(device="cpu"), mode="copy", requested=["policy-static-ord"])
        report = verify_workspace(ws, repo_root=repo_root, run_pytest=True)
        assert report.ok, [(g.gate, g.summary, g.details) for g in report.gates]
    finally:
        srv.shutdown()
        srv.server_close()


def test_build_static_with_external_release_url(tmp_path: Path) -> None:
    src = tmp_path / "pkgs"
    _make_static_pkg(src, "policy-rel", "0.2.0", "policy.order@1", "policies.rel_ord")
    site = tmp_path / "site-rel"
    summary = build_static_registry(
        [src],
        site,
        artifact_base_url="https://github.com/open-agent-infra/rsinfer-packages/releases/download/v0.2.0",
    )
    assert len(summary.artifacts) == 1
    assert summary.artifacts[0].parent == site / "release-assets"
    idx = json.loads((site / "v1" / "index.json").read_text(encoding="utf-8"))
    rec = idx["packages"]["policy-rel"][0]
    assert rec["artifact_path"].startswith(
        "https://github.com/open-agent-infra/rsinfer-packages/releases/download/v0.2.0/"
    )


def test_configured_registries_supports_registries_list_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.toml"
    monkeypatch.setenv("RSINFER_CONFIG", str(cfg_path))
    monkeypatch.delenv("RSINFER_REGISTRY", raising=False)
    write_user_config(
        {
            "registries": [
                "http://127.0.0.1:8900",
                "https://open-agent-infra.github.io/rsinfer-packages",
            ]
        }
    )
    assert configured_registries() == [
        "http://127.0.0.1:8900",
        "https://open-agent-infra.github.io/rsinfer-packages",
    ]
    monkeypatch.setenv("RSINFER_REGISTRY", "http://127.0.0.1:9999")
    assert configured_registries() == [
        "http://127.0.0.1:9999",
        "http://127.0.0.1:8900",
        "https://open-agent-infra.github.io/rsinfer-packages",
    ]


def test_pack_package_deterministic_and_merge_index_preserves_immutable_releases(tmp_path: Path) -> None:
    """``pack_package`` sets gzip mtime=0 for bit-exact determinism, and ``--merge-index``
    preserves unchanged releases verbatim while rejecting edits to non-unit files (e.g. tests/)."""
    import time

    from deploy.pkg.registry import pack_package

    src = tmp_path / "pkgs"
    pkg_dir = _make_static_pkg(src, "policy-det", "0.1.0", "policy.order@1", "policies.det_ord")

    b1, s1, _ = pack_package(pkg_dir)
    time.sleep(1.1)
    b2, s2, _ = pack_package(pkg_dir)
    assert b1 == b2 and s1 == s2

    site1 = tmp_path / "site1"
    build_static_registry([src], site1, public_url="https://example.invalid/reg")
    idx1 = json.loads((site1 / "v1" / "index.json").read_text(encoding="utf-8"))
    rec1 = idx1["packages"]["policy-det"][0]

    # Rebuilding with --merge-index when nothing changed preserves existing record verbatim.
    site2 = tmp_path / "site2"
    sum2 = build_static_registry(
        [src],
        site2,
        public_url="https://example.invalid/reg",
        merge_existing_index=site1 / "v1" / "index.json",
    )
    assert sum2.artifacts == ()
    idx2 = json.loads((site2 / "v1" / "index.json").read_text(encoding="utf-8"))
    assert idx2["packages"]["policy-det"][0] == rec1

    # Editing tests/ without bumping version must fail --merge-index immutability check.
    test_file = pkg_dir / "tests" / "test_self.py"
    test_file.write_text(test_file.read_text(encoding="utf-8") + "\n# mutated test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="immutable release conflict"):
        build_static_registry(
            [src],
            tmp_path / "site3",
            public_url="https://example.invalid/reg",
            merge_existing_index=site1 / "v1" / "index.json",
        )

