"""End-to-end tests for PEP 440 versioning, HTTP Package Registry, CLI publish/sync/yank, and multi-model installs."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import pytest

from deploy.pkg import cli
from deploy.pkg.env import TargetProfile
from deploy.pkg.registry import (
    RegistryError,
    fetch_remote_variants,
    publish_package,
    yank_package,
)
from deploy.pkg.registry_server import RegistryServer
from deploy.pkg.resolver import resolve_packages
from deploy.pkg.verify import verify_workspace
from deploy.pkg.versioning import is_prerelease, parse_requirement, parse_version, version_matches
from deploy.pkg.workspace import read_lockfile

REPO = Path(__file__).resolve().parents[3]


def _cli_run(argv: list[str], *, repo_root: Path = REPO) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    cli.register_pkg_subparser(sub, repo_root)
    args = parser.parse_args(argv)
    return int(args.func(args))


def _make_bare_repo(tmp_path: Path) -> Path:
    """Create a bare-core repo (only core ``engine/``, zero built-in ``packages/``)."""
    bare = tmp_path / "bare-repo"
    bare.mkdir()
    (bare / "engine").symlink_to((REPO / "engine").resolve())
    return bare


def _make_sample_pkg(
    root: Path,
    *,
    name: str = "policy-demo",
    version: str = "0.1.0",
    archs: tuple[str, ...] = (),
    cuda: str = "",
    marker: str = "v1",
) -> Path:
    pkg_dir = root / f"{name}-{version}"
    unit_dir = pkg_dir / "units" / "policies" / "demo_ord"
    unit_dir.mkdir(parents=True, exist_ok=True)
    archs_toml = ", ".join(f'"{a}"' for a in archs)
    devices = '["cuda"]' if archs else '["cpu", "cuda"]'
    (pkg_dir / "package.toml").write_text(
        f"""[package]
name = "{name}"
version = "{version}"
category = "policy"
description = "Demo order policy {marker}"
tags = ["demo", "order"]

[compat]
devices = {devices}
archs = [{archs_toml}]
cuda = "{cuda}"

[provides]
services = ["policy.order@1"]
capabilities = ["policy.order@1"]

[entry]
units_root = "units"
""",
        encoding="utf-8",
    )
    (unit_dir / "__init__.py").write_text("", encoding="utf-8")
    (unit_dir / "unit.toml").write_text(
        """[unit]
id = "policies.demo_ord"
kind = "logic"
entry = "policies.demo_ord.unit:Unit"
process = ["sched"]

[provides]
services = ["policy.order@1"]
""",
        encoding="utf-8",
    )
    (unit_dir / "unit.py").write_text(
        f'"""Demo order policy ({marker})."""\n\nMARKER = {marker!r}\n\nclass Unit:\n    def __init__(self, ctx, config):\n        ctx.provide("policy.order@1", self)\n',
        encoding="utf-8",
    )
    return pkg_dir


def test_pep440_versioning_and_specifiers() -> None:
    v_dev1 = parse_version("0.2.0.dev1")
    v_dev2 = parse_version("0.2.0.dev2")
    v_rc1 = parse_version("0.2.0rc1")
    v_rel = parse_version("0.2.0")
    v_loc = parse_version("0.2.0+gabc1234")
    v_next = parse_version("0.2.1")
    assert v_dev1 < v_dev2 < v_rc1 < v_rel < v_loc < v_next
    assert is_prerelease("0.2.0.dev1")
    assert is_prerelease("0.2.0rc1")
    assert not is_prerelease("0.2.0")
    assert not is_prerelease("0.2.0+gabc1234")

    assert parse_requirement("qwen38@0.1.0") == ("qwen38", "==0.1.0")
    assert parse_requirement("qwen38>=0.1.0,<0.3.0") == ("qwen38", ">=0.1.0,<0.3.0")
    assert parse_requirement("qwen38==0.2.0.dev1") == ("qwen38", "==0.2.0.dev1")

    assert version_matches("0.2.0", ">=0.1.0,<0.3.0")
    assert not version_matches("0.3.0", ">=0.1.0,<0.3.0")
    assert version_matches("0.2.5", "~=0.2.0")
    assert not version_matches("0.3.0", "~=0.2.0")
    assert version_matches("0.2.0.dev1", "==0.2.0.dev1")


def test_registry_publish_conflict_dev_install_sync_and_yank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RSINFER_PKG_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("RSINFER_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.delenv("RSINFER_REGISTRY", raising=False)

    srv = RegistryServer("127.0.0.1", 0, tmp_path / "reg-data")
    srv.start_background()
    try:
        # Health & Web UI smoke check
        with urllib.request.urlopen(f"{srv.url}/v1/health") as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True and health["releases"] == 0

        with urllib.request.urlopen(f"{srv.url}/") as resp:
            assert resp.status == 200
            assert "RSInfer Package Registry" in resp.read().decode("utf-8")

        # 1. Publish v0.1.0, re-publish idempotently, and reject mutated duplicate
        src_root = tmp_path / "src"
        p1 = _make_sample_pkg(src_root, version="0.1.0", marker="first")
        res1 = publish_package(p1, srv.url, publisher="alice")
        assert res1["ok"] is True and res1["created"] is True
        res1_dup = publish_package(p1, srv.url, publisher="alice")
        assert res1_dup["ok"] is True and res1_dup["created"] is False

        p1_mut = _make_sample_pkg(tmp_path / "src_mut", version="0.1.0", marker="mutated")
        with pytest.raises(RegistryError, match="409"):
            publish_package(p1_mut, srv.url, publisher="alice")

        # 2. Publish dev version via --version override (including non-ASCII publisher name) without editing package.toml
        res_dev = publish_package(p1_mut, srv.url, version_override="0.2.0.dev1", publisher="测试发布者")
        assert res_dev["release"]["version"] == "0.2.0.dev1"
        assert res_dev["release"]["publisher"] == "测试发布者"
        assert 'version = "0.1.0"' in (p1_mut / "package.toml").read_text(encoding="utf-8")

        # 3. Publish stable 0.2.0 and local +gsha build
        p2 = _make_sample_pkg(src_root, version="0.2.0", marker="second")
        publish_package(p2, srv.url, publisher="bob")

        # 4. Resolve against remote registry: unpinned picks 0.2.0 (not 0.2.0.dev1), --pre picks 0.2.0,
        #    and publishing 0.3.0.dev1 is skipped unless --pre or exact pin.
        publish_package(p1_mut, srv.url, version_override="0.3.0.dev1", publisher="alice")
        remote_reg = fetch_remote_variants(srv.url)
        cpu = TargetProfile(device="cpu", python_version="3.12.0")

        r_stable = resolve_packages(["policy-demo"], remote_reg, cpu)
        assert r_stable.ok and r_stable.packages[0].version == "0.2.0"

        r_pre = resolve_packages(["policy-demo"], remote_reg, cpu, allow_prerelease=True)
        assert r_pre.ok and r_pre.packages[0].version == "0.3.0.dev1"

        r_pin = resolve_packages(["policy-demo==0.2.0.dev1"], remote_reg, cpu)
        assert r_pin.ok and r_pin.packages[0].version == "0.2.0.dev1"

        # 5. Bare-core install purely from HTTP registry (--no-builtin)
        bare = _make_bare_repo(tmp_path)
        ws1 = tmp_path / "ws-from-reg"
        rc = _cli_run(
            [
                "pkg", "install", "policy-demo",
                "-w", str(ws1),
                "--registry", srv.url,
                "--no-builtin",
                "--device", "cpu",
                "--no-probe-runtimes",
            ],
            repo_root=bare,
        )
        assert rc == 0
        lock1 = read_lockfile(ws1)
        assert lock1 is not None and len(lock1.packages) == 1
        lp = lock1.packages[0]
        assert lp.version == "0.2.0"
        assert lp.source_type == "registry"
        assert lp.registry_url == srv.url
        assert lp.sha256

        # 6. Yank 0.2.0: new unpinned install falls back to 0.1.0, while pkg sync --lock still reproduces 0.2.0!
        yank_package("policy-demo", "0.2.0", srv.url, reason="regression")
        ws_after_yank = tmp_path / "ws-after-yank"
        rc2 = _cli_run(
            [
                "pkg", "install", "policy-demo",
                "-w", str(ws_after_yank),
                "--registry", srv.url,
                "--no-builtin",
                "--device", "cpu",
                "--no-probe-runtimes",
            ],
            repo_root=bare,
        )
        assert rc2 == 0
        lock_yank = read_lockfile(ws_after_yank)
        assert lock_yank is not None and lock_yank.packages[0].version == "0.1.0"

        ws_synced = tmp_path / "ws-synced"
        rc3 = _cli_run(
            [
                "pkg", "sync",
                "--lock", str(ws1 / "rsinfer.lock.toml"),
                "-w", str(ws_synced),
                "--mode", "copy",
            ],
            repo_root=bare,
        )
        assert rc3 == 0
        lock_synced = read_lockfile(ws_synced)
        assert lock_synced is not None and lock_synced.packages[0].version == "0.2.0"
        assert lock_synced.packages[0].sha256 == lp.sha256
        capsys.readouterr()
    finally:
        srv.close()


def test_registry_adapt_and_republish_new_arch_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RSINFER_PKG_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("RSINFER_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.delenv("RSINFER_REGISTRY", raising=False)

    srv = RegistryServer("127.0.0.1", 0, tmp_path / "reg-data")
    srv.start_background()
    try:
        bare = _make_bare_repo(tmp_path)
        p_sm100 = _make_sample_pkg(tmp_path / "src", name="policy-hw", version="0.1.0", archs=("sm100",), cuda=">=12.8")
        publish_package(p_sm100, srv.url, publisher="alice")

        # Installing on sm103 fails with near-match; adapt pulls from remote registry
        adapt_out = tmp_path / "adapt-hw"
        rc_adapt = _cli_run(
            [
                "pkg", "adapt", "policy-hw==0.1.0",
                "--out", str(adapt_out),
                "--registry", srv.url,
                "--no-builtin",
                "--device", "cuda", "--arch", "sm103", "--cuda", "13.2",
                "--no-probe-runtimes",
            ],
            repo_root=bare,
        )
        assert rc_adapt == 0
        edited_toml = adapt_out / "policy-hw" / "package.toml"
        edited_toml.write_text(
            edited_toml.read_text(encoding="utf-8").replace('archs = ["sm100"]', 'archs = ["sm103"]'),
            encoding="utf-8",
        )
        # Publish the new sm103 variant under the SAME version (distinct variant_key -> allowed!)
        pub = publish_package(adapt_out / "policy-hw", srv.url, publisher="agent")
        assert pub["ok"] is True and pub["created"] is True
        assert "sm103" in pub["release"]["variant_key"]

        # Next user on sm103 installs directly from registry without adapt!
        ws_sm103 = tmp_path / "ws-sm103"
        rc_inst = _cli_run(
            [
                "pkg", "install", "policy-hw",
                "-w", str(ws_sm103),
                "--registry", srv.url,
                "--no-builtin",
                "--device", "cuda", "--arch", "sm103", "--cuda", "13.2",
                "--no-probe-runtimes",
            ],
            repo_root=bare,
        )
        assert rc_inst == 0
        lock = read_lockfile(ws_sm103)
        assert lock is not None and lock.packages[0].name == "policy-hw"
    finally:
        srv.close()


def _make_hermetic_model_registry(base: Path) -> Path:
    reg = base / "hermetic-reg"
    for pname, svc, mod in (
        ("policy-ord-h", "policy.order@1", "ord_h"),
        ("policy-cmp-h", "policy.compose@1", "cmp_h"),
    ):
        pdir = reg / pname
        (pdir / "units" / "policies" / mod).mkdir(parents=True, exist_ok=True)
        (pdir / "package.toml").write_text(
            f'[package]\nname = "{pname}"\nversion = "0.1.0"\ncategory = "policy"\n'
            f'description = "Hermetic {pname}"\n\n'
            '[compat]\nrsinfer = ">=0.1.0,<1.0.0"\npython = ">=3.12"\ndevices = ["cpu", "cuda"]\n\n'
            f'[provides]\nservices = ["{svc}"]\ncapabilities = ["{svc}"]\n\n'
            '[entry]\nunits_root = "units"\n',
            encoding="utf-8",
        )
        (pdir / "units" / "policies" / mod / "__init__.py").write_text("", encoding="utf-8")
        (pdir / "units" / "policies" / mod / "unit.toml").write_text(
            f'[unit]\nid = "policies.{mod}"\nkind = "logic"\nprocess = ["sched"]\n'
            f'entry = "policies.{mod}.unit:Unit"\n\n'
            f'[provides]\nservices = ["{svc}"]\n',
            encoding="utf-8",
        )
        (pdir / "units" / "policies" / mod / "unit.py").write_text(
            "from __future__ import annotations\nfrom typing import Any\n"
            f"class Unit:\n    def __init__(self, ctx: Any, config: Any) -> None:\n        ctx.provide({svc!r}, self)\n",
            encoding="utf-8",
        )

    kdir = reg / "kernels-base-h"
    (kdir / "units" / "kernels" / "base_h").mkdir(parents=True, exist_ok=True)
    (kdir / "package.toml").write_text(
        '[package]\nname = "kernels-base-h"\nversion = "0.1.0"\ncategory = "kernel"\n'
        'description = "Base sampler provider"\n\n'
        '[compat]\nrsinfer = ">=0.1.0,<1.0.0"\npython = ">=3.12"\ndevices = ["cpu", "cuda"]\n\n'
        '[provides]\nservices = ["layers.sampler@1"]\ncapabilities = ["op.pack.base@1"]\n\n'
        '[entry]\nunits_root = "units"\n',
        encoding="utf-8",
    )
    (kdir / "units" / "kernels" / "base_h" / "__init__.py").write_text("", encoding="utf-8")
    (kdir / "units" / "kernels" / "base_h" / "unit.toml").write_text(
        '[unit]\nid = "kernels.base_h"\nkind = "logic"\nprocess = ["worker"]\n'
        'entry = "kernels.base_h.unit:Unit"\n\n'
        '[provides]\nservices = ["layers.sampler@1"]\n',
        encoding="utf-8",
    )
    (kdir / "units" / "kernels" / "base_h" / "unit.py").write_text(
        "from __future__ import annotations\nfrom typing import Any\n"
        "class Unit:\n    def __init__(self, ctx: Any, config: Any) -> None:\n        ctx.provide('layers.sampler@1', self)\n",
        encoding="utf-8",
    )

    fdir = reg / "feat-extra"
    (fdir / "units" / "features" / "extra_h").mkdir(parents=True, exist_ok=True)
    (fdir / "package.toml").write_text(
        '[package]\nname = "feat-extra"\nversion = "0.1.0"\ncategory = "feature"\n'
        'description = "Optional feature package"\n\n'
        '[compat]\nrsinfer = ">=0.1.0,<1.0.0"\npython = ">=3.12"\ndevices = ["cpu", "cuda"]\n\n'
        '[provides]\nservices = ["feature.extra@1"]\ncapabilities = ["feature.extra@1"]\n\n'
        '[entry]\nunits_root = "units"\n',
        encoding="utf-8",
    )
    (fdir / "units" / "features" / "extra_h" / "__init__.py").write_text("", encoding="utf-8")
    (fdir / "units" / "features" / "extra_h" / "unit.toml").write_text(
        '[unit]\nid = "features.extra_h"\nkind = "logic"\nprocess = ["worker"]\n'
        'entry = "features.extra_h.unit:Unit"\n\n'
        '[provides]\nservices = ["feature.extra@1"]\n',
        encoding="utf-8",
    )
    (fdir / "units" / "features" / "extra_h" / "unit.py").write_text(
        "from __future__ import annotations\nfrom typing import Any\n"
        "class Unit:\n    def __init__(self, ctx: Any, config: Any) -> None:\n        ctx.provide('feature.extra@1', self)\n",
        encoding="utf-8",
    )

    for mname in ("model_a", "model_b", "model_c"):
        mdir = reg / mname
        (mdir / "units" / "models" / mname).mkdir(parents=True, exist_ok=True)
        (mdir / "package.toml").write_text(
            f'[package]\nname = "{mname}"\nversion = "0.1.0"\ncategory = "model"\n'
            f'description = "Hermetic test model {mname}"\n\n'
            '[compat]\nrsinfer = ">=0.1.0,<1.0.0"\npython = ">=3.12"\ndevices = ["cpu", "cuda"]\n\n'
            f'[provides]\nservices = ["model@1"]\ncapabilities = ["model@1", "model.{mname}@1"]\n\n'
            '[requires]\ncapabilities = ["policy.order@1", "policy.compose@1", "op.pack.base@1"]\n\n'
            '[entry]\nunits_root = "units"\nrecipe = "recipe.py"\n',
            encoding="utf-8",
        )
        (mdir / "recipe.py").write_text(
            f'NAME = "{mname}"\n'
            f'WORKER_ONLY = frozenset({{"models.{mname}"}})\n'
            "def matches(cfg):\n    return False\n"
            "def add_arguments(group):\n    return None\n",
            encoding="utf-8",
        )
        (mdir / "units" / "models" / mname / "__init__.py").write_text("", encoding="utf-8")
        (mdir / "units" / "models" / mname / "unit.toml").write_text(
            f'[unit]\nid = "models.{mname}"\nkind = "logic"\nprocess = ["worker"]\n'
            f'entry = "models.{mname}.unit:Unit"\n\n'
            '[provides]\nservices = ["model@1"]\n',
            encoding="utf-8",
        )
        (mdir / "units" / "models" / mname / "unit.py").write_text(
            "from __future__ import annotations\nfrom typing import Any\n"
            "class Unit:\n    def __init__(self, ctx: Any, config: Any) -> None:\n        ctx.provide('model@1', self)\n",
            encoding="utf-8",
        )
    return reg


@pytest.mark.parametrize(
    "order",
    [
        ("model_b", "model_c"),
        ("model_a", "model_b", "model_c"),
        ("model_c", "model_a", "model_b"),
    ],
)
def test_multi_model_incremental_install_orders_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, ...]
) -> None:
    monkeypatch.setenv("RSINFER_CONFIG", str(tmp_path / "empty-config.toml"))
    monkeypatch.setenv("RSINFER_PKG_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("RSINFER_REGISTRY", raising=False)
    reg_dir = _make_hermetic_model_registry(tmp_path)

    ws = tmp_path / ("ws-" + "-".join(order))
    for idx, model in enumerate(order):
        argv = [
            "pkg", "install", model,
            "-w", str(ws),
            "--registry", str(reg_dir),
            "--mode", "copy",
            "--device", "cpu",
            "--no-probe-runtimes",
        ]
        if idx == 1:
            argv.append("--allow-multiple-models")
        rc = _cli_run(argv)
        assert rc == 0, f"failed installing {model} in order {order}"

    # Incremental feature install + standalone `pkg verify` must inherit allow_multiple_models!
    assert _cli_run(["pkg", "install", "feat-extra", "-w", str(ws), "--registry", str(reg_dir)]) == 0
    rep = verify_workspace(ws, repo_root=REPO)
    assert rep.ok, f"verify failed for {order}: {rep.gates}"
    lock = read_lockfile(ws)
    assert lock is not None and lock.allow_multiple_models is True
    installed_names = {p.name for p in lock.packages}
    for model in order:
        assert model in installed_names
    assert "feat-extra" in installed_names

    # Even from a bare-core repo (no packages/ dir), worker_units(ws, recipe) must exclude other model families!
    from deploy import rsinfer as rsinfer_cli

    bare_repo = tmp_path / "bare-repo-empty"
    bare_repo.mkdir()
    monkeypatch.setattr(rsinfer_cli, "REPO", bare_repo)
    recipes = {r.module.NAME: r.module for r in rsinfer_cli._installed_recipes(workspace=ws)}
    assert set(order).issubset(recipes.keys())
    for model in order:
        w_units = {str(u) for u in rsinfer_cli.worker_units(ws, recipes[model])}
        assert f"models.{model}" in w_units
        for other in order:
            if other != model:
                assert f"models.{other}" not in w_units
        for other in order:
            if other != model:
                assert f"models.{other}" not in w_units
