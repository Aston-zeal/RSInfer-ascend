"""Regression tests for package manager security, lifecycle, RSI export/publish, and CLI hardening."""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from deploy.pkg import cli
from deploy.pkg.adapt import create_adapt_scaffold
from deploy.pkg.env import TargetProfile
from deploy.pkg.manifest import discover_variants, load_package
from deploy.pkg.registry import (
    fetch_remote_variants,
    materialize_package,
    publish_package,
    read_user_config,
    yank_package,
)
from deploy.pkg.registry_server import RegistryServer
from deploy.pkg.resolver import resolve_packages
from deploy.pkg.static_registry import build_static_registry
from deploy.pkg.versioning import parse_requirement
from deploy.pkg.workspace import (
    WorkspaceError,
    assemble_workspace,
    export_package_from_workspace,
    read_lockfile,
    workspace_status,
)
from tests.units.pkg.test_pkg_manager import _build_toy_registry, _write_pkg
from tests.units.pkg.test_pkg_registry import _make_bare_repo, _make_sample_pkg
from tests.units.pkg.test_pkg_static_registry import _make_static_pkg, _serve_dir

REPO = Path(__file__).resolve().parents[3]


def _cli_run(argv: list[str], *, repo_root: Path = REPO) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    cli.register_pkg_subparser(sub, repo_root)
    args = parser.parse_args(argv)
    return int(args.func(args))


def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RSINFER_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("RSINFER_PKG_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("RSINFER_REGISTRY", raising=False)


def test_manifest_rejects_path_traversal_and_invalid_version(tmp_path: Path) -> None:
    for field_block in (
        '[entry]\nunits_root = "../outside"\n',
        '[entry]\nunits_root = "units"\nrecipe = "../escape.py"\n',
        '[entry]\nunits_root = "units"\n\n[verify]\npytest = ["../escape_test.py"]\n',
        '[entry]\nunits_root = "units"\n\n[adapt]\ndesign = "/etc/passwd"\n',
    ):
        pdir = tmp_path / f"bad-{abs(hash(field_block))}"
        (pdir / "units").mkdir(parents=True)
        (pdir / "package.toml").write_text(
            '[package]\nname = "bad-pkg"\nversion = "0.1.0"\ncategory = "policy"\n'
            'description = "bad"\n\n[compat]\ndevices = ["cpu"]\n\n'
            + field_block,
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="must stay inside|relative path"):
            load_package(pdir)

    with pytest.raises(ValueError, match="invalid version"):
        parse_requirement("qwen38>=not_a_version")

    # Corrupt sibling package.toml must not crash discovery of healthy siblings.
    reg = tmp_path / "mixed-reg"
    _write_pkg(reg, name="healthy-pkg", category="policy")
    corrupt = reg / "corrupt-pkg"
    corrupt.mkdir()
    (corrupt / "package.toml").write_text("not = [valid toml", encoding="utf-8")
    variants = discover_variants([reg])
    assert "healthy-pkg" in variants
    assert "corrupt-pkg" not in variants


def test_workspace_blocks_reserved_core_paths(tmp_path: Path) -> None:
    for rel_target in ("core/evil/unit.py", "unit/evil/unit.py", "framework.toml"):
        pkg_root = tmp_path / f"evil-{rel_target.replace('/', '_')}"
        pdir = _write_pkg(pkg_root, name="evil-core-pkg", category="policy")
        bad_file = pdir / "units" / rel_target
        bad_file.parent.mkdir(parents=True, exist_ok=True)
        bad_file.write_text("# forbidden\n", encoding="utf-8")
        pkg = load_package(pdir)
        ws = tmp_path / f"ws-{rel_target.replace('/', '_')}"
        with pytest.raises(WorkspaceError, match="reserved core path"):
            assemble_workspace(ws, REPO, [pkg], TargetProfile(device="cpu"), mode="copy", requested=["evil-core-pkg"])


def test_pkg_remove_errors_pruning_and_multi_model_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _isolate_env(tmp_path, monkeypatch)
    reg_dir = _build_toy_registry(tmp_path)
    ws = tmp_path / "ws-multi"

    # Install two models with explicit opt-in.
    assert _cli_run(
        [
            "pkg", "install", "toy-model", "toy-model-b",
            "-w", str(ws),
            "--registry", str(reg_dir),
            "--allow-multiple-models",
            "--device", "cpu",
            "--no-probe-runtimes",
        ]
    ) == 0
    capsys.readouterr()

    # Empty remove fails cleanly via argparse (missing required packages) and whitespace-only fails cleanly via CLI.
    with pytest.raises(SystemExit) as exc_info:
        _cli_run(["pkg", "remove", "-w", str(ws)])
    assert exc_info.value.code == 2
    capsys.readouterr()
    assert _cli_run(["pkg", "remove", "   ", "-w", str(ws)]) == 1
    assert "empty package name" in capsys.readouterr().err

    # Removing non-installed package fails cleanly.
    assert _cli_run(["pkg", "remove", "does-not-exist", "-w", str(ws)]) == 1
    assert "not installed" in capsys.readouterr().err

    # Removing still-required dependency fails and names dependents.
    assert _cli_run(["pkg", "remove", "kernels-base", "-w", str(ws)]) == 1
    err = capsys.readouterr().err
    assert "required by" in err and "toy-model" in err

    # Removing toy-model-b leaves 1 model and resets sticky allow_multiple_models.
    assert _cli_run(["pkg", "remove", "toy-model-b", "-w", str(ws), "--registry", str(reg_dir)]) == 0
    out = capsys.readouterr().out
    assert "- toy-model-b@0.1.0" in out
    lock = read_lockfile(ws)
    assert lock is not None and lock.allow_multiple_models is False

    # Re-installing toy-model-b WITHOUT --allow-multiple-models must now be rejected again!
    assert _cli_run(
        [
            "pkg", "install", "toy-model-b",
            "-w", str(ws),
            "--registry", str(reg_dir),
            "--device", "cpu",
            "--no-probe-runtimes",
        ]
    ) == 1
    assert "model@1" in capsys.readouterr().err

    # Removing the last model prunes unused transitive deps cleanly.
    assert _cli_run(["pkg", "remove", "toy-model", "-w", str(ws), "--registry", str(reg_dir)]) == 0
    out2 = capsys.readouterr().out
    assert "- toy-model@0.1.0" in out2
    assert "- kernels-base@0.1.0" in out2
    lock2 = read_lockfile(ws)
    assert lock2 is not None and lock2.packages == ()


def test_failed_first_install_cleanup_and_corrupt_lockfile_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _isolate_env(tmp_path, monkeypatch)
    reg_dir = _build_toy_registry(tmp_path)

    # Failed first install cleans up newly created workspace directory.
    ws_fail = tmp_path / "ws-does-not-stay"
    assert _cli_run(
        [
            "pkg", "install", "toy-modle",  # intentional typo
            "-w", str(ws_fail),
            "--registry", str(reg_dir),
            "--device", "cpu",
            "--no-probe-runtimes",
        ]
    ) == 1
    err = capsys.readouterr().err
    assert "did you mean: toy-model" in err.lower()
    assert not ws_fail.exists()

    # Nonexistent local --registry and --base-workspace fail cleanly.
    ws_bad_reg = tmp_path / "ws-bad-reg"
    assert _cli_run(["pkg", "install", "toy-model", "-w", str(ws_bad_reg), "--registry", str(tmp_path / "missing-reg")]) == 1
    assert "does not exist" in capsys.readouterr().err
    assert not ws_bad_reg.exists()

    ws_bad_base = tmp_path / "ws-bad-base"
    assert _cli_run(
        ["pkg", "install", "toy-model", "-w", str(ws_bad_base), "--base-workspace", str(tmp_path / "no-base"), "--registry", str(reg_dir)]
    ) == 1
    assert "base workspace" in capsys.readouterr().err
    assert not ws_bad_base.exists()

    # Corrupt lockfile fails cleanly without traceback and recovers with --force-overwrite.
    ws = tmp_path / "ws-corrupt"
    assert _cli_run(
        ["pkg", "install", "policy-order-a", "-w", str(ws), "--registry", str(reg_dir), "--device", "cpu", "--no-probe-runtimes"]
    ) == 0
    (ws / "rsinfer.lock.toml").write_text("schema = [broken\n", encoding="utf-8")

    assert _cli_run(["pkg", "list", "-w", str(ws)]) == 1
    assert "corrupt lockfile" in capsys.readouterr().err

    assert _cli_run(["pkg", "verify", "-w", str(ws)]) == 1
    capsys.readouterr()

    assert _cli_run(
        [
            "pkg", "install", "policy-order-a",
            "-w", str(ws),
            "--registry", str(reg_dir),
            "--device", "cpu",
            "--no-probe-runtimes",
            "--force-overwrite",
        ]
    ) == 0
    recovered = read_lockfile(ws)
    assert recovered is not None and [p.name for p in recovered.packages] == ["policy-order-a"]


def test_build_static_merge_index_copies_artifacts_and_enforces_immutability(tmp_path: Path) -> None:
    src_v1 = tmp_path / "src-v1"
    _make_static_pkg(src_v1, "policy-a", "0.1.0", "policy.order@1", "policies.a_ord")
    site1 = tmp_path / "site-v1"
    build_static_registry([src_v1], site1)

    # Nonexistent --merge-index fails cleanly.
    with pytest.raises(FileNotFoundError, match="merge index not found"):
        build_static_registry([src_v1], tmp_path / "site-err", merge_existing_index=tmp_path / "missing.json")

    # Merging v2 into a NEW output dir copies v1 artifacts so HTTP serving works for both!
    src_v2 = tmp_path / "src-v2"
    _make_static_pkg(src_v2, "policy-b", "0.1.0", "policy.compose@1", "policies.b_cmp")
    site2 = tmp_path / "site-v2"
    summary = build_static_registry([src_v2], site2, merge_existing_index=site1 / "v1" / "index.json")
    assert summary.packages_count == 2
    assert summary.releases_count == 2

    srv, base_url = _serve_dir(site2)
    try:
        cache = tmp_path / "cache"
        variants = fetch_remote_variants(base_url, cache_dir=cache)
        assert {"policy-a", "policy-b"} <= set(variants)
        res = resolve_packages(["policy-a", "policy-b"], variants, TargetProfile(device="cpu"))
        assert res.ok, res.errors
        # Materializing policy-a proves its .tar.gz was copied from site1 into site2!
        mats = [materialize_package(p, cache_dir=cache) for p in res.packages]
        assert len(mats) == 2
        # Cache files must be read-only to prevent symlink-mode poisoning.
        unit_in_cache = mats[0].root / "units" / "policies" / "a_ord" / "unit.py"
        if not unit_in_cache.exists():
            unit_in_cache = mats[1].root / "units" / "policies" / "a_ord" / "unit.py"
        assert (stat.S_IMODE(unit_in_cache.stat().st_mode) & 0o222) == 0
    finally:
        srv.shutdown()
        srv.server_close()

    # Digest conflict on existing (name, version, variant_key) fails immutability check.
    src_mut = tmp_path / "src-mut"
    mut_dir = _make_static_pkg(src_mut, "policy-a", "0.1.0", "policy.order@1", "policies.a_ord")
    (mut_dir / "units" / "policies" / "a_ord" / "unit.py").write_text("# mutated\n", encoding="utf-8")
    with pytest.raises(ValueError, match="immutable release conflict"):
        build_static_registry([src_mut], tmp_path / "site-conflict", merge_existing_index=site1 / "v1" / "index.json")


def test_yanked_exact_pin_readonly_cache_and_rsi_status_export_publish_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _isolate_env(tmp_path, monkeypatch)
    bare = _make_bare_repo(tmp_path)
    srv = RegistryServer("127.0.0.1", 0, tmp_path / "reg-data")
    srv.start_background()
    try:
        p1 = _make_sample_pkg(tmp_path / "src", version="0.1.0", marker="v1")
        p2 = _make_sample_pkg(tmp_path / "src", version="0.2.0", marker="v2")
        publish_package(p1, srv.url, publisher="alice")
        publish_package(p2, srv.url, publisher="alice")
        yank_package("policy-demo", "0.2.0", srv.url, reason="regression")

        # Exact pin of yanked release succeeds with warning (no duplicate ==0.2.0,==0.2.0 bug).
        ws_yank = tmp_path / "ws-yank-pin"
        assert _cli_run(
            [
                "pkg", "install", "policy-demo==0.2.0",
                "-w", str(ws_yank),
                "--registry", srv.url,
                "--no-builtin",
                "--mode", "copy",
                "--device", "cpu",
                "--no-probe-runtimes",
            ],
            repo_root=bare,
        ) == 0
        io_yank = capsys.readouterr()
        assert "yanked" in io_yank.err.lower()

        # pkg info name==ver works and lists sibling versions.
        assert _cli_run(["pkg", "info", "policy-demo==0.2.0", "--registry", srv.url, "--no-builtin"], repo_root=bare) == 0
        info_out = capsys.readouterr().out
        assert "0.2.0" in info_out and "yanked" in info_out.lower() and "0.1.0" in info_out

        # Copy-mode workspace file must be writable even though cache is read-only!
        ws_unit = ws_yank / "engine" / "policies" / "demo_ord" / "unit.py"
        assert (stat.S_IMODE(ws_unit.stat().st_mode) & stat.S_IWUSR) != 0
        ws_unit.write_text(ws_unit.read_text(encoding="utf-8") + "\nRSI_TUNED = True\n", encoding="utf-8")

        # pkg status & pkg list -w detect modification.
        status_obj = workspace_status(ws_yank)
        assert status_obj.dirty is True
        assert status_obj.modified_by_owner.get("policy-demo") == ("policies/demo_ord/unit.py",)
        assert _cli_run(["pkg", "status", "-w", str(ws_yank)], repo_root=bare) == 0
        assert "M engine/policies/demo_ord/unit.py" in capsys.readouterr().out
        assert _cli_run(["pkg", "list", "-w", str(ws_yank)], repo_root=bare) == 0
        assert "[modified]" in capsys.readouterr().out

        # Frozen-snapshot publish footgun guard rejects publishing .rsinfer/packages/<pkg>.
        assert _cli_run(
            ["pkg", "publish", str(ws_yank / ".rsinfer" / "packages" / "policy-demo"), "--registry", srv.url],
            repo_root=bare,
        ) == 1
        assert "pkg export" in capsys.readouterr().err

        # pkg export packages live workspace edits with bumped version and publishes cleanly!
        exported = tmp_path / "exported-demo"
        res_exp = export_package_from_workspace(ws_yank, "policy-demo", exported, version_override="0.3.0")
        assert res_exp.package.version == "0.3.0"
        assert "RSI_TUNED = True" in (exported / "units" / "policies" / "demo_ord" / "unit.py").read_text(encoding="utf-8")
        assert _cli_run(["pkg", "publish", str(exported), "--registry", srv.url], repo_root=bare) == 0
        capsys.readouterr()

        # Another consumer installs 0.3.0 and sees RSI_TUNED = True!
        ws_consumer = tmp_path / "ws-consumer"
        assert _cli_run(
            [
                "pkg", "install", "policy-demo",
                "-w", str(ws_consumer),
                "--registry", srv.url,
                "--no-builtin",
                "--device", "cpu",
                "--no-probe-runtimes",
            ],
            repo_root=bare,
        ) == 0
        assert "RSI_TUNED = True" in (ws_consumer / "engine" / "policies" / "demo_ord" / "unit.py").read_text(encoding="utf-8")

        # pkg sync --force-overwrite discards local edits cleanly!
        assert _cli_run(["pkg", "sync", "-w", str(ws_yank), "--force-overwrite"], repo_root=bare) == 0
        assert "RSI_TUNED" not in ws_unit.read_text(encoding="utf-8")
        assert workspace_status(ws_yank).dirty is False
    finally:
        srv.close()


def test_config_unset_publisher_adapt_commands_and_serve_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _isolate_env(tmp_path, monkeypatch)
    assert _cli_run(["pkg", "config", "set-publisher", "alice"]) == 0
    assert read_user_config().get("publisher") == "alice"
    assert _cli_run(["pkg", "config", "unset-publisher"]) == 0
    assert "publisher" not in read_user_config()
    capsys.readouterr()

    # adapt emits --pyright and publish_command in adapt_plan.json.
    import json

    reg_dir = _build_toy_registry(tmp_path)
    pkg = load_package(reg_dir / "kernels-sm100-fast")
    sc = create_adapt_scaffold(pkg, TargetProfile(device="cuda", arch="sm90"), tmp_path / "adapt-out", repo_root=REPO)
    plan = json.loads(sc.plan_path.read_text(encoding="utf-8"))
    assert any("--pyright" in cmd for cmd in plan["verify_commands"])
    assert "pkg publish" in plan["publish_command"]
    # Adapted files must be writable.
    assert (stat.S_IMODE((sc.out_dir / pkg.name / "package.toml").stat().st_mode) & stat.S_IWUSR) != 0

    # deploy/rsinfer.py serve validates nonexistent --workspace before creating --run dir.
    model_dir = tmp_path / "dummy-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"architectures": ["Qwen3_5ForCausalLM"]}', encoding="utf-8")
    run_dir = tmp_path / "run-should-not-exist"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "deploy" / "rsinfer.py"),
            "serve",
            str(model_dir),
            "--workspace",
            str(tmp_path / "no-such-ws"),
            "--run",
            str(run_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "does not exist or is not initialized" in proc.stderr
    assert not run_dir.exists()

    # deploy/bin/rsinfer respects RSINFER_PYTHON.
    env = dict(os.environ)
    env["RSINFER_PYTHON"] = sys.executable
    env["RSINFER_CONFIG"] = str(tmp_path / "config.toml")
    proc2 = subprocess.run(
        [str(REPO / "deploy" / "bin" / "rsinfer"), "pkg", "config", "show"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
