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


def test_remote_index_and_lockfile_security_guards(tmp_path: Path) -> None:
    """Block cache path traversal, file:// SSRF, empty SHA-256 bypass, and package identity spoofing."""
    from deploy.pkg.env import _version_matches
    from deploy.pkg.registry import (
        RegistryError,
        manifest_from_index_record,
        materialize_artifact_url,
        pack_package,
    )
    from deploy.pkg.workspace import read_lockfile_path

    valid_sha = "a" * 64
    base_rec = {
        "name": "good-pkg",
        "version": "0.1.0",
        "sha256": valid_sha,
        "artifact_path": "/v1/artifacts/good-pkg/0.1.0/good.tar.gz",
        "manifest": {"name": "good-pkg", "version": "0.1.0", "category": "policy"},
    }
    for bad_fields in (
        {"name": "../../evil"},
        {"name": "/tmp/pwn"},
        {"sha256": ""},
        {"sha256": "not-hex"},
        {"artifact_path": "file:///etc/passwd"},
    ):
        rec = {**base_rec, **bad_fields}
        with pytest.raises(ValueError):
            manifest_from_index_record(rec, "https://example.invalid/reg", cache_dir=tmp_path / "cache")

    with pytest.raises(RegistryError, match="non-HTTP|disallowed"):
        materialize_artifact_url("good-pkg", "0.1.0", "file:///etc/passwd", valid_sha, cache_dir=tmp_path / "cache")

    # Spoofed tarball: index advertises pkg-a@0.1.0, but archive contains pkg-b@0.1.0.
    spoof_dir = _make_sample_pkg(tmp_path / "spoof-src", name="pkg-b", version="0.1.0")
    tar_bytes, tar_sha, _ = pack_package(spoof_dir)
    site = tmp_path / "spoof-site"
    (site / "pkg-a.tar.gz").parent.mkdir(parents=True, exist_ok=True)
    (site / "pkg-a.tar.gz").write_bytes(tar_bytes)
    srv, url = _serve_dir(site)
    try:
        with pytest.raises(RegistryError, match="identity mismatch"):
            materialize_artifact_url(
                "pkg-a",
                "0.1.0",
                f"{url}/pkg-a.tar.gz",
                tar_sha,
                cache_dir=tmp_path / "cache-spoof",
            )
    finally:
        srv.shutdown()
        srv.server_close()

    # Crafted lockfile with traversal name, file:// URL, or escaping recipe path must be rejected.
    for bad_lock in (
        '[workspace]\n[profile]\n[[packages]]\nname = "../evil"\nversion = "0.1.0"\n',
        '[workspace]\n[profile]\n[[packages]]\nname = "good-pkg"\nversion = "0.1.0"\nsource_type = "registry"\nartifact_url = "file:///etc/passwd"\n',
        '[workspace]\n[profile]\n[[packages]]\nname = "good-pkg"\nversion = "0.1.0"\nroot = "pkg"\nrecipe = "../escape.py"\n',
    ):
        lp = tmp_path / f"bad-{abs(hash(bad_lock))}.lock.toml"
        lp.write_text(bad_lock, encoding="utf-8")
        with pytest.raises(WorkspaceError):
            read_lockfile_path(lp)

    # env._version_matches handles mixed-length tuples & ~= cleanly.
    assert _version_matches("13.0", ">=13.0.0") is True
    assert _version_matches("3.12.0", "<=3.12") is True
    assert _version_matches("11.0", "~=13.0") is False
    assert _version_matches("13.2", "~=13.0") is True


def test_symlink_escape_pack_core_guard_xss_and_registry_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject symlinks & core paths at pack/install/publish; prevent XSS and enforce optional Bearer auth."""
    import urllib.error
    import urllib.request

    from deploy.pkg.registry import RegistryError, pack_package
    from deploy.pkg.registry_server import safe_json_for_script

    # 1. File symlink, directory symlink, and broken symlink inside units/ are rejected everywhere.
    secret_file = tmp_path / "host_secret.txt"
    secret_file.write_text("TOP_SECRET\n", encoding="utf-8")
    for kind in ("file_sym", "dir_sym", "broken_sym"):
        pdir = _write_pkg(tmp_path / f"sym-{kind}", name=f"sym-{kind}", category="policy")
        udir = pdir / "units" / "policies" / "sneaky"
        udir.mkdir(parents=True, exist_ok=True)
        if kind == "file_sym":
            (udir / "leak.py").symlink_to(secret_file)
        elif kind == "dir_sym":
            (udir / "leak_dir").symlink_to(tmp_path)
        else:
            (udir / "dangling.py").symlink_to(tmp_path / "does-not-exist-999")
        with pytest.raises(ValueError, match="forbidden symlink"):
            pack_package(pdir)
        pkg = load_package(pdir)
        for mode in ("copy", "symlink"):
            with pytest.raises(WorkspaceError, match="forbidden symlink"):
                assemble_workspace(
                    tmp_path / f"ws-{kind}-{mode}",
                    REPO,
                    [pkg],
                    TargetProfile(device="cpu"),
                    mode=mode,
                    requested=[pkg.name],
                )
        with pytest.raises(ValueError, match="forbidden symlink"):
            create_adapt_scaffold(pkg, TargetProfile(device="cpu"), tmp_path / f"ad-{kind}", repo_root=REPO)

    # 2. Reserved core paths are rejected at pack time (blocks build-static & publish).
    core_pdir = _write_pkg(tmp_path / "core-pwn", name="core-pwn", category="policy")
    (core_pdir / "units" / "core").mkdir(parents=True, exist_ok=True)
    (core_pdir / "units" / "core" / "evil.py").write_text("# bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reserved core path"):
        pack_package(core_pdir)

    # 3. XSS escaping + Host header sanitization + Bearer auth + corrupt POST 400 handling.
    assert "</script>" not in safe_json_for_script({"x": "</script><script>alert(1)</script>"})

    monkeypatch.delenv("RSINFER_REGISTRY_TOKEN", raising=False)
    srv = RegistryServer("127.0.0.1", 0, tmp_path / "auth-reg", auth_token="secret-tok-123")
    srv.start_background()
    try:
        xss_pkg = _make_sample_pkg(tmp_path / "xss-src", name="policy-xss", version="0.1.0", marker="</script><script>alert(1)</script>")
        # Missing auth -> 401
        with pytest.raises(RegistryError, match="401"):
            publish_package(xss_pkg, srv.url, publisher="alice")
        # Valid auth via env -> 201
        monkeypatch.setenv("RSINFER_REGISTRY_TOKEN", "secret-tok-123")
        res = publish_package(xss_pkg, srv.url, publisher="alice")
        assert res["ok"] is True

        # GET / with malicious Host header & stored XSS description must NOT contain raw </script><script>
        req = urllib.request.Request(f"{srv.url}/", headers={"Host": "evil</script><script>alert(1)</script>"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            page = resp.read().decode("utf-8")
        assert "</script><script>alert(1)</script>" not in page

        # Corrupt gzip upload returns HTTP 400 (not 500)
        bad_gz = urllib.request.Request(
            f"{srv.url}/v1/publish",
            data=b"\x1f\x8b\x08\x00corrupt",
            method="POST",
            headers={"Authorization": "Bearer secret-tok-123", "Content-Type": "application/gzip"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_gz:
            urllib.request.urlopen(bad_gz, timeout=5)
        assert exc_gz.value.code == 400

        # Non-object JSON body on /yank returns HTTP 400 (not 500)
        bad_yank = urllib.request.Request(
            f"{srv.url}/v1/packages/policy-xss/0.1.0/yank",
            data=b"[1, 2, 3]",
            method="POST",
            headers={"Authorization": "Bearer secret-tok-123", "Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_yk:
            urllib.request.urlopen(bad_yank, timeout=5)
        assert exc_yk.value.code == 400
    finally:
        srv.close()


def test_inplace_merge_immutability_corrupt_managed_upgrade_and_resolver_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cover in-place build-static immutability, corrupt managed-files recovery, in-place upgrades, and resolver bugs."""
    import json

    from deploy.pkg.resolver import _select_variant

    _isolate_env(tmp_path, monkeypatch)

    # 1. In-place build-static --merge-index must NOT overwrite existing tarball before conflict check
    #    and content_digest must match canonical 16-char PackageManifest.content_digest().
    src_v1 = tmp_path / "st-v1"
    p_v1 = _make_static_pkg(src_v1, "policy-imm", "0.1.0", "policy.order@1", "policies.imm_ord")
    site = tmp_path / "site-inplace"
    summary = build_static_registry([src_v1], site)
    idx = json.loads((site / "v1" / "index.json").read_text(encoding="utf-8"))
    assert idx["packages"]["policy-imm"][0]["content_digest"] == load_package(p_v1).content_digest()
    orig_tar = summary.artifacts[0].read_bytes()

    src_mut = tmp_path / "st-mut"
    p_mut = _make_static_pkg(src_mut, "policy-imm", "0.1.0", "policy.order@1", "policies.imm_ord")
    (p_mut / "units" / "policies" / "imm_ord" / "unit.py").write_text("# changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="immutable release conflict"):
        build_static_registry([src_mut], site, merge_existing_index=site / "v1" / "index.json")
    assert summary.artifacts[0].read_bytes() == orig_tar

    # 2. Corrupt managed-files.json returns clean error & recovers with --force-overwrite.
    reg_dir = _build_toy_registry(tmp_path)
    ws = tmp_path / "ws-managed"
    assert _cli_run(
        ["pkg", "install", "policy-order-a", "-w", str(ws), "--registry", str(reg_dir), "--device", "cpu", "--no-probe-runtimes"]
    ) == 0
    (ws / ".rsinfer" / "managed-files.json").write_text("{corrupt", encoding="utf-8")
    assert _cli_run(["pkg", "status", "-w", str(ws)]) == 1
    assert "corrupt managed-files" in capsys.readouterr().err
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
    assert workspace_status(ws).dirty is False

    # 3. Invalid --version on pkg export fails cleanly and does NOT leave output dir behind.
    bad_exp = tmp_path / "exp-badver"
    assert _cli_run(["pkg", "export", "policy-order-a", "-w", str(ws), "-o", str(bad_exp), "--version", "../0.9.9"]) == 1
    assert not bad_exp.exists()
    capsys.readouterr()

    # 4. In-place upgrade (0.1.0 -> 0.2.0 -> unpinned 0.3.0) succeeds without false version conflict!
    bare = _make_bare_repo(tmp_path)
    srv = RegistryServer("127.0.0.1", 0, tmp_path / "upg-reg")
    srv.start_background()
    try:
        for v in ("0.1.0", "0.2.0", "0.3.0"):
            publish_package(_make_sample_pkg(tmp_path / f"upg-{v}", version=v, marker=v), srv.url, publisher="alice")
        ws_upg = tmp_path / "ws-upg"
        assert _cli_run(
            ["pkg", "install", "policy-demo==0.1.0", "-w", str(ws_upg), "--registry", srv.url, "--no-builtin", "--device", "cpu", "--no-probe-runtimes"],
            repo_root=bare,
        ) == 0
        assert read_lockfile(ws_upg).packages[0].version == "0.1.0"  # type: ignore[union-attr]

        assert _cli_run(
            ["pkg", "install", "policy-demo==0.2.0", "-w", str(ws_upg), "--registry", srv.url, "--no-builtin", "--device", "cpu", "--no-probe-runtimes"],
            repo_root=bare,
        ) == 0
        assert read_lockfile(ws_upg).packages[0].version == "0.2.0"  # type: ignore[union-attr]

        assert _cli_run(
            ["pkg", "install", "policy-demo", "-w", str(ws_upg), "--registry", srv.url, "--no-builtin", "--device", "cpu", "--no-probe-runtimes"],
            repo_root=bare,
        ) == 0
        assert read_lockfile(ws_upg).packages[0].version == "0.3.0"  # type: ignore[union-attr]

        # pkg adapt with nonexistent exact version fails cleanly instead of silently picking another version.
        assert _cli_run(
            ["pkg", "adapt", "policy-demo==9.9.9", "--out", str(tmp_path / "ad-999"), "--registry", srv.url, "--no-builtin"],
            repo_root=bare,
        ) == 1
        assert "matches version" in capsys.readouterr().err
    finally:
        srv.close()

    # 5. Resolver specificity tie-breaker (hardware-specific beats generic at same version) &
    #    transitive range narrowing across BFS depths (a -> lib>=0.1.0, b -> c -> lib<0.3.0 => lib@0.2.0).
    p_gen = load_package(_write_pkg(tmp_path / "spec-gen", name="kern-x", version="0.1.0", category="kernel", devices=["cuda"]))
    p_sm100 = load_package(_write_pkg(tmp_path / "spec-sm100", name="kern-x", version="0.1.0", category="kernel", devices=["cuda"], archs=["sm100"]))
    picked, _ = _select_variant([p_gen, p_sm100], TargetProfile(device="cuda", arch="sm100"))
    assert picked is not None and picked.compat.archs == ("sm100",)

    lib_v1 = load_package(_write_pkg(tmp_path / "t-lib-1", name="lib-x", version="0.1.0", category="layer"))
    lib_v2 = load_package(_write_pkg(tmp_path / "t-lib-2", name="lib-x", version="0.2.0", category="layer"))
    lib_v3 = load_package(_write_pkg(tmp_path / "t-lib-3", name="lib-x", version="0.3.0", category="layer"))
    pkg_a = load_package(_write_pkg(tmp_path / "t-a", name="pkg-a", version="0.1.0", category="policy", requires_pkgs=["lib-x>=0.1.0"]))
    pkg_c = load_package(_write_pkg(tmp_path / "t-c", name="pkg-c", version="0.1.0", category="policy", requires_pkgs=["lib-x<0.3.0"]))
    pkg_b = load_package(_write_pkg(tmp_path / "t-b", name="pkg-b", version="0.1.0", category="policy", requires_pkgs=["pkg-c"]))
    res_narrow = resolve_packages(
        ["pkg-a", "pkg-b"],
        {"lib-x": (lib_v3, lib_v2, lib_v1), "pkg-a": (pkg_a,), "pkg-b": (pkg_b,), "pkg-c": (pkg_c,)},
        TargetProfile(device="cpu"),
    )
    assert res_narrow.ok, res_narrow.errors
    assert next(p for p in res_narrow.packages if p.name == "lib-x").version == "0.2.0"

    # 6. pkg remove of recommended-only package hints --no-recommends.
    ws_rec = tmp_path / "ws-rec"
    assert _cli_run(
        [
            "pkg", "install", "toy-model",
            "-w", str(ws_rec),
            "--registry", str(reg_dir),
            "--device", "cuda", "--arch", "sm100", "--no-probe-runtimes",
        ]
    ) == 0
    capsys.readouterr()
    assert _cli_run(["pkg", "remove", "kernels-sm100-fast", "-w", str(ws_rec), "--registry", str(reg_dir)]) == 1
    assert "--no-recommends" in capsys.readouterr().err
    assert _cli_run(["pkg", "remove", "kernels-sm100-fast", "-w", str(ws_rec), "--registry", str(reg_dir), "--no-recommends"]) == 0


def test_verify_streaming_and_serve_startup_ux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify Gate streaming callbacks, stale ``snapshots/.run`` cleanup, and readable startup logs."""
    import io
    import json

    import deploy.rsinfer as rsinfer_cli
    from deploy.pkg.verify import GateResult, verify_workspace

    _isolate_env(tmp_path, monkeypatch)
    reg_dir = _build_toy_registry(tmp_path)
    ws = tmp_path / "ws-stream"
    assert _cli_run(["pkg", "install", "toy-model", "-w", str(ws), "--registry", str(reg_dir), "--device", "cpu", "--no-probe-runtimes"]) == 0
    capsys.readouterr()

    # 1. verify_workspace invokes on_start / on_gate incrementally in gate order; --json stays pure JSON.
    events: list[tuple[str, str]] = []
    rep = verify_workspace(
        ws,
        repo_root=REPO,
        on_start=lambda g: events.append(("start", g)),
        on_gate=lambda r: events.append(("done", f"{r.gate}:{r.ok}")),
    )
    assert rep.ok
    assert events == [
        ("start", "gate0.layout"),
        ("done", "gate0.layout:True"),
        ("start", "gate1.check_tree"),
        ("done", "gate1.check_tree:True"),
    ]
    assert _cli_run(["pkg", "verify", "-w", str(ws), "--json"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert [g["gate"] for g in payload["gates"]] == ["gate0.layout", "gate1.check_tree"]

    # 2. Stale snapshots/.run cleanup removes old process dirs while keeping content-addressed snapshots.
    run = tmp_path / "run-reuse"
    stale_proc = run / rsinfer_cli.HOST / "snapshots" / ".run" / "frontend-0-0"
    stale_proc.mkdir(parents=True)
    (stale_proc / "log").write_text("old log\n", encoding="utf-8")
    kept_snap = run / rsinfer_cli.HOST / "snapshots" / "sha256-deadbeef"
    kept_snap.mkdir(parents=True)
    (kept_snap / "marker").write_text("keep\n", encoding="utf-8")
    rsinfer_cli._cleanup_stale_run_dirs(run)
    assert not stale_proc.parent.exists()
    assert (kept_snap / "marker").is_file()

    # 3. core.plan and control diagnostics formatters produce concise human-readable summaries.
    plan_json = json.dumps(
        {
            "platform": "cuda_graph",
            "device": ["cuda", "sm_100", "cuda_graph"],
            "states": {"kv.paged": {"k": "bf16"}, "gdn.slots": {"ssm": "f32"}},
            "cuda_graph": {
                "mode": "auto",
                "buckets": [128, 64, 1],
                "kept_bytes": 536870912,
                "seconds": {"1": 0.4, "64": 1.2, "128": 2.0},
                "reason": "",
            },
            "graph": {"layers.attn@1": {"decode": "flashinfer_decode"}},
            "decode": {"layers.attn@1": {"decode": "flashinfer_decode"}},
        }
    )
    formatted_plan = rsinfer_cli._format_core_plan_line(plan_json)
    assert any("platform=cuda_graph (cuda, sm_100)" in ln for ln in formatted_plan)
    assert any("captured 3 bucket(s) [1..128]" in ln and "0.50 GiB" in ln and "3.6s" in ln for ln in formatted_plan)
    assert any("Backends (graph): attn(decode=flashinfer_decode)" in ln for ln in formatted_plan)

    diag_dict = {
        "status": "aborted",
        "diagnostics": [
            {
                "component": "host-a",
                "phase": "spawn",
                "subject": "frontend-0",
                "code": "agent.rpc_error",
                "reason": "FileExistsError: frontend-0-0",
                "hint": "clean stale .run dir",
            }
        ],
    }
    diag_lines = rsinfer_cli._format_control_diagnostics(diag_dict)
    assert any("[agent.rpc_error] host-a/spawn (frontend-0): FileExistsError: frontend-0-0" in ln for ln in diag_lines)
    assert any("hint: clean stale .run dir" in ln for ln in diag_lines)
    assert rsinfer_cli._format_control_diagnostics(diag_dict["diagnostics"]) == diag_lines

    # 4. _StartupProgress relays spawned processes, incremental logs, core.plan, and skips raw control JSON.
    buf = io.StringIO()
    engine_log = run / "engine.log"
    engine_log.write_text("old run line\n", encoding="utf-8")
    prog = rsinfer_cli._StartupProgress(
        run,
        engine_log,
        engine_log_offset=engine_log.stat().st_size,
        started=0.0,
        stream=buf,
        heartbeat_s=999.0,
    )
    worker_dir = run / rsinfer_cli.HOST / "snapshots" / ".run" / "worker-0-2"
    worker_dir.mkdir(parents=True)
    worker_log = worker_dir / "log"
    worker_log.write_text("kernels.cuda: ready in 1.23 s\npartial-", encoding="utf-8")
    prog.poll()
    assert "Spawned worker-0" in buf.getvalue()
    assert "[worker-0] kernels.cuda: ready in 1.23 s" in buf.getvalue()
    assert "partial-" not in buf.getvalue()

    with worker_log.open("a", encoding="utf-8") as fh:
        fh.write(f"tail\ncore.plan: {plan_json}\n")
    with engine_log.open("a", encoding="utf-8") as fh:
        fh.write('{"control": "tcp://127.0.0.1:9999", "result": {"status": "committed"}}\n')
        fh.write("WARNING: control plane notice\n")
    prog.poll(final=True)
    text = buf.getvalue()
    assert "[worker-0] partial-tail" in text
    assert "[worker-0] CUDA Graph: captured 3 bucket(s) [1..128]" in text
    assert "[control] WARNING: control plane notice" in text
    assert '{"control":' not in text
    assert "old run line" not in text
    assert isinstance(GateResult("g", True, "ok"), GateResult)

