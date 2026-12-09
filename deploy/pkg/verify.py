"""Gate 0-3 verification for assembled RSInfer package workspaces."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .manifest import PackageManifest, load_package
from .workspace import WorkspaceError, read_lockfile


@dataclass(frozen=True)
class GateResult:
    gate: str
    ok: bool
    summary: str
    details: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerifyReport:
    ok: bool
    gates: tuple[GateResult, ...]


def verify_workspace(
    workspace: Path,
    *,
    run_pyright: bool = False,
    run_pytest: bool = False,
    repo_root: Path | None = None,
    allow_multiple_models: bool | None = None,
    on_start: Callable[[str], None] | None = None,
    on_gate: Callable[[GateResult], None] | None = None,
) -> VerifyReport:
    """Run Gate 0 (lockfile/layout) + Gate 1 (static ``check_tree``) + optional Gate 2/3."""
    ws = workspace.resolve()
    engine_dir = ws / "engine"
    gates: list[GateResult] = []

    def _start(gate: str) -> None:
        if on_start is not None:
            on_start(gate)

    def _emit(result: GateResult) -> None:
        gates.append(result)
        if on_gate is not None:
            on_gate(result)

    # Gate 0: Workspace structure & lockfile integrity
    _start("gate0.layout")
    g0_errors: list[str] = []
    if not (engine_dir / "framework.toml").is_file():
        g0_errors.append(f"missing core framework.toml under {engine_dir}")
    try:
        lock = read_lockfile(ws)
    except WorkspaceError as exc:
        g0_errors.append(str(exc))
        lock = None
    loaded_pkgs: list[PackageManifest] = []
    if lock is not None:
        for lp in lock.packages:
            if not lp.root.is_dir() or not (lp.root / "package.toml").is_file():
                g0_errors.append(f"locked package {lp.name!r} source missing at {lp.root}")
            else:
                try:
                    loaded_pkgs.append(load_package(lp.root))
                except ValueError as exc:
                    g0_errors.append(str(exc))
    _emit(
        GateResult(
            gate="gate0.layout",
            ok=not g0_errors,
            summary=f"{len(loaded_pkgs)} package(s) locked" if not g0_errors else f"{len(g0_errors)} layout error(s)",
            details=tuple(g0_errors),
        )
    )
    if g0_errors:
        return VerifyReport(ok=False, gates=tuple(gates))

    effective_multi = (
        allow_multiple_models
        if allow_multiple_models is not None
        else bool(lock is not None and lock.allow_multiple_models)
    )
    # Gate 1: RSInfer static manifest / import / config / service graph & conflict check
    _start("gate1.check_tree")
    g1_errors, g1_warnings, roles_checked = _gate1_check_tree(
        engine_dir, allow_multiple_models=effective_multi
    )
    _emit(
        GateResult(
            gate="gate1.check_tree",
            ok=not g1_errors,
            summary=(
                f"clean across roles {list(roles_checked)} ({len(g1_warnings)} warning(s))"
                if not g1_errors
                else f"{len(g1_errors)} static manifest/import error(s)"
            ),
            details=tuple(g1_errors),
        )
    )

    effective_repo = (repo_root or (lock.repo_root if lock else ws)).resolve()

    # Gate 2: Optional pyright against candidate engine_dir
    if run_pyright:
        _start("gate2.pyright")
        _emit(_gate2_pyright(engine_dir, effective_repo))

    # Gate 3: Optional package verify pytest suites isolated to candidate engine_dir
    if run_pytest:
        _start("gate3.pytest")
        test_paths, missing = _collect_verify_tests(loaded_pkgs)
        if missing:
            _emit(
                GateResult(
                    gate="gate3.pytest",
                    ok=False,
                    summary=f"{len(missing)} declared verify test(s) missing",
                    details=tuple(missing),
                )
            )
        else:
            _emit(_gate3_pytest(test_paths, engine_dir, effective_repo))

    return VerifyReport(ok=all(g.ok for g in gates), gates=tuple(gates))


def _gate1_check_tree(
    engine_dir: Path,
    *,
    allow_multiple_models: bool = False,
) -> tuple[list[str], list[str], tuple[str, ...]]:
    from core.common.framework import FrameworkModules
    from core.common.ids import HostId, UnitId
    from core.manifest.checks import check_tree
    from core.sourcetree import read_tree
    from core.supervisor.topology import HostSpec, Mesh, RankPlacement, RoleSpec, Topology

    tree = read_tree(engine_dir)
    host = HostId("verify-host")
    roles: list[RoleSpec] = []
    roles_checked: list[str] = ["control"]

    # Always validate frontend & sched (note: sched requires policies only when core.sched is included).
    frontend_units = tree.role_units(None, "frontend")
    if frontend_units:
        roles.append(RoleSpec("frontend", frontend_units, hosts=[host], per_rank=False, platform="fake"))
        roles_checked.append("frontend")

    sched_units = tree.role_units(None, "sched")
    has_policies = (
        any("policy.order@1" in s.manifest.provides.services for s in tree.units.values())
        and any("policy.compose@1" in s.manifest.provides.services for s in tree.units.values())
    )
    if sched_units and has_policies:
        roles.append(RoleSpec("sched", sched_units, hosts=[host], per_rank=False, platform="fake"))
        roles_checked.append("sched")
    elif UnitId("sched.reqs") in tree.units:
        roles.append(RoleSpec("sched", [UnitId("sched.reqs")], hosts=[host], per_rank=False, platform="fake"))
        roles_checked.append("sched(core)")

    # Validate worker role when at least one model package is installed (provides model@1).
    model_units = [u for u, s in tree.units.items() if "model@1" in s.manifest.provides.services]
    if model_units:
        worker_units = tree.role_units(None, "worker")
        roles.append(RoleSpec("worker", worker_units, per_rank=True, platform="torch_eager"))
        roles_checked.append("worker")

    # Validate PD router role if pd.router is installed.
    router_units = tree.role_units(None, "router")
    if router_units:
        roles.append(RoleSpec("router", router_units, hosts=[host], per_rank=False, platform="fake"))
        roles_checked.append("router")

    topo = Topology(
        hosts=[HostSpec(host, "inproc://verify", str(engine_dir.parent))],
        mesh=Mesh({"tp": 1}),
        placement=[RankPlacement(0, host, 0)],
        roles=roles,
    )
    errors, warnings = check_tree(engine_dir, topo, FrameworkModules.load(engine_dir))
    err_lines = [f"[{e.code}] {e.subject}: {e.reason}" for e in errors]

    # Static per-role service uniqueness check (catches ServiceConflictError before runtime).
    for role_spec in roles:
        owners: dict[str, list[str]] = {}
        for uid in role_spec.units:
            s = tree.units.get(uid)
            if s is None:
                continue
            for svc in s.manifest.provides.services:
                owners.setdefault(svc, []).append(str(uid))
        for svc, uids in sorted(owners.items()):
            if len(uids) <= 1:
                continue
            if svc == "model@1" and allow_multiple_models:
                continue
            err_lines.append(
                f"[pkg.service_conflict] {svc}: role {role_spec.name!r} has multiple providers {sorted(uids)}"
            )

    return (
        err_lines,
        [f"[{w.code}] {w.subject}: {w.reason}" for w in warnings],
        tuple(roles_checked),
    )


def _gate2_pyright(engine_dir: Path, repo_root: Path) -> GateResult:
    # Inherit repo [tool.pyright] diagnostic rules while strictly pinning extraPaths to
    # the candidate engine_dir (never repo packages/) and passing engine_dir as CLI target.
    cfg: dict[str, Any] = {
        "pythonVersion": "3.12",
        "pythonPlatform": "Linux",
        "typeCheckingMode": "strict",
        "reportMissingTypeStubs": False,
        "reportPrivateUsage": False,
        "reportUnknownMemberType": False,
        "reportUnknownArgumentType": False,
        "reportUnknownVariableType": False,
        "reportUnknownParameterType": False,
        "reportMissingParameterType": False,
        "reportUnknownLambdaType": False,
        "reportDeprecated": False,
    }
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        raw = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        tool_pyright = (raw.get("tool") or {}).get("pyright") or {}
        if isinstance(tool_pyright, dict):
            for k, v in tool_pyright.items():
                if k not in ("include", "exclude", "extraPaths"):
                    cfg[str(k)] = v
    cfg["extraPaths"] = [str(engine_dir), str(repo_root)]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(cfg, fh)
        cfg_path = Path(fh.name)
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pyright", "--pythonpath", sys.executable, "-p", str(cfg_path), str(engine_dir)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
    finally:
        cfg_path.unlink(missing_ok=True)
    lines = [line for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip()]
    return GateResult(
        gate="gate2.pyright",
        ok=proc.returncode == 0,
        summary="0 pyright errors" if proc.returncode == 0 else f"pyright exited {proc.returncode}",
        details=tuple(lines[-20:]) if proc.returncode != 0 else (),
    )


def _collect_verify_tests(
    packages: Sequence[PackageManifest],
) -> tuple[list[str], list[str]]:
    """Resolve declared ``[verify].pytest`` entries; report any missing test path as an error."""
    found: list[str] = []
    missing: list[str] = []
    for pkg in packages:
        for rel in pkg.verify.pytest:
            pkg_local = (pkg.root / rel).resolve()
            if pkg_local.exists():
                target = str(pkg_local)
            else:
                missing.append(f"{pkg.name}: declared verify test {rel!r} does not exist")
                continue
            if target not in found:
                found.append(target)
    return found, missing


def _gate3_pytest(test_paths: Sequence[str], engine_dir: Path, repo_root: Path) -> GateResult:
    if not test_paths:
        return GateResult(gate="gate3.pytest", ok=True, summary="no package verify tests declared")
    env = {
        **os.environ,
        "PYTHONPATH": f"{engine_dir}{os.pathsep}{repo_root}",
        "RSINFER_VERIFY_ENGINE": str(engine_dir),
    }
    # Override pyproject.toml's pythonpath so pytest imports strictly from the candidate engine_dir
    # (never from monorepo packages/*/*/units).
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--import-mode=importlib",
            "-o",
            f"pythonpath={engine_dir}\n{repo_root}",
            *test_paths,
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    lines = [line for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip()]
    return GateResult(
        gate="gate3.pytest",
        ok=proc.returncode == 0,
        summary=(
            f"passed {len(test_paths)} test suite(s)"
            if proc.returncode == 0
            else f"pytest failed (exit {proc.returncode})"
        ),
        details=tuple(lines[-25:]) if proc.returncode != 0 else (),
    )
