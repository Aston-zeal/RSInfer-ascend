"""Standalone tests for the RSInfer package manager, resolver, workspace assembly, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from deploy.pkg.adapt import create_adapt_scaffold
from deploy.pkg.env import TargetProfile
from deploy.pkg.manifest import discover_packages, load_package, search_packages
from deploy.pkg.resolver import resolve_packages
from deploy.pkg.verify import verify_workspace
from deploy.pkg.workspace import (
    LocalConflictError,
    WorkspaceError,
    assemble_workspace,
    init_workspace,
    read_lockfile,
)

REPO = Path(__file__).resolve().parents[3]


def _write_pkg(
    root: Path,
    *,
    name: str,
    version: str = "0.1.0",
    category: str = "policy",
    description: str = "Test package",
    tags: list[str] | None = None,
    devices: list[str] | None = None,
    archs: list[str] | None = None,
    provides_services: list[str] | None = None,
    provides_caps: list[str] | None = None,
    provides_models: list[str] | None = None,
    requires_pkgs: list[str] | None = None,
    requires_caps: list[str] | None = None,
    recommends_pkgs: list[str] | None = None,
    units: dict[str, tuple[str, str]] | None = None,
    recipe_code: str = "",
    test_code: str = "",
) -> Path:
    pkg_dir = root / name
    pkg_dir.mkdir(parents=True, exist_ok=True)
    devs = devices if devices is not None else ["cpu", "cuda"]
    lines = [
        "[package]",
        f'name = "{name}"',
        f'version = "{version}"',
        f'category = "{category}"',
        f'description = "{description}"',
        f"tags = {json.dumps(tags or [category, name])}",
        "",
        "[compat]",
        'rsinfer = ">=0.1.0,<1.0.0"',
        'python = ">=3.12"',
        f"devices = {json.dumps(devs)}",
    ]
    if archs:
        lines.append(f"archs = {json.dumps(archs)}")
    lines += [
        "",
        "[provides]",
        f"services = {json.dumps(provides_services or [])}",
        f"capabilities = {json.dumps(provides_caps or [])}",
        f"models = {json.dumps(provides_models or [])}",
        "",
        "[requires]",
        f"packages = {json.dumps(requires_pkgs or [])}",
        f"capabilities = {json.dumps(requires_caps or [])}",
        "",
        "[recommends]",
        f"packages = {json.dumps(recommends_pkgs or [])}",
        "",
        "[entry]",
        'units_root = "units"',
    ]
    if recipe_code:
        lines.append('recipe = "recipe.py"')
        (pkg_dir / "recipe.py").write_text(recipe_code, encoding="utf-8")
    if test_code:
        tests_dir = pkg_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        tname = f"test_{name.replace('-', '_')}.py"
        (tests_dir / tname).write_text(test_code, encoding="utf-8")
        lines += ["", "[verify]", f'pytest = ["tests/{tname}"]']
    (pkg_dir / "package.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    units_dir = pkg_dir / "units"
    units_dir.mkdir(parents=True, exist_ok=True)
    for rel_unit, (toml_body, py_body) in (units or {}).items():
        udir = units_dir / rel_unit
        udir.mkdir(parents=True, exist_ok=True)
        (udir / "__init__.py").write_text("", encoding="utf-8")
        (udir / "unit.toml").write_text(toml_body, encoding="utf-8")
        (udir / "unit.py").write_text(py_body, encoding="utf-8")
    return pkg_dir


def _build_toy_registry(base: Path) -> Path:
    reg = base / "toy-registry"
    _write_pkg(
        reg,
        name="policy-order-a",
        category="policy",
        description="Toy FCFS ordering policy",
        provides_services=["policy.order@1"],
        provides_caps=["policy.order@1"],
        units={
            "policies/order_a": (
                '[unit]\nid = "policies.order_a"\nkind = "logic"\n'
                'process = ["sched"]\nentry = "policies.order_a.unit:Unit"\n\n'
                '[provides]\nservices = ["policy.order@1"]\n',
                "from __future__ import annotations\nfrom typing import Any\n"
                "from core.contracts.policy import ORDER, Candidate\n"
                "class OrderA:\n"
                "    def order(self, waiting: list[Candidate]) -> list[int]:\n"
                "        return [c.request for c in waiting]\n"
                "class Unit:\n"
                "    def __init__(self, ctx: Any, config: Any) -> None:\n"
                "        ctx.provide(ORDER, OrderA())\n",
            )
        },
        test_code="def test_order_a() -> None:\n    import policies.order_a.unit as m\n    assert hasattr(m, 'OrderA')\n",
    )
    _write_pkg(
        reg,
        name="policy-compose-a",
        category="policy",
        description="Toy compose policy",
        provides_services=["policy.compose@1"],
        provides_caps=["policy.compose@1"],
        units={
            "policies/compose_a": (
                '[unit]\nid = "policies.compose_a"\nkind = "logic"\n'
                'process = ["sched"]\nentry = "policies.compose_a.unit:Unit"\n\n'
                '[provides]\nservices = ["policy.compose@1"]\n',
                "from __future__ import annotations\nfrom typing import Any\n"
                "from core.contracts.policy import COMPOSE, StepView, Take\n"
                "class ComposeA:\n"
                "    def compose(self, view: StepView) -> list[Take]:\n"
                "        return []\n"
                "class Unit:\n"
                "    def __init__(self, ctx: Any, config: Any) -> None:\n"
                "        ctx.provide(COMPOSE, ComposeA())\n",
            )
        },
    )
    _write_pkg(
        reg,
        name="kernels-base",
        category="kernel",
        description="Portable CPU/GPU base kernels",
        provides_caps=["op.pack.base@1"],
        provides_services=["layers.sampler@1"],
        units={
            "kernels/base_ops": (
                '[unit]\nid = "kernels.base_ops"\nkind = "logic"\n'
                'process = ["worker"]\nentry = "kernels.base_ops.unit:Unit"\n\n'
                '[provides]\nservices = ["layers.sampler@1"]\n\n'
                '[requires]\nservices = ["kernels.catalog@1"]\n',
                "from __future__ import annotations\nfrom typing import Any\n"
                "class Unit:\n"
                "    def __init__(self, ctx: Any, config: Any) -> None:\n"
                "        self.catalog = ctx.require('kernels.catalog@1')\n"
                "        ctx.provide('layers.sampler@1', self)\n",
            )
        },
    )
    _write_pkg(
        reg,
        name="kernels-sm100-fast",
        category="kernel",
        description="SM100-only accelerator kernels",
        devices=["cuda"],
        archs=["sm100"],
        provides_caps=["op.pack.sm100@1"],
        requires_pkgs=["kernels-base"],
        units={
            "kernels/sm100_fast": (
                '[unit]\nid = "kernels.sm100_fast"\nkind = "logic"\n'
                'process = ["worker"]\nentry = "kernels.sm100_fast.unit:Unit"\n\n'
                '[requires]\nservices = ["kernels.catalog@1"]\n',
                "from __future__ import annotations\nfrom typing import Any\n"
                "class Unit:\n"
                "    def __init__(self, ctx: Any, config: Any) -> None:\n"
                "        self.catalog = ctx.require('kernels.catalog@1')\n",
            )
        },
    )
    _write_pkg(
        reg,
        name="toy-model",
        category="model",
        description="Toy model package with recipe and GPU recommends",
        tags=["model", "toy"],
        provides_services=["model@1"],
        provides_caps=["model@1", "model.toy@1"],
        provides_models=["ToyForCausalLM"],
        requires_caps=["policy.order@1", "policy.compose@1", "op.pack.base@1"],
        recommends_pkgs=["kernels-sm100-fast"],
        units={
            "models/toy": (
                '[unit]\nid = "models.toy"\nkind = "logic"\n'
                'process = ["worker"]\nentry = "models.toy.unit:Unit"\n\n'
                '[provides]\nservices = ["model@1"]\n',
                "from __future__ import annotations\nfrom typing import Any\n"
                "class Unit:\n"
                "    def __init__(self, ctx: Any, config: Any) -> None:\n"
                "        ctx.provide('model@1', self)\n",
            )
        },
        recipe_code=(
            'NAME = "toy"\n'
            "def matches(cfg):\n"
            '    return "ToyForCausalLM" in (cfg.get("architectures") or [])\n'
            "def add_arguments(group):\n"
            '    group.add_argument("--toy-custom-flag", default="ok")\n'
        ),
        test_code="def test_toy_model() -> None:\n    import models.toy.unit as m\n    assert hasattr(m, 'Unit')\n",
    )
    _write_pkg(
        reg,
        name="toy-model-b",
        category="model",
        description="Second toy model for multi-model conflict & opt-in tests",
        provides_services=["model@1"],
        provides_caps=["model@1", "model.toyb@1"],
        provides_models=["ToyBForCausalLM"],
        requires_caps=["policy.order@1", "policy.compose@1", "op.pack.base@1"],
        units={
            "models/toyb": (
                '[unit]\nid = "models.toyb"\nkind = "logic"\n'
                'process = ["worker"]\nentry = "models.toyb.unit:Unit"\n\n'
                '[provides]\nservices = ["model@1"]\n',
                "from __future__ import annotations\nfrom typing import Any\n"
                "class Unit:\n"
                "    def __init__(self, ctx: Any, config: Any) -> None:\n"
                "        ctx.provide('model@1', self)\n",
            )
        },
    )
    return reg


def test_init_empty_core_workspace_passes_gates(tmp_path: Path) -> None:
    """An initialized bare-core workspace with ZERO installed packages passes Gate 0 & Gate 1."""
    ws = tmp_path / "ws-empty"
    prof = TargetProfile(device="cpu")
    lock = init_workspace(ws, REPO, prof, mode="symlink")
    assert lock.packages == ()
    assert (ws / "engine" / "framework.toml").is_file()
    report = verify_workspace(ws, repo_root=REPO)
    assert report.ok, [(g.gate, g.summary, g.details) for g in report.gates]


def test_resolve_and_install_respects_device_and_arch_recommends(tmp_path: Path) -> None:
    reg_dir = _build_toy_registry(tmp_path)
    reg = discover_packages([reg_dir])

    cpu = TargetProfile(device="cpu")
    res_cpu = resolve_packages(["toy-model"], reg, cpu)
    assert res_cpu.ok, res_cpu.errors
    cpu_names = {p.name for p in res_cpu.packages}
    assert {"toy-model", "policy-order-a", "policy-compose-a", "kernels-base"} <= cpu_names
    assert "kernels-sm100-fast" not in cpu_names

    ws_cpu = tmp_path / "ws-cpu"
    assemble_workspace(ws_cpu, REPO, res_cpu.packages, cpu, requested=["toy-model"])
    rep = verify_workspace(ws_cpu, repo_root=REPO, run_pytest=True)
    assert rep.ok, [(g.gate, g.summary, g.details) for g in rep.gates]

    sm100 = TargetProfile(device="cuda", arch="sm100")
    res_gpu = resolve_packages(["toy-model"], reg, sm100)
    assert res_gpu.ok, res_gpu.errors
    assert "kernels-sm100-fast" in {p.name for p in res_gpu.packages}


def test_multiple_models_conflict_unless_opted_in(tmp_path: Path) -> None:
    reg_dir = _build_toy_registry(tmp_path)
    reg = discover_packages([reg_dir])
    cpu = TargetProfile(device="cpu")

    res_conflict = resolve_packages(["toy-model", "toy-model-b"], reg, cpu)
    assert not res_conflict.ok
    assert any("model@1" in e for e in res_conflict.errors)

    res_multi = resolve_packages(["toy-model", "toy-model-b"], reg, cpu, allow_multiple_models=True)
    assert res_multi.ok, res_multi.errors
    ws = tmp_path / "ws-multi"
    assemble_workspace(ws, REPO, res_multi.packages, cpu, requested=["toy-model", "toy-model-b"], allow_multiple_models=True)
    rep = verify_workspace(ws, repo_root=REPO)
    assert rep.ok, [(g.gate, g.summary, g.details) for g in rep.gates]


def test_copy_mode_local_edit_preservation_and_conflict(tmp_path: Path) -> None:
    reg_dir = _build_toy_registry(tmp_path)
    reg = discover_packages([reg_dir])
    cpu = TargetProfile(device="cpu")

    res1 = resolve_packages(["policy-order-a"], reg, cpu)
    assert res1.ok
    ws = tmp_path / "ws-copy"
    assemble_workspace(ws, REPO, res1.packages, cpu, mode="copy", requested=["policy-order-a"])

    # Make a non-conflicting local edit to policy-order-a and add an untracked file.
    edited = ws / "engine" / "policies" / "order_a" / "unit.py"
    edited.write_text(edited.read_text(encoding="utf-8") + "\n# local rsi edit\n", encoding="utf-8")
    custom = ws / "engine" / "custom_note.txt"
    custom.write_text("keep me\n", encoding="utf-8")

    # Installing another non-overlapping package preserves local edits & untracked files.
    res2 = resolve_packages(["policy-order-a", "policy-compose-a"], reg, cpu)
    assert res2.ok
    assemble_workspace(ws, REPO, res2.packages, cpu, mode="copy", requested=["policy-order-a", "policy-compose-a"])
    assert "# local rsi edit" in edited.read_text(encoding="utf-8")
    assert custom.read_text(encoding="utf-8") == "keep me\n"

    # Removing policy-order-a when it has local edits triggers LocalConflictError unless force_overwrite=True.
    res3 = resolve_packages(["policy-compose-a"], reg, cpu)
    assert res3.ok
    with pytest.raises(LocalConflictError):
        assemble_workspace(ws, REPO, res3.packages, cpu, mode="copy", requested=["policy-compose-a"])

    assemble_workspace(ws, REPO, res3.packages, cpu, mode="copy", requested=["policy-compose-a"], force_overwrite=True)
    lock = read_lockfile(ws)
    assert lock is not None
    assert [p.name for p in lock.packages] == ["policy-compose-a"]


def test_search_and_adapt_scaffold(tmp_path: Path) -> None:
    reg_dir = _build_toy_registry(tmp_path)
    reg = discover_packages([reg_dir])
    assert "toy-model" in {p.name for p in search_packages(reg, "ToyForCausalLM")}

    sm103 = TargetProfile(device="cuda", arch="sm103")
    res = resolve_packages(["kernels-sm100-fast"], reg, sm103)
    assert not res.ok
    assert any("kernels-sm100-fast" in e for e in res.errors)

    pkg = load_package(reg_dir / "kernels-sm100-fast")
    scaffold = create_adapt_scaffold(pkg, sm103, tmp_path / "adapt-sm103", repo_root=REPO)
    assert scaffold.plan_path.is_file()
    assert scaffold.prompt_path.is_file()


def test_path_overlap_protection_and_cli_recipe_discovery(tmp_path: Path) -> None:
    with pytest.raises(WorkspaceError):
        init_workspace(REPO / "engine", REPO, TargetProfile(device="cpu"))

    reg_dir = _build_toy_registry(tmp_path)
    reg = discover_packages([reg_dir])
    cpu = TargetProfile(device="cpu")
    res = resolve_packages(["toy-model"], reg, cpu)
    assert res.ok
    ws = tmp_path / "ws-cli"
    assemble_workspace(ws, REPO, res.packages, cpu, mode="copy", requested=["toy-model"])

    proc = subprocess.run(
        [sys.executable, str(REPO / "deploy" / "rsinfer.py"), "serve", "--source", str(ws), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--toy-custom-flag" in proc.stdout


def test_offline_ascend_profile_and_cuda_package_exclusion(tmp_path):
    import argparse
    from deploy.pkg.cli import _add_profile_flags, _effective_profile
    from deploy.pkg.env import check_compat, merge_profile

    parser = argparse.ArgumentParser()
    _add_profile_flags(parser)
    args = parser.parse_args(["--device", "npu", "--arch", "Ascend910_9391", "--no-probe-runtimes",
                              "--with-runtime", "torch_npu"])
    target = _effective_profile(args)
    assert (target.device, target.arch, target.cuda_version) == ("npu", "ascend910_9391", "")
    assert target.runtimes == {"torch_npu"}
    npu = load_package(_write_pkg(tmp_path, name="npu-kernel", devices=["npu"], archs=["Ascend910_9391"]))
    gpu = load_package(_write_pkg(tmp_path, name="cuda-kernel", devices=["cuda"]))
    assert check_compat(npu, target).compatible
    assert not check_compat(gpu, target).compatible
    switched = merge_profile(TargetProfile(device="cuda", arch="sm100", cuda_version="13.0",
                                           runtimes=frozenset({"flashinfer"})), device="npu")
    assert (switched.arch, switched.cuda_version, switched.runtimes) == ("", "", frozenset())
