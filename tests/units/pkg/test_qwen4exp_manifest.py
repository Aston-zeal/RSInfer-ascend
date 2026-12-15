"""Static consistency of the Qwen4Exp package's interfaces: the package and unit manifests
against the services and config keys the code actually uses, and the recipe against the units.

A stale ``[requires]``, an undeclared ``ctx.provide`` or a recipe importing a function that moved
fails at worker start or on ``rsinfer serve``; this test catches that at commit time, without an
NPU or an installed workspace.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "deploy/packages/qwen4exp"
UNITS = PACKAGE / "units"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNITS))

from core.common.manifest import discover  # noqa: E402
from deploy.pkg.manifest import load_package  # noqa: E402

PACKAGE_OF_SERVICE = {
    "state.kv.paged@1": "state-kv-paged",
    "state.gdn.slots@1": "state-gdn-slots",
    "layers.linear@1": "layers-std",
    "layers.norm@1": "layers-std",
    "layers.gdn@1": "layers-std",
    "layers.embedding@1": "layers-common",
    "hc.output_logits@1": "kernels-hc",
}
"""Required services this package does not provide itself, and who must be installed for them."""
CORE_SERVICES = frozenset({"kernels.catalog@1", "state.weights@1", "state.holder@1", "comm.group@1"})
OWN_SERVICES = frozenset({"model@1", "model.qwen4exp.boundaries@1", "layers.qwen4exp@1", "state.qwen4exp.ple@1"})
OWN_DEFINITIONS = frozenset({
    "qwen4exp.project@1", "qwen4exp.qsa_prolog@1", "qwen4exp.qsa_attention@1", "qwen4exp.float_moe@1",
    "qwen4exp.shared_float@1", "qwen4exp.dynamic_quant@1", "qwen4exp.route@1", "qwen4exp.ple_hash@1",
    "qwen4exp.ple_lookup@1", "qwen4exp.ple_project@1", "qwen4exp.ple_conv@1", "qwen4exp.ple_conv_verify@1",
    "qwen4exp.ple_commit@1", "qwen4exp.context_after@1",
})
EXTERNAL_DEFINITIONS = {
    "hc.mix@1": "kernels-hc",
    "hc.combine@1": "kernels-hc",
    "moe.w8a8_experts@1": "kernels-w8a8",
    "qsa.w8a8_projections@1": "kernels-w8a8",
    "norm.gemma_rms@1": "kernels-reference",
    "norm.rms_gated@1": "kernels-reference",
    "gemm.linear@1": "kernels-reference",
    "embed.lookup@1": "kernels-reference",
}
"""Definitions other packages register, with the package that must be installed."""


def sources() -> dict[str, tuple[Path, ast.Module]]:
    out: dict[str, tuple[Path, ast.Module]] = {}
    for path in sorted(UNITS.rglob("unit.py")):
        out[str(path.parent.relative_to(UNITS)).replace("\\", ".").replace("/", ".")] = (
            path, ast.parse(path.read_text(encoding="utf-8")))
    return out


def calls(tree: ast.Module, function: str) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("." + function) and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                found.add(first.value)
    return found


def config_reads(tree: ast.Module) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "config":
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                found.add(node.slice.value)
    return found


def definition_calls(tree: ast.Module) -> set[str]:
    """``catalog.call("<name>", ...)`` and ``self.kernels(phase, "<name>")`` arguments."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if ast.unparse(node.func).endswith(".call") and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                found.add(first.value)
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
            target = ast.unparse(node.func)
            if target.endswith("kernels") or target.endswith("self.kernels"):
                found.add(node.args[1].value)
    return found


def test_package_manifest_is_loadable_and_declares_its_units():
    manifest = load_package(PACKAGE)
    assert manifest.name == "qwen4exp"
    assert manifest.category == "model"
    assert manifest.recipe_path == PACKAGE / "recipe.py"
    assert manifest.design_path == PACKAGE / "DESIGN.md"
    assert set(manifest.provides.models) == {"Qwen4ExpForConditionalGeneration"}
    assert "model@1" in manifest.provides.services
    for path in manifest.verify.pytest:
        assert (PACKAGE / path).is_file(), path
    assert manifest.units_dir.is_dir()


def test_unit_manifests_parse_and_agree_with_the_code():
    manifests, problems = discover(UNITS)
    assert not problems, problems
    assert {manifest.id for manifest in manifests} >= {"models.qwen4exp", "layers.qwen4exp", "kernels.qwen4exp"}
    for unit, (_, tree) in sources().items():
        manifest = next(m for m in manifests if str(m.unit.entry).startswith(unit + "."))
        assert set(calls(tree, "provide")) == set(manifest.provides.services), f"{unit}: provide() vs [provides]"
        assert calls(tree, "use") <= set(manifest.requires.services), f"{unit}: undeclared ctx.use()"
        assert config_reads(tree) <= manifest.readable_keys(), f"{unit}: config reads not declared"
        assert manifest.unit.process == ["worker"], unit


def test_required_services_come_from_required_packages():
    manifests, _ = discover(UNITS)
    package = load_package(PACKAGE)
    required = set().union(*(set(m.requires.services) for m in manifests))
    missing = required - OWN_SERVICES - CORE_SERVICES - set(PACKAGE_OF_SERVICE)
    assert not missing, f"no package in this stack provides {sorted(missing)}"
    for service in required & set(PACKAGE_OF_SERVICE):
        assert PACKAGE_OF_SERVICE[service] in package.requires.packages, \
            f"{service} comes from {PACKAGE_OF_SERVICE[service]}, which is not required"
    assert "op.pack.base@1" in package.requires.capabilities
    # core.sched requires one order and one compose policy; without them the engine cannot start.
    assert {"policy.order@1", "policy.compose@1"} <= set(package.requires.capabilities)


def test_definitions_used_are_registered_or_recommended():
    package = load_package(PACKAGE)
    text = "\n".join(path.read_text(encoding="utf-8") for path, _ in sources().values())
    for definition in OWN_DEFINITIONS:
        assert f'"{definition}"' in text, f"{definition} is not registered by the units"
    used: set[str] = set()
    for _, tree in sources().values():
        used |= definition_calls(tree)
    unknown = used - OWN_DEFINITIONS - set(EXTERNAL_DEFINITIONS)
    assert not unknown, f"definitions used but registered by no package in the stack: {sorted(unknown)}"
    installed = set(package.requires.packages) | set(package.recommends.packages)
    for definition, provider in EXTERNAL_DEFINITIONS.items():
        if definition in used and provider != "kernels-reference":
            assert provider in installed, f"{definition} needs {provider}, which is not required/recommended"


def _recipe():
    spec = importlib.util.spec_from_file_location("qwen4exp_recipe_under_test", str(PACKAGE / "recipe.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_recipe_matches_cuts_and_imports_what_exists():
    recipe = _recipe()
    assert recipe.NAME == "qwen4exp" and recipe.PAGE_SIZE % 4 == 0
    assert recipe.matches({"model_type": "qwen4_exp"})
    assert recipe.matches({"architectures": ["Qwen4ExpForConditionalGeneration"]})
    assert not recipe.matches({"model_type": "qwen3_5"})
    source = (PACKAGE / "recipe.py").read_text(encoding="utf-8")
    # Cross-root imports are dynamic so a source tree type-checks from the repo root; the
    # recipe must still reach the unit that owns the state declarations and the checkpoint writer.
    assert 'import_module("models.qwen4exp.model")' in source
    assert 'import_module("models.qwen4exp.weights")' in source
    assert 'import_module("models.qwen4exp.config")' in source
    raw = {
        "text_config": {
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "ple_layer_ids": [2],
        },
    }
    cut = recipe.cut(raw, 2)
    assert cut["text_config"]["num_hidden_layers"] == 2
    assert cut["text_config"]["layer_types"] == ["linear_attention"] * 2
    assert cut["text_config"]["ple_layer_ids"] == [2]
    assert recipe.cut(raw, 0) is raw
    with pytest.raises(ValueError):
        recipe.cut({"text_config": {"num_hidden_layers": 2, "layer_types": ["linear_attention"] * 2}}, 3)


def test_recipe_worker_units_are_the_ones_the_package_ships():
    recipe = _recipe()
    manifests, _ = discover(UNITS)
    family = {manifest.id for manifest in manifests if "qwen4exp" in manifest.id}
    assert family <= recipe.WORKER_ONLY, f"{sorted(family - recipe.WORKER_ONLY)} missing from WORKER_ONLY"
