"""Bare-core boundary regression guards and model-agnostic extension contract tests.

Verifies that core ``engine/`` contains no concrete model names, reverse imports into model/kernel/
layer packages, or hardware accelerator library imports, and exercises the explicit extension
contracts (``CommitBackend``, ``SpecPlugin``, ``StateHolder`` sizing options, dynamic runtime
probing, and conditional deploy config emission).
"""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from core.common.ids import HostId, InstanceId, ProcId, UnitId
from core.contracts.columns import Column
from core.contracts.model import Assembly
from core.contracts.plan import Backend, CommitBackend, PlanKey, SpecCapabilities, SpecDecodeContext, SpecPlugin
from core.contracts.records import BatchPlan, RowDelta, StateOps
from core.contracts.state import StateDecl
from core.contracts.tensor import Binding, Tensor
from core.plan.unit import Unit as PlanUnit
from core.state.holder.unit import Holder
from deploy.pkg.env import TargetProfile, augment_profile_runtimes
from deploy.pkg.manifest import CompatSpec, PackageManifest
from deploy.pkg.registry_server import sample_install_target
from deploy.rsinfer import declared_config_keys, normalize_spec_algorithm
from executors.pytorch.spec import spec_draft_tokens
from executors.pytorch.unit import PyTorchExecutor
from unit.runtime.proxy import Provision, ServiceProxy

REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "engine"

_FORBIDDEN_MODEL_RE = re.compile(
    r"\b(qwen38|qwen3_5|qwen3\.8|ds\s*1017|deepseek|dsv4|deepinfer|engram|dflash|glm53|step5|mimo)\b",
    re.IGNORECASE,
)
_FORBIDDEN_IMPORT_ROOTS = frozenset({
    "triton",
    "flashinfer",
    "tilelang",
    "deep_gemm",
    "flash_mla",
    "tile_kernels",
    "deep_select",
    "kernels",
    "models",
    "layers",
})


def test_engine_contains_no_concrete_model_identifiers() -> None:
    """Core ``engine/`` Python code and unit manifests must stay free of concrete model names."""
    hits: list[str] = []
    for path in sorted(ENGINE.rglob("*")):
        if not path.is_file() or path.suffix not in (".py", ".toml"):
            continue
        rel = path.relative_to(REPO)
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            m = _FORBIDDEN_MODEL_RE.search(line)
            if m:
                hits.append(f"{rel}:{lineno}: {m.group(0)!r}")
    assert hits == [], f"model-specific identifier(s) leaked into core engine/: {hits}"

    plan_text = (ENGINE / "core" / "plan" / "unit.py").read_text(encoding="utf-8")
    assert '"layers.attn@1"' not in plan_text and '"layers.gdn@1"' not in plan_text

    exec_text = (ENGINE / "executors" / "pytorch" / "unit.py").read_text(encoding="utf-8")
    spec_text = (ENGINE / "executors" / "pytorch" / "spec.py").read_text(encoding="utf-8")
    assert '"gdn.slots"' not in exec_text and '"gdn.slots"' not in spec_text


def test_engine_has_no_reverse_package_or_accelerator_imports() -> None:
    """Core ``engine/`` must not import package modules (kernels/models/layers) or GPU DSLs."""
    assert not (ENGINE / "kernels").exists(), "engine/kernels/ must not exist in bare core"
    violations: list[str] = []
    for path in sorted(ENGINE.rglob("*.py")):
        rel = path.relative_to(REPO)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in _FORBIDDEN_IMPORT_ROOTS:
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".", 1)[0]
                if root in _FORBIDDEN_IMPORT_ROOTS:
                    violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                root = node.args[0].value.split(".", 1)[0]
                if root in _FORBIDDEN_IMPORT_ROOTS:
                    violations.append(f"{rel}:{node.lineno}: import_module({node.args[0].value!r})")
    assert violations == [], f"forbidden reverse/accelerator import(s) in engine/: {violations}"


def test_frontend_http_model_default_is_model_agnostic() -> None:
    manifest = tomllib.loads((ENGINE / "frontend" / "http" / "unit.toml").read_text(encoding="utf-8"))
    assert manifest["config"]["frontend.model"]["default"] == "default"


class _DummyBinding:
    generation = 1

    def buffers(self) -> Mapping[str, Tensor]:
        return {}


class _PlainBackend:
    def __init__(self, name: str) -> None:
        self.name = name
        self.prepared = 0

    @property
    def binding(self) -> Binding:
        return _DummyBinding()

    def release_graphs(self) -> None:
        pass

    def resolve(self, states: Sequence[StateDecl]) -> Mapping[str, Mapping[str, str]]:
        return {"prefill": {"backend": "ref"}, "decode": {"backend": "ref"}, "graph": {"backend": "ref"}}

    def prepare(self, batch: Any, plan: BatchPlan, key: PlanKey) -> None:
        self.prepared += 1


class _RecurrentBackend(_PlainBackend):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.commits = 0

    def commit(self, steps: Tensor, track_steps: Tensor) -> None:
        self.commits += 1


class _FakeBatch:
    def __init__(self) -> None:
        self.paged_registered: list[str] = []
        self.spec_prepared: list[tuple[int, int, str]] = []
        self.rows: dict[int, Any] = {}
        self._tensors = {"last_token": torch.zeros(4, dtype=torch.int64)}

    @property
    def binding(self) -> Any:
        return type("B", (), {"generation": 1, "buffers": lambda _s: self._tensors})()

    def register_paged(self, kind: str) -> None:
        self.paged_registered.append(kind)

    def prepare_spec(self, draft_tokens: int, hidden_size: int, dtype: str) -> None:
        self.spec_prepared.append((draft_tokens, hidden_size, dtype))

    def check(self, delta: RowDelta, plan: BatchPlan) -> str:
        return ""

    def apply(self, delta: RowDelta, state: StateOps) -> None:
        pass

    def ids(self, kind: str) -> Mapping[int, Sequence[int]]:
        return {}

    def track(self, kind: str) -> tuple[list[int], list[int], list[int]]:
        return ([0], [1], [-32]) if kind == "ssm.slots" else ([], [], [])


class _FakeCatalog:
    version = 1

    def sources(self) -> list[str]:
        return []


class _FakePlatform:
    def info(self) -> Any:
        return type("Info", (), {"name": "fake"})()

    def devices(self) -> list[Any]:
        return [type("Dev", (), {"capabilities": ("cpu",)})()]

    def synchronize(self, device: int) -> None:
        pass


class _FakeCtx:
    def __init__(self, services: Mapping[str, Any]) -> None:
        self.platform = _FakePlatform()
        self.services = dict(services)
        self.provided: dict[str, Any] = {}

    def use(self, name: str) -> Any:
        return self.services[name]

    def effect(self, fn: Callable[[], Any], *, label: str = "") -> None:
        pass

    def derived(self, name: str, *, rebuild: str = "", units: Sequence[str] = ()) -> None:
        pass

    def provide(self, name: str, obj: Any) -> None:
        self.provided[name] = obj


def _proxy(name: str, obj: Any) -> ServiceProxy:
    owner = InstanceId(ProcId(HostId("h"), "worker", 0), UnitId("test.unit"), 1)
    return ServiceProxy(Provision(name, owner, obj))


def test_plan_discovers_commit_and_draft_backends_by_capability() -> None:
    """``core.plan`` classifies ``CommitBackend`` and draft backends without hardcoded service names."""
    attn = _PlainBackend("custom_attn")
    ssm = _RecurrentBackend("custom_ssm")
    assert isinstance(ssm, CommitBackend) and not isinstance(attn, CommitBackend)

    attn_proxy = _proxy("layers.custom_attn@1", attn)
    ssm_proxy = _proxy("layers.custom_ssm@1", ssm)
    states = [
        StateDecl("kv.custom", 0, {"k": ((16, 1, 8), "bf16")}, "request", tokens_per_item=16),
        StateDecl("ssm.slots", 1, {"s": ((8, 8), "f32")}, "slot"),
    ]
    model = type(
        "FakeModel",
        (),
        {
            "assembly": Assembly(["layers.custom_attn@1", "layers.custom_ssm@1"], states, []),
            "backends": {"layers.custom_attn@1": attn_proxy, "layers.custom_ssm@1": ssm_proxy},
            "stores": {"kv.custom": object(), "ssm.slots": object()},
        },
    )()
    batch = _FakeBatch()
    ctx = _FakeCtx({
        "model@1": _proxy("model@1", model),
        "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
        "worker.batch@1": _proxy("worker.batch@1", batch),
        "state.weights@1": _proxy("state.weights@1", object()),
    })
    cfg = {
        "plan.cuda_graph": "off",
        "plan.graph_memory_bytes": 1 << 20,
        "plan.graph_buckets": [],
        "batch.max_rows": 8,
        "holder.sleep": False,
    }
    unit = PlanUnit(ctx, cfg)
    assert batch.paged_registered == ["kv.custom"]
    assert unit.plans.draft_backends == [attn_proxy]
    assert unit.plans.commit_backends == [ssm_proxy]
    unit.plans.commit(torch.zeros(1), torch.zeros(1))
    assert ssm.commits == 1


class _DummySpecPlugin:
    algorithm = "block_spec"
    capabilities = SpecCapabilities(skip_standard_draft_graphs=True, owns_draft_tokens=True)

    def __init__(self) -> None:
        self.settled = 0
        self.decode_tracks: list[tuple[list[int], list[int], list[int]]] = []
        self.prefilled = 0
        self.closed = 0

    def validate_spec_config(self, config: Any) -> int:
        return 4 if config["spec.algorithm"] == "block_spec" else 0

    def prepare_graphs(self, sizes: Sequence[int], steps: int, device: Any, batch: Any,
                       backends: Sequence[Backend], verify_graphs: Mapping[int, Any], catalog: Any) -> None:
        pass

    def capture_bucket(self, size: int, batch: Any, model: Any, stores: Sequence[Any], recorder: Any) -> None:
        pass

    def graph_summary(self) -> Mapping[str, Any]:
        return {"plugin_graphs": True}

    def close_graphs(self) -> None:
        self.closed += 1

    def settle(self) -> None:
        self.settled += 1

    def prefill(self, plan: BatchPlan, rows: list[int], num_tokens: list[int], positions: list[int],
                input_ids: Tensor, pos: Tensor, last_index: Tensor) -> tuple[Tensor, Tensor]:
        self.prefilled += 1
        return torch.tensor([7], dtype=torch.int64), torch.zeros((1, 8))

    def step_decode(self, ctx: SpecDecodeContext) -> tuple[Tensor, Tensor, Any]:
        self.decode_tracks.append(ctx.state_track)
        done = type("Done", (), {"lengths": torch.tensor([2], dtype=torch.int64)})()
        return torch.tensor([[11, 12, 0, 0]], dtype=torch.int64), torch.tensor([2]), done


def test_spec_plugin_fail_fast_and_delegation() -> None:
    """Malformed ``model.spec_plugin`` fails fast; valid plugins handle custom algorithms end-to-end."""
    bad_model = type("BadModel", (), {"spec_plugin": object()})()
    base_cfg = {"spec.algorithm": "block_spec", "spec.num_steps": 3, "spec.eagle_topk": 1, "spec.num_draft_tokens": 4}
    with pytest.raises(TypeError, match="SpecPlugin"):
        spec_draft_tokens(base_cfg, bad_model)

    # Also verify core.plan fails fast on malformed model.spec_plugin.
    states = [StateDecl("kv.paged", 0, {"k": ((16, 1, 8), "bf16")}, "request", tokens_per_item=16)]
    bad_plan_model = type(
        "BadPlanModel",
        (),
        {"assembly": Assembly([], states, []), "backends": {}, "stores": {}, "spec_plugin": object()},
    )()
    ctx = _FakeCtx({
        "model@1": _proxy("model@1", bad_plan_model),
        "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
        "worker.batch@1": _proxy("worker.batch@1", _FakeBatch()),
        "state.weights@1": _proxy("state.weights@1", object()),
    })
    plan_cfg = {
        "plan.cuda_graph": "off",
        "plan.graph_memory_bytes": 1 << 20,
        "plan.graph_buckets": [],
        "batch.max_rows": 8,
        "holder.sleep": False,
    }
    with pytest.raises(TypeError, match="SpecPlugin"):
        PlanUnit(ctx, plan_cfg)

    # Inconsistent capabilities (owns_draft_tokens without skip_standard_draft_graphs) fail fast.
    bad_caps_plugin = _DummySpecPlugin()
    bad_caps_plugin.capabilities = SpecCapabilities(skip_standard_draft_graphs=False, owns_draft_tokens=True)
    bad_caps_model = type(
        "BadCapsModel",
        (),
        {"assembly": Assembly([], states, []), "backends": {}, "stores": {}, "spec_plugin": bad_caps_plugin,
         "draft_tokens": 4, "hidden_size": 8, "dtype": "bf16"},
    )()
    with pytest.raises(ValueError, match="skip_standard_draft_graphs"):
        PlanUnit(_FakeCtx({
            "model@1": _proxy("model@1", bad_caps_model),
            "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
            "worker.batch@1": _proxy("worker.batch@1", _FakeBatch()),
            "state.weights@1": _proxy("state.weights@1", object()),
        }), plan_cfg)

    # When draft_tokens == 0, spec_plugin is not attached to Plans and Plans.close() stays a no-op.
    inactive_plugin = _DummySpecPlugin()
    inactive_model = type(
        "InactivePluginModel",
        (),
        {"assembly": Assembly([], states, []), "backends": {}, "stores": {}, "spec_plugin": inactive_plugin,
         "draft_tokens": 0},
    )()
    inactive_unit = PlanUnit(_FakeCtx({
        "model@1": _proxy("model@1", inactive_model),
        "kernels.catalog@1": _proxy("kernels.catalog@1", _FakeCatalog()),
        "worker.batch@1": _proxy("worker.batch@1", _FakeBatch()),
        "state.weights@1": _proxy("state.weights@1", object()),
    }), plan_cfg)
    assert inactive_unit.plans.spec_plugin is None
    inactive_unit.plans.close()
    assert inactive_plugin.closed == 0

    # Valid SpecPlugin delegates config validation and step execution cleanly.
    plugin = _DummySpecPlugin()
    assert isinstance(plugin, SpecPlugin)
    good_model = type("GoodModel", (), {"spec_plugin": plugin})()
    assert spec_draft_tokens(base_cfg, good_model) == 4

    batch = _FakeBatch()
    plans = type("Plans", (), {"get": lambda _s, _k: object(), "required": False, "buckets": lambda _s, _p: []})()
    exe = PyTorchExecutor(
        _FakePlatform(), batch, cast(Any, plans), object(), {},
        spec_plugin=plugin, spec_track_kinds=("ssm.slots",),
    )
    decode_plan = BatchPlan(
        Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [5]),
        Column.of("i64", [42]), Column.of("u8", [0]), "decode", 0, 4,
    )
    step = exe.submit(1, RowDelta(), decode_plan, StateOps())
    assert not hasattr(step, "reason")
    sampled = step.finish()  # type: ignore[union-attr]
    assert list(sampled.counts.values()) == [2]
    assert list(sampled.tokens.values()) == [11, 12]
    assert plugin.settled == 1
    assert plugin.decode_tracks == [([0], [1], [-32])]


def test_holder_size_supports_extra_item_bytes_and_fixed_items() -> None:
    """``StateHolder.size`` supports auxiliary per-item bytes and fixed-size slot pools."""
    decls = [
        StateDecl("kv.paged", 0, {"k": ((16, 1, 64), "bf16")}, "request", tokens_per_item=16),  # 2048 B
        StateDecl("swa.slots", 1, {"r": ((64, 64), "bf16")}, "slot"),  # 8192 B
    ]
    holder = Holder(0, cpu=True, mem_fraction=0.85, state_ratio=0.5, max_slots=0, cpu_bytes=1 << 20)
    sized = holder.size(decls, 0, extra_item_bytes={"kv.paged": 2048}, fixed_items={"swa.slots": 10})
    assert sized["swa.slots"] == 10
    # Budget: 1 MiB - padding(4096 + 8192) - 10 * 8192 = 954,368 B; each kv item = 4096 B -> 233 pages.
    assert sized["kv.paged"] == (1048576 - (4096 + 8192) - 10 * 8192) // 4096

    asleep_holder = Holder(0, cpu=True, mem_fraction=0.85, state_ratio=0.5, max_slots=0, cpu_bytes=1 << 20, asleep=True)
    assert asleep_holder.size(decls, 0, fixed_items={"swa.slots": 10}) == {"kv.paged": 1, "swa.slots": 1}

    # When all paged kinds are pinned via fixed_items, remaining auto slot kinds use 100% of remaining budget
    # (not just state_ratio/(1+state_ratio)), and an oversized max_slots fails loudly instead of over-committing.
    slot_auto_holder = Holder(0, cpu=True, mem_fraction=0.85, state_ratio=0.0, max_slots=0, cpu_bytes=1 << 20)
    pinned_kv = slot_auto_holder.size(decls, 0, fixed_items={"kv.paged": 100})
    assert pinned_kv["kv.paged"] == 100
    expected_slots = (1048576 - (2048 + 8192) - 100 * 2048) // 8192
    assert pinned_kv["swa.slots"] == expected_slots

    overcommit_holder = Holder(0, cpu=True, mem_fraction=0.85, state_ratio=0.5, max_slots=1000, cpu_bytes=1 << 20)
    with pytest.raises(RuntimeError, match="the states do not fit"):
        overcommit_holder.size(decls, 0, fixed_items={"kv.paged": 100})


def test_dynamic_runtime_probing_and_deploy_helpers(tmp_path: Path) -> None:
    """Package runtime probing is data-driven and deploy CLI helpers are model-agnostic."""
    pkg = PackageManifest(
        name="custom-kernels",
        version="0.1.0",
        category="kernel",
        description="test",
        root=tmp_path,
        compat=CompatSpec(python_packages=("json", "nonexistent_runtime_xyz_987")),
    )
    base = TargetProfile(device="cpu", python_version="3.12.0", runtimes=frozenset())
    augmented = augment_profile_runtimes(base, [pkg])
    assert "json" in augmented.runtimes and "nonexistent_runtime_xyz_987" not in augmented.runtimes

    # Respects without_runtimes and detect_runtimes=False.
    assert "json" not in augment_profile_runtimes(base, [pkg], without_runtimes=("json",)).runtimes
    assert augment_profile_runtimes(base, [pkg], detect_runtimes=False) == base

    # Spec algorithm normalization preserves custom names while keeping NEXTN alias.
    assert normalize_spec_algorithm("") == ""
    assert normalize_spec_algorithm("EAGLE") == "eagle"
    assert normalize_spec_algorithm("NEXTN") == "eagle"
    assert normalize_spec_algorithm("BlockDraft") == "blockdraft"

    # Registry UI sample target dynamically selects a model package without hardcoding names.
    assert sample_install_target({}) == "<model-pkg>"
    assert sample_install_target({"empty-pkg": []}) == "<model-pkg>"
    assert sample_install_target({
        "kernels-ref": [{"category": "kernel", "manifest": {"category": "kernel"}}],
        "my-llm": [{"category": "model", "manifest": {"category": "model"}}],
    }) == "my-llm"

    # Bare-core worker units do not declare state.kv.dtype (that belongs to state-kv-paged).
    keys = declared_config_keys(REPO, [UnitId("worker.batch"), UnitId("executors.pytorch")])
    assert "state.kv.dtype" not in keys and "batch.max_rows" in keys and "spec.algorithm" in keys


def test_pkg_init_then_install_probes_custom_package_runtimes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``pkg init`` followed by ``pkg install`` detects non-baseline ``compat.python_packages``."""
    import argparse

    from deploy.pkg.cli import register_pkg_subparser
    from deploy.pkg.env import profile_matches_local_host

    monkeypatch.setenv("RSINFER_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("RSINFER_PKG_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("RSINFER_REGISTRY", raising=False)

    def run_pkg(argv: list[str]) -> int:
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="cmd", required=True)
        register_pkg_subparser(sub, REPO)
        ns = parser.parse_args(["pkg", *argv])
        return int(ns.func(ns))

    reg = tmp_path / "reg"
    for name, unit_id, service in (
        ("custom-rt-pkg", "policies.custom_rt", "policy.custom_rt@1"),
        ("extra-pkg", "policies.extra_rt", "policy.extra_rt@1"),
    ):
        pkg_dir = reg / name
        unit_dir = pkg_dir / "units" / "policies" / unit_id.split(".")[1]
        unit_dir.mkdir(parents=True)
        (unit_dir / "__init__.py").write_text("", encoding="utf-8")
        (pkg_dir / "package.toml").write_text(
            f'[package]\nname = "{name}"\nversion = "0.1.0"\ncategory = "policy"\n'
            'description = "Requires stdlib json as a runtime package"\n\n'
            '[compat]\nrsinfer = ">=0.1,<1.0"\ndevices = ["cpu", "cuda"]\npython_packages = ["json"]\n',
            encoding="utf-8",
        )
        (unit_dir / "unit.toml").write_text(
            f'[unit]\nid = "{unit_id}"\nkind = "logic"\nprocess = ["sched"]\n'
            f'entry = "{unit_id}.unit:Unit"\n\n[provides]\nservices = ["{service}"]\n',
            encoding="utf-8",
        )
        (unit_dir / "unit.py").write_text("class Unit:\n    def __init__(self, ctx, config):\n        pass\n",
                                          encoding="utf-8")

    ws = tmp_path / "ws"
    assert run_pkg(["init", "-w", str(ws), "--device", "cpu"]) == 0
    assert run_pkg(["install", "custom-rt-pkg", "extra-pkg", "-w", str(ws), "--registry", str(reg), "--no-builtin"]) == 0
    # pkg remove --reprobe also probes custom compat.python_packages for remaining packages.
    assert run_pkg(["remove", "extra-pkg", "-w", str(ws), "--registry", str(reg), "--no-builtin", "--reprobe"]) == 0

    # Cross-OS profile never probes local host runtimes.
    assert not profile_matches_local_host(TargetProfile(os_name="plan9", device="cpu"))
    # Cross-targeted workspace (--device cuda on a non-CUDA host) must NOT probe local host runtimes.
    if not torch.cuda.is_available():
        ws_cross = tmp_path / "ws-cross"
        assert run_pkg(["init", "-w", str(ws_cross), "--device", "cuda", "--arch", "sm100"]) == 0
        assert run_pkg(["install", "custom-rt-pkg", "-w", str(ws_cross), "--registry", str(reg), "--no-builtin"]) != 0
