"""``rsinfer``: run this engine on one machine, and change it while it runs.

    python deploy/rsinfer.py serve <model dir> [--layers 8] [--dummy] [--detach]
    python deploy/rsinfer.py status | stop | sleep | wake           [--run DIR]
    python deploy/rsinfer.py control apply --source <workspace>     [--run DIR]
    python deploy/rsinfer.py chat "Hello" | complete "The capital of France is"
    python deploy/rsinfer.py checkpoint --config <HF dir> --layers 4 --out <dir>

Two kinds of command:

- The engine's life. ``serve`` starts one: a frontend, the scheduler host and one worker (TP1),
  through ``python -m core.control serve --spawn-agents``; in the foreground until Ctrl-C, or with
  ``--detach`` in the background. ``status`` says how it is, ``stop`` ends it, ``sleep`` gives its
  device memory back and ``wake`` takes it again.
- Changes to a running engine. ``control check|apply|status|introspect|logs`` is the control client
  (``python -m core.control.client``), with the engine's control address found for you.

A run directory (``--run``, default ``run/rsinfer``) is one engine: its topology and config, its
control plane's state, its snapshots and logs, and ``engine.json`` (its process and addresses).
Every command finds its engine through it.

What a model needs beyond the engine's own keys comes from its recipe (``deploy/models/``), picked
by the model's ``config.json``. ``--set KEY=VALUE`` sets any other config key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "engine")]

from deploy import roofline  # noqa: E402
from deploy.models.hf import cut, read_config  # noqa: E402
from deploy.pkg.cli import register_pkg_subparser  # noqa: E402
from deploy.pkg.env import probe_environment  # noqa: E402
from deploy.pkg.manifest import discover_packages  # noqa: E402
from deploy.pkg.recipes import RecipeEntry, discover_recipes, recipe_for_config  # noqa: E402
from deploy.pkg.resolver import resolve_packages  # noqa: E402
from deploy.pkg.workspace import WorkspaceError, assemble_workspace, default_registry_roots, read_lockfile  # noqa: E402

if TYPE_CHECKING:
    from core.common.ids import UnitId

HOST = "host-a"
SCHED = {"host": HOST, "role": "sched", "index": 0}
SPEC_ALGORITHM_ALIASES = {"NEXTN": "eagle"}
"""Compatibility aliases for ``--speculative-algorithm`` (e.g. NEXTN maps to built-in eagle)."""


def normalize_spec_algorithm(raw: str | None) -> str:
    """Normalize a ``--speculative-algorithm`` CLI value without restricting custom plugins."""
    if not raw:
        return ""
    cleaned = raw.strip()
    return SPEC_ALGORITHM_ALIASES.get(cleaned.upper(), cleaned.lower())


def declared_config_keys(source: Path, unit_ids: list[UnitId]) -> set[str]:
    """Return all config keys declared by ``unit_ids`` in ``source/engine``."""
    from core.sourcetree import read_tree

    tree = read_tree(source.resolve() / "engine")
    keys: set[str] = set()
    for uid in unit_ids:
        src = tree.units.get(uid)
        if src is not None:
            keys.update(src.manifest.config)
    return keys
WORKER = {"host": HOST, "role": "worker", "index": 0}
DEFAULT_RUN = Path("run/rsinfer")
ENGINE_FILE = "engine.json"


def _add_package_units_to_sys_path(source: Path) -> None:
    """Ensure ``source/engine`` (or monorepo package unit roots) are importable by recipes."""
    eng = str(source.resolve() / "engine")
    if eng not in sys.path:
        sys.path.insert(0, eng)
    if source.resolve() == REPO:
        for units_dir in sorted((REPO / "packages").glob("*/*/units")):
            s = str(units_dir)
            if s not in sys.path:
                sys.path.append(s)


def _installed_recipes(workspace: Path | None = None) -> list[RecipeEntry]:
    return discover_recipes(workspace=workspace, repo_root=REPO)


def recipe_for(cfg: dict[str, Any], *, workspace: Path | None = None) -> RecipeEntry:
    return recipe_for_config(cfg, _installed_recipes(workspace), repo_root=REPO)


def env(source: Path | None = None) -> dict[str, str]:
    eng = str((source or REPO).resolve() / "engine")
    return {**os.environ, "PYTHONPATH": eng}


def worker_units(source: Path, recipe: types.ModuleType) -> list[UnitId]:
    """The worker's units in the workspace ``source``: the units of its model's family, so those only
    another family runs stay out (two model units would both provide model@1)."""
    from core.sourcetree import read_tree

    all_recipes = [r.module for r in _installed_recipes(workspace=source)]
    others = frozenset().union(*(getattr(r, "WORKER_ONLY", frozenset()) for r in all_recipes if r.NAME != recipe.NAME))
    excluded = others.difference(getattr(recipe, "WORKER_ONLY", frozenset()))
    return [u for u in read_tree(source.resolve() / "engine").role_units(None, "worker") if u not in excluded]


def _ensure_source_workspace(
    args: argparse.Namespace,
    *,
    requested_packages: list[str],
    run: Path,
    device: str = "cpu",
) -> Path:
    """Resolve the engine ``--source`` directory.

    If ``--workspace`` is given (or ``--source`` already contains an assembled ``rsinfer.lock.toml``
    or custom ``engine/``), return it directly. When running directly against a repo containing
    ``packages/``, automatically resolve and assemble ``<run>/workspace/engine/``.
    """
    ws_opt: Path | None = getattr(args, "workspace", None)
    if ws_opt is not None:
        ws = ws_opt.resolve()
        if not (ws / "engine" / "framework.toml").is_file():
            raise SystemExit(
                f"workspace {ws} is not initialized: run `rsinfer pkg init --workspace {ws}` "
                f"and `rsinfer pkg install ... --workspace {ws}`"
            )
        return ws

    src = Path(args.source).resolve()
    if read_lockfile(src) is not None or (src != REPO and (src / "engine").is_dir()):
        return src

    reg = discover_packages(default_registry_roots(REPO))
    profile = probe_environment(
        device=device,
        extra_runtimes_to_probe=sorted({rt for p in reg.values() for rt in p.compat.python_packages}),
    )
    res = resolve_packages(requested_packages, reg, profile, include_recommends=True)
    if not res.ok:
        raise SystemExit(
            "failed to assemble workspace from configured registries: "
            + "; ".join(res.errors)
            + "\nRun `rsinfer pkg install <model-package> --workspace ./ws` and pass `--workspace ./ws`."
        )
    assembled = run / "workspace"
    assemble_workspace(assembled, REPO, res.packages, profile, mode="symlink", requested=requested_packages)
    return assembled


# ------------------------------------------------------------------ the run directory


def engine_record(run: Path) -> dict[str, Any]:
    """What ``serve`` wrote into ``engine.json``, completed from the run directory's own files (an
    engine started some other way has none): the control address from ``control/control.json``,
    the URL and the model name from ``config.json``."""
    path = run / ENGINE_FILE
    record: dict[str, Any] = json.loads(path.read_text()) if path.is_file() else {}
    control = run / "control" / "control.json"
    if "control" not in record and control.is_file():
        record["control"] = json.loads(control.read_text())["control"]
    config = run / "config.json"
    if config.is_file():
        values = json.loads(config.read_text())
        if "url" not in record and "frontend.http_port" in values:
            record["url"] = f"http://{reachable(values.get('frontend.http_bind') or '')}:{values['frontend.http_port']}"
        if "served_model_name" not in record and "frontend.model" in values:
            record["served_model_name"] = values["frontend.model"]
    return record


def control_address(run: Path) -> str:
    path = run / "control" / "control.json"
    if not path.is_file():
        raise SystemExit(f"{run}: no engine has come up here (no control/control.json); start one with serve")
    return str(json.loads(path.read_text())["control"])


def _argv(pid: int) -> list[str]:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")[:-1]
    except OSError:
        return []


def _processes() -> dict[int, list[str]]:
    """Every process's argv: from ``/proc`` (exact arguments) or, elsewhere, from ``ps``."""
    if Path("/proc/self/cmdline").exists():
        out: dict[int, list[str]] = {}
        for entry in Path("/proc").iterdir():
            if entry.name.isdigit() and (argv := _argv(int(entry.name))):
                out[int(entry.name)] = argv
        return out
    ps = subprocess.run(["ps", "-axww", "-o", "pid=,command="], capture_output=True, text=True, check=True)
    lines = (line.strip().split(None, 1) for line in ps.stdout.splitlines() if line.strip())
    return {int(p[0]): p[1].split() for p in lines if len(p) == 2}


def engine_processes(run: Path) -> tuple[int | None, list[int]]:
    """The engine of ``run``: its control plane (``core.control serve --state-dir <run>/control``)
    and the processes started for it, node agents and process hosts, whose arguments name a path
    in its host's directory (``<run>/host-a/``: the snapshots, the processes' specs). Only these two
    places count, not any path under ``run``: another engine may run from a directory inside it."""
    run = run.resolve()
    control_dir, host_dir = str(run / "control"), str(run / HOST)
    control: int | None = None
    procs: list[int] = []
    for pid, argv in _processes().items():
        if pid == os.getpid():
            continue
        if "core.control" in argv and "serve" in argv and _value(argv, "--state-dir") == control_dir:
            control = pid
            procs.append(pid)
        elif _is_engine(argv) and any(a == host_dir or a.startswith(host_dir + os.sep) for a in argv):
            procs.append(pid)
    return control, sorted(procs)


def _value(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def _is_engine(argv: list[str]) -> bool:
    """A process the control plane started: a node agent or a process host (not, say, a shell
    whose command names the run directory)."""
    return any(m in argv for m in ("core.nodeagent", "unit.runtime.host", "core.control"))


# ------------------------------------------------------------------ serve


def worker_gpu(requested: int | None, visibility: str = "CUDA_VISIBLE_DEVICES") -> int:
    """The physical GPU the topology places the worker on. The node agent sets each engine
    process's ``CUDA_VISIBLE_DEVICES`` from the topology alone, so without ``--gpu`` the caller's
    own ``CUDA_VISIBLE_DEVICES`` decides here, or every engine of a machine lands on GPU 0."""
    if requested is not None:
        return requested
    first = os.environ.get(visibility, "").split(",")[0].strip()
    if not first:
        return 0
    if not first.isdigit():
        raise SystemExit(f"{visibility}={os.environ[visibility]!r}: give the worker's GPU "
                         "by index with --gpu")
    return int(first)


def rank_gpus(args: argparse.Namespace) -> list[int]:
    """The physical GPU of each worker (rank): ``--gpus`` names one a rank; else ``--ranks`` workers on
    the one ``--gpu`` gives (or on the CPU: the numbers are then not used)."""
    if args.gpus:
        try:
            gpus = [int(g) for g in args.gpus.split(",")]
        except ValueError:
            raise SystemExit(f"--gpus {args.gpus!r}: physical GPU indices separated by commas") from None
        if args.gpu is not None or args.ranks not in (1, len(gpus)) or args.device not in ("cuda", "npu"):
            raise SystemExit("--gpus names one GPU a worker: not with --gpu, another --ranks, or --device cpu")
        return gpus
    if args.ranks < 1:
        raise SystemExit("--ranks must be at least 1")
    visibility = "ASCEND_RT_VISIBLE_DEVICES" if args.device == "npu" else "CUDA_VISIBLE_DEVICES"
    return [worker_gpu(args.gpu, visibility) if args.device != "cpu" else 0] * args.ranks


def worker(rank: int) -> dict[str, Any]:
    return {**WORKER, "index": rank}


def hicache_config(args: argparse.Namespace) -> dict[str, Any]:
    """``--hicache-*``. The shared store sits under host memory: without ``--hicache-size`` there is
    neither, so asking for one alone is an error rather than a cache silently off."""
    if args.hicache_size < 0:
        raise SystemExit(f"--hicache-size {args.hicache_size}: GiB of host memory, 0 for none")
    if args.hicache_storage_backend and args.hicache_size <= 0:
        raise SystemExit(f"--hicache-storage-backend {args.hicache_storage_backend} needs --hicache-size: the shared "
                         "store is read and written through host memory")
    if args.hicache_storage_backend == "mooncake" and not args.hicache_mooncake_master:
        raise SystemExit("--hicache-storage-backend mooncake needs --hicache-mooncake-master host:port")
    return {"hicache.capacity_bytes": int(args.hicache_size * 2**30),
            "hicache.storage": args.hicache_storage_backend or "",
            "hicache.mooncake_master": args.hicache_mooncake_master}


def parse_set(items: list[str]) -> dict[str, Any]:
    """``KEY=VALUE`` pairs; a value that parses as JSON is taken as such, else as a string."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set {item!r}: KEY=VALUE expected")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    return out


def plan(args: argparse.Namespace) -> tuple[Path, Path, dict[str, float], types.ModuleType]:
    """Write ``topology.json`` and ``config.json`` into the run directory."""
    import msgspec

    from core.change.config import ChangeTunables
    from core.common.ids import HostId
    from core.supervisor import HostSpec, Mesh, RankPlacement, RoleSpec, Topology

    model = Path(args.model).resolve()
    cfg = read_config(model)
    run = args.run.resolve()
    ws_opt: Path | None = getattr(args, "workspace", None)
    src_opt: Path = Path(args.source).resolve()
    if ws_opt is not None and src_opt != REPO.resolve() and ws_opt.resolve() != src_opt:
        raise SystemExit(
            f"conflicting --workspace ({ws_opt.resolve()}) and --source ({src_opt}): pass only one"
        )
    if ws_opt is not None:
        ws_resolved = ws_opt.resolve()
        if not ws_resolved.is_dir() or not (ws_resolved / "engine" / "framework.toml").is_file():
            raise SystemExit(
                f"workspace {ws_resolved} does not exist or is not initialized: "
                f"run `rsinfer pkg install <model-pkg> -w {ws_opt}` first"
            )
        recipe_ws: Path | None = ws_resolved
    elif src_opt != REPO.resolve():
        if not src_opt.is_dir() or not (src_opt / "engine" / "framework.toml").is_file():
            raise SystemExit(
                f"source workspace {src_opt} does not exist or is not initialized: "
                f"run `rsinfer pkg install <model-pkg> -w {args.source}` first"
            )
        recipe_ws = src_opt
    else:
        recipe_ws = None
    recipe_entry = recipe_for(cfg, workspace=recipe_ws)
    recipe = recipe_entry.module
    requested_pkgs = [recipe_entry.package_name]
    if args.hicache_size > 0:
        requested_pkgs.append("hicache")
    source = _ensure_source_workspace(args, requested_packages=requested_pkgs, run=run, device=args.device)
    args.source = source
    _add_package_units_to_sys_path(source)
    args.page_size = args.page_size or getattr(recipe, "PAGE_SIZE", 16)
    workers = worker_units(source, recipe)
    declared_worker_keys = declared_config_keys(source, workers)
    kv_dtype_cfg: dict[str, Any] = {}
    if args.kv_dtype is not None:
        kv_dtype_cfg["state.kv.dtype"] = args.kv_dtype
    elif "state.kv.dtype" in declared_worker_keys:
        kv_dtype_cfg["state.kv.dtype"] = "auto"
    has_host_cache = any(str(u) == "state.host_cache" for u in workers)
    if args.hicache_size > 0 and not has_host_cache:
        raise SystemExit(
            "--hicache-size requires the 'hicache' package (unit state.host_cache); "
            f"install it with `rsinfer pkg install hicache --workspace {source}`"
        )
    hicache_cfg = hicache_config(args)
    if not has_host_cache and not hicache_cfg.get("hicache.mooncake_master"):
        hicache_cfg.pop("hicache.mooncake_master", None)
    if args.layers:
        cfg = cut(cfg, args.layers)
    weights = "" if args.dummy else str((args.weights or model).resolve())
    if weights and not (Path(weights) / "model.safetensors.index.json").is_file() and not list(Path(weights).glob("*.safetensors")):
        print(f"no *.safetensors in {weights}: dummy weights", file=sys.stderr)
        weights = ""
    args.dummy = not weights
    cuda = args.device == "cuda"
    host = HostId(HOST)
    # Several workers are data parallel: each has requests of its own (a scheduling domain). Whether
    # they also share the model between them (expert parallel) is the model family's (its recipe).
    args.rank_gpus = rank_gpus(args)
    ranks = len(args.rank_gpus)
    topology = Topology(
        hosts=[HostSpec(host, args.control_host, str(run / HOST / "snapshots"))],
        mesh=Mesh({"tp": 1} if ranks == 1 else {"dp": ranks}),
        placement=[RankPlacement(rank, host, gpu) for rank, gpu in enumerate(args.rank_gpus)],
        roles=[RoleSpec("frontend", [], hosts=[host]), RoleSpec("sched", [], hosts=[host], leads_epochs=True),
               RoleSpec("worker", workers, per_rank=True, platform=worker_platform(args),
                        platform_options={"cuda": 1} if cuda else {},
                        env=dict(getattr(recipe, "WORKER_ENV", {})) if cuda else {})])
    config: dict[str, Any] = {
        # frontend
        "frontend.model": args.served_model_name or recipe.SERVED_NAME,
        "frontend.tokenizer_path": str((args.tokenizer or model).resolve()), "frontend.model_path": str(model),
        "frontend.http_bind": args.host, "frontend.http_port": args.port, "frontend.scheduler": SCHED,
        "frontend.response_timeout_s": float(args.timeout),
        # scheduler host
        "sched.workers": [worker(rank) for rank in range(ranks)], "sched.domains": ranks,
        "sched.frontend_host": HOST, "sched.max_batch": args.max_rows,
        "sched.token_budget": args.token_budget, "sched.overlap": args.overlap,
        "alloc.radix_cache": not args.disable_radix_cache,
        # the prefix cache's host and shared tiers
        **hicache_cfg,
        # speculation (built-in eagle chain or model-provided SpecPlugin)
        "spec.algorithm": normalize_spec_algorithm(args.speculative_algorithm),
        "spec.num_steps": args.speculative_num_steps, "spec.eagle_topk": args.speculative_eagle_topk,
        "spec.num_draft_tokens": args.speculative_num_draft_tokens,
        # worker
        "worker.scheduler": SCHED, "weights.path": weights,
        "state.kv.page_size": args.page_size, **kv_dtype_cfg,
        "batch.max_rows": args.max_rows, "batch.max_context_len": args.max_context,
        # Workers on one card (--ranks) share its part between them.
        "holder.mem_fraction": args.mem_fraction / max(args.rank_gpus.count(gpu) for gpu in args.rank_gpus),
        "holder.max_slots": args.max_slots, "holder.cpu_bytes": args.cpu_bytes,
        "plan.cuda_graph": args.cuda_graph, "plan.graph_buckets": args.graph_buckets,
        "plan.graph_memory_bytes": args.graph_memory_bytes,
        **recipe.config(args, cfg, model),
        **({"comm.device_backend": "hccl", "plan.cuda_graph": "off"} if args.device == "npu" else {}),
        **parse_set(args.set),
    }
    run.mkdir(parents=True, exist_ok=True)
    topo_file, config_file = run / "topology.json", run / "config.json"
    topo_file.write_bytes(msgspec.json.encode(topology))
    config_file.write_text(json.dumps(config, indent=1))
    # A change's execution may read the weights again (a wake), as start-up does: it gets as long
    # as start-up, and not less than the engine's own limit.
    tunables = {"supervisor.checkin_timeout_s": float(args.timeout), "change.prepare_timeout_s": float(args.timeout),
                "change.execute_timeout_s": max(float(args.timeout), ChangeTunables().execute_timeout_s)}
    return topo_file, config_file, tunables, recipe


def worker_platform(args: argparse.Namespace) -> str:
    if args.device == "npu":
        if args.cuda_graph == "required":
            raise ValueError("ascend_eager supports eager execution only")
        return "ascend_eager"
    return "cuda_graph" if args.device == "cuda" and args.cuda_graph != "off" else "torch_eager"


def serve_command(args: argparse.Namespace, topo: Path, config: Path, tunables: dict[str, float]) -> list[str]:
    return [sys.executable, "-m", "core.control", "serve", "--source", str(args.source.resolve()), "--topology", str(topo),
            "--state-dir", str(args.run.resolve() / "control"), "--host", HOST, "--bind", args.control_host,
            "--config", str(config), "--spawn-agents", "--platform",
            json.dumps({"name": worker_platform(args)}), "--tunables", json.dumps(tunables),
            "--proc-tunables", json.dumps(args.proc_tunables)]


def reachable(host: str) -> str:
    """The address a client on this machine reaches a server listening on ``host`` at: the
    loopback one for a wildcard (``0.0.0.0``, ``::``), an IPv6 address in brackets."""
    if host in ("", "0.0.0.0"):
        return "127.0.0.1"
    if host == "::":
        return "[::1]"
    return f"[{host}]" if ":" in host else host


def _stop_with_parent() -> None:
    """In the foreground, the engine stops (SIGTERM, an orderly shutdown) when this command goes,
    however it goes: an engine nobody holds keeps its GPU memory."""
    if sys.platform == "linux":
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def _cleanup_stale_run_dirs(run: Path) -> None:
    """Remove leftover per-process run directories from an earlier stopped engine.

    NodeAgent names spawned process directories ``<role>-<index>-<n>`` starting from 0
    with ``mkdir(exist_ok=False)``. Once ``engine_processes`` confirms nothing is running
    in ``run``, clearing ``<run>/<HOST>/snapshots/.run`` lets ``serve`` cleanly reuse the
    same ``--run`` directory while preserving content-addressed snapshots and control logs.
    """
    proc_runs = run / HOST / "snapshots" / ".run"
    if proc_runs.exists():
        shutil.rmtree(proc_runs)


def _proc_label(dirname: str) -> str:
    """Shorten a nodeagent process run dir name (e.g. ``worker-0-2`` -> ``worker-0``)."""
    base, sep, suffix = dirname.rpartition("-")
    return base if sep and suffix.isdigit() else dirname


def _format_bytes(num_bytes: int | float) -> str:
    if num_bytes >= 0.1 * (1024**3):
        return f"{num_bytes / (1024**3):.2f} GiB"
    return f"{num_bytes / (1024**2):.1f} MiB"


def _format_core_plan_line(payload: str) -> list[str]:
    """Turn a worker's raw ``core.plan: {json}`` line into human-readable summary lines."""
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return [f"core.plan: {payload[:240]}..." if len(payload) > 240 else f"core.plan: {payload}"]
    if not isinstance(data, dict):
        return [f"core.plan: {data}"]

    lines: list[str] = []
    platform = str(data.get("platform", "unknown"))
    raw_device = data.get("device")
    device = [str(d) for d in raw_device if str(d) != platform] if isinstance(raw_device, list) else []
    dev_part = f" ({', '.join(device)})" if device else ""
    states = data.get("states")
    state_part = f" | states={', '.join(str(k) for k in states)}" if isinstance(states, dict) and states else ""
    lines.append(f"Execution plan: platform={platform}{dev_part}{state_part}")

    cg = data.get("cuda_graph")
    has_graphs = False
    if isinstance(cg, dict):
        mode = str(cg.get("mode", "?"))
        raw_buckets = cg.get("buckets")
        buckets = [int(b) for b in raw_buckets if isinstance(b, int)] if isinstance(raw_buckets, list) else []
        reason = str(cg.get("reason") or "")
        if buckets:
            has_graphs = True
            lo, hi = min(buckets), max(buckets)
            span = f"[{lo}..{hi}]" if lo != hi else f"[{lo}]"
            extras: list[str] = []
            spec_tags = [tag for tag in ("verify", "draft") if cg.get(tag)]
            if spec_tags:
                extras.append("+".join(spec_tags))
            kept = cg.get("kept_bytes")
            if isinstance(kept, (int, float)) and kept > 0:
                extras.append(f"kept {_format_bytes(kept)}")
            secs = cg.get("seconds")
            if isinstance(secs, dict) and secs:
                total_s = sum(float(v) for v in secs.values() if isinstance(v, (int, float)))
                extras.append(f"{total_s:.1f}s")
            elif isinstance(secs, (int, float)):
                extras.append(f"{secs:.1f}s")
            extra_part = f" ({', '.join(extras)})" if extras else ""
            lines.append(f"CUDA Graph: captured {len(buckets)} bucket(s) {span}{extra_part}")
        else:
            reason_part = f", reason={reason}" if reason else ""
            lines.append(f"CUDA Graph: off (mode={mode}{reason_part})")

    phase = "graph" if has_graphs and isinstance(data.get("graph"), dict) else "decode"
    phase_map = data.get(phase)
    if isinstance(phase_map, dict) and phase_map:
        parts: list[str] = []
        for svc, chosen in sorted(phase_map.items()):
            if not isinstance(chosen, dict) or not chosen:
                continue
            short_svc = str(svc).removeprefix("layers.").removesuffix("@1")
            ops = {str(k): str(v) for k, v in chosen.items() if v}
            if not ops:
                continue
            if "backend" in ops and len(ops) == 1:
                parts.append(f"{short_svc}={ops['backend']}")
            else:
                non_backend = [f"{k}={v}" for k, v in sorted(ops.items()) if k != "backend"]
                summary = ", ".join(non_backend) if non_backend else ops.get("backend", "")
                if summary:
                    parts.append(f"{short_svc}({summary})")
        if parts:
            joined = "; ".join(parts)
            if len(joined) > 260:
                joined = joined[:257] + "..."
            lines.append(f"Backends ({phase}): {joined}")
    return lines


def _format_control_diagnostics(result: Any, *, max_items: int = 20) -> list[str]:
    """Extract concise human-readable diagnostics from ``control/control.json``'s ``result``."""
    raw_diags: list[Any] = []
    if isinstance(result, list):
        raw_diags = result
    elif isinstance(result, dict):
        diags = result.get("diagnostics")
        if isinstance(diags, list):
            raw_diags = diags

    out: list[str] = []
    seen: set[str] = set()
    for item in raw_diags:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "")
        comp = str(item.get("component") or "")
        phase = str(item.get("phase") or "")
        subj = str(item.get("subject") or "")
        reason = str(item.get("reason") or "")
        hint = str(item.get("hint") or "")
        loc = "/".join(p for p in (comp, phase) if p)
        head_parts = [p for p in (f"[{code}]" if code else "", loc, f"({subj})" if subj else "") if p]
        head = " ".join(head_parts)
        line = f"  - {head}: {reason}" if head else f"  - {reason}"
        if line in seen:
            continue
        seen.add(line)
        if len(seen) > max_items:
            continue
        out.append(line)
        if hint:
            out.append(f"      hint: {hint}")
    extra = len(seen) - max_items
    if extra > 0:
        out.append(f"  ... (+{extra} more diagnostic(s) in control/control.json)")
    return out


def _read_control_json(control: Path, proc: subprocess.Popen[bytes]) -> dict[str, Any]:
    """Read ``control.json``, briefly retrying if the control plane is mid-write."""
    for attempt in range(10):
        try:
            data = json.loads(control.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            if attempt == 9 or proc.poll() is not None:
                raise
        time.sleep(0.1)
    raise RuntimeError(f"failed to read {control}")


class _StartupProgress:
    """Streams human-readable startup progress from nodeagent process logs to stderr.

    All original structured logs (``<run>/engine.log``, ``control/control.json``, and
    ``snapshots/.run/*/log``) remain untouched on disk.
    """

    def __init__(
        self,
        run: Path,
        engine_log: Path,
        *,
        engine_log_offset: int,
        started: float,
        stream: TextIO | None = None,
        heartbeat_s: float = 15.0,
    ) -> None:
        self._run_root = run / HOST / "snapshots" / ".run"
        self._engine_log = engine_log
        self._started = started
        self._stream: TextIO = stream if stream is not None else sys.stderr
        self._heartbeat_s = heartbeat_s
        self._seen_procs: set[str] = set()
        self._offsets: dict[Path, int] = {engine_log: engine_log_offset}
        self._partials: dict[Path, str] = {}
        self._last_output = started

    def _elapsed(self) -> float:
        return max(0.0, time.monotonic() - self._started)

    def _write(self, line: str) -> None:
        print(line, file=self._stream, flush=True)
        self._last_output = time.monotonic()

    def print_banner(self, args: argparse.Namespace, recipe: types.ModuleType, url: str, run: Path) -> None:
        served = args.served_model_name or recipe.SERVED_NAME
        model_path = Path(args.model).resolve()
        weights_desc = "dummy" if args.dummy else "real"
        if args.layers:
            weights_desc += f", layers={args.layers}"
        if args.device == "cuda":
            gpus = ",".join(str(g) for g in args.rank_gpus)
            dev_desc = f"cuda (gpu={gpus}, ranks={len(args.rank_gpus)})"
            cg_desc = args.cuda_graph
        else:
            dev_desc = f"{args.device} (ranks={len(args.rank_gpus)})"
            cg_desc = "off"
        hicache_desc = f"{args.hicache_size:g}GiB" if args.hicache_size > 0 else "off"
        radix_desc = "off" if args.disable_radix_cache else "on"
        overlap_desc = "on" if args.overlap else "off"
        spec_part = f" | spec={args.speculative_algorithm}" if args.speculative_algorithm else ""
        self._write(
            "\n".join(
                [
                    "[RSInfer] Starting engine",
                    f"  model:      {served} ({model_path})",
                    f"  recipe:     {recipe.NAME} | weights: {weights_desc} | device: {dev_desc}",
                    f"  workspace:  {args.source.resolve()}",
                    f"  runtime:    cuda_graph={cg_desc} | hicache={hicache_desc} | radix_cache={radix_desc} | overlap={overlap_desc}{spec_part}",
                    f"  endpoint:   {url} (run: {run})",
                    f"  raw logs:   {self._engine_log}",
                ]
            )
        )

    def _read_new_lines(self, path: Path, *, final: bool = False) -> list[str]:
        if not path.is_file():
            return []
        offset = self._offsets.get(path, 0)
        try:
            with path.open("rb") as fh:
                fh.seek(offset)
                chunk = fh.read()
                self._offsets[path] = fh.tell()
        except OSError:
            return []
        text = self._partials.pop(path, "") + chunk.decode("utf-8", errors="replace")
        if not text:
            return []
        raw_lines = text.splitlines(keepends=True)
        out: list[str] = []
        for entry in raw_lines:
            if entry.endswith(("\n", "\r")):
                out.append(entry.rstrip("\r\n"))
            elif final:
                out.append(entry)
            else:
                self._partials[path] = entry
        return out

    def _emit_proc_line(self, label: str, raw: str) -> None:
        stripped = raw.strip()
        if not stripped:
            return
        prefix = f"[RSInfer +{self._elapsed():.1f}s] [{label}]"
        if stripped.startswith("core.plan: "):
            for formatted in _format_core_plan_line(stripped[len("core.plan: ") :]):
                self._write(f"{prefix} {formatted}")
            return
        if len(stripped) > 400 and stripped.startswith("{") and stripped.endswith("}"):
            self._write(f"{prefix} (JSON payload, {len(stripped)} bytes; see {self._run_root})")
            return
        self._write(f"{prefix} {raw.rstrip()}")

    def poll(self, *, final: bool = False) -> None:
        if self._run_root.is_dir():
            try:
                dirs = sorted(p for p in self._run_root.iterdir() if p.is_dir())
            except OSError:
                dirs = []
            new_labels: list[str] = []
            for pdir in dirs:
                if pdir.name not in self._seen_procs:
                    self._seen_procs.add(pdir.name)
                    new_labels.append(_proc_label(pdir.name))
            if new_labels:
                self._write(f"[RSInfer +{self._elapsed():.1f}s] Spawned {', '.join(new_labels)}")
            for pdir in dirs:
                label = _proc_label(pdir.name)
                for line in self._read_new_lines(pdir / "log", final=final):
                    self._emit_proc_line(label, line)

        for line in self._read_new_lines(self._engine_log, final=final):
            stripped = line.strip()
            if not stripped or stripped.startswith('{"control":'):
                continue
            self._write(f"[RSInfer +{self._elapsed():.1f}s] [control] {line.rstrip()}")

        if not final and (time.monotonic() - self._last_output) >= self._heartbeat_s:
            self._write(
                f"[RSInfer +{self._elapsed():.1f}s] Waiting for engine initialization "
                "(compiling kernels / loading weights / capturing graphs)..."
            )


def cmd_serve(args: argparse.Namespace) -> int:
    args.model = args.model or args.model_option
    if not args.model:
        raise SystemExit("serve: give the model directory (rsinfer serve <model dir>)")
    run = args.run.resolve()
    running, procs = engine_processes(run)
    if running is not None:
        raise SystemExit(f"an engine already runs in {run} (process {running}): rsinfer stop --run {args.run}")
    if procs:  # its control plane is gone, not what it started: a worker left behind keeps its GPU memory
        raise SystemExit(f"processes {procs} of an earlier engine in {run} are still running: stop them first with "
                         f"rsinfer stop --run {args.run}")
    topo, config, tunables, recipe = plan(args)
    command = serve_command(args, topo, config, tunables)
    if args.dry_run:
        print(" ".join(f"'{a}'" if " " in a or "{" in a else a for a in command))
        return 0
    _cleanup_stale_run_dirs(run)
    control = run / "control" / "control.json"
    control.unlink(missing_ok=True)
    url = f"http://{reachable(args.host)}:{args.port}"
    engine_log = run / "engine.log"
    engine_log_offset = engine_log.stat().st_size if engine_log.is_file() else 0
    started_mono = time.monotonic()
    progress = _StartupProgress(run, engine_log, engine_log_offset=engine_log_offset, started=started_mono)
    progress.print_banner(args, recipe, url, run)

    with open(engine_log, "ab") as log:
        if args.detach:
            proc = subprocess.Popen(command, env=env(args.source), start_new_session=True, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=log)
        else:
            proc = subprocess.Popen(command, env=env(args.source), start_new_session=True,
                                    preexec_fn=_stop_with_parent, stdout=log, stderr=log)
            signal.signal(signal.SIGINT, lambda *_: proc.send_signal(signal.SIGTERM))
            signal.signal(signal.SIGTERM, lambda *_: proc.send_signal(signal.SIGTERM))
    served_name = args.served_model_name or recipe.SERVED_NAME
    record = {"pid": proc.pid, "url": url, "model": str(Path(args.model).resolve()), "recipe": recipe.NAME,
              "served_model_name": served_name, "source": str(args.source.resolve()),
              "detached": bool(args.detach), "started": time.time()}
    (run / ENGINE_FILE).write_text(json.dumps(record, indent=1))
    while proc.poll() is None and not control.exists():
        progress.poll()
        time.sleep(0.25)
    if control.exists():
        progress.poll(final=True)
        ready = _read_control_json(control, proc)
        result = ready.get("result")
        ok = isinstance(result, dict) and result.get("status") == "committed"
        (run / ENGINE_FILE).write_text(json.dumps({**record, "control": ready["control"]}, indent=1))
        elapsed = max(0.0, time.monotonic() - started_mono)
        if ok and isinstance(result, dict):
            ident = str(result.get("new_identity") or "")
            short_id = ident.removeprefix("sha256:")[:12]
            id_suffix = f" (identity {short_id})" if short_id else ""
            print(f"[RSInfer +{elapsed:.1f}s] Engine ready! Serving {served_name} at {url}{id_suffix}",
                  file=sys.stderr, flush=True)
        else:
            status = result.get("status") if isinstance(result, dict) else "failed"
            print(f"[RSInfer +{elapsed:.1f}s] Startup failed (status={status}):", file=sys.stderr, flush=True)
            for diag_line in _format_control_diagnostics(result):
                print(diag_line, file=sys.stderr, flush=True)
        print(f"engine {'up' if ok else 'failed'}: {url} (control {ready['control']})", file=sys.stderr, flush=True)
        if args.detach:
            print(f"logs in {engine_log}; stop it with: {prog()} stop --run {args.run}", file=sys.stderr, flush=True)
            return 0 if ok else 1
        tail = "; press Ctrl-C to stop" if ok else ""
        print(f"logs in {engine_log}{tail}", file=sys.stderr, flush=True)
    else:
        progress.poll(final=True)
        print(f"the engine exited with {proc.returncode} before it came up: see {engine_log}",
              file=sys.stderr, flush=True)
        if args.detach:
            return 1
    return proc.wait()


def prog() -> str:
    return "python deploy/rsinfer.py"


# ------------------------------------------------------------------ stop, status


def cmd_stop(args: argparse.Namespace) -> int:
    """SIGTERM to the control plane, which stops what it started (without it, to every process
    that is left: nobody stops them for one another); once ``--timeout`` passed, SIGKILL to
    whatever of the engine is left (a process left behind keeps its GPU memory)."""
    run = args.run.resolve()
    control, procs = engine_processes(run)
    if not procs:
        print(f"no engine runs in {run}", file=sys.stderr)
        return 0
    for pid in [control] if control is not None else procs:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        _, procs = engine_processes(run)
        if not procs:
            print(f"stopped the engine in {run}", file=sys.stderr)
            return 0
        time.sleep(0.3)
    for pid in procs:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    print(f"the engine in {run} did not stop within {args.timeout} s: killed processes {procs}", file=sys.stderr)
    return 1


def _health(url: str) -> str:
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as r:
            return "ok" if r.status == 200 else f"HTTP {r.status}"
    except (urllib.error.URLError, OSError) as e:
        return f"no answer ({e})"


def cmd_status(args: argparse.Namespace) -> int:
    import msgspec
    import zmq.asyncio

    from core.common.result import Failed
    from core.control.client import ControlClient

    run = args.run.resolve()
    control, procs = engine_processes(run)
    record = engine_record(run)
    out: dict[str, Any] = {"run": str(run), "running": control is not None, "pid": control, "processes": len(procs)}
    if control is None:
        print(json.dumps(out, indent=2))
        return 1
    out |= {k: record[k] for k in ("url", "control", "model", "served_model_name", "source") if k in record}
    if "url" in record:
        out["health"] = _health(record["url"])
    if "control" in record:
        async def ask() -> Any:
            zctx = zmq.asyncio.Context()
            client = ControlClient(zctx, record["control"], timeout_s=10.0)
            try:
                return await client.status()
            finally:
                client.close()
                zctx.destroy(linger=0)

        reply = asyncio.run(ask())
        if isinstance(reply, Failed):
            out["control_status"] = msgspec.to_builtins(reply.diagnostics)
        else:
            s = reply.value
            out |= {"identity": str(s.identity), "busy": s.busy, "queued": s.queued,
                    "recovery_required": s.recovery_required,
                    "procs": {str(p.proc): p.state for p in s.procs}}
            if args.json:
                out["control_status"] = msgspec.to_builtins(s)
    print(json.dumps(out, indent=2, default=str))
    return 0


# ------------------------------------------------------------------ control, sleep, wake


def control_argv(args: argparse.Namespace) -> list[str]:
    return ["--control", args.control or control_address(args.run.resolve())]


def running_topology(run: Path) -> dict[str, Any] | None:
    """The topology the engine in ``run`` runs under now: the ``plan.topology`` of the last committed
    change that carried one (the control plane's event log, including changes applied through
    ``core.control.client`` directly), else ``topology.json``."""
    import sqlite3

    db = run / "control" / "events.sqlite"
    if db.is_file():
        with sqlite3.connect(db) as conn:
            for (raw,) in conn.execute("SELECT plan_json FROM changes WHERE status = 'committed' "
                                       "AND plan_json IS NOT NULL ORDER BY id DESC"):
                topology = json.loads(raw).get("topology")
                if topology is not None:
                    return dict(topology)
    current = run / "topology.json"
    return json.loads(current.read_text()) if current.is_file() else None


def changed_topology(run: Path, rest: list[str]) -> tuple[Path | None, Path | None, bool]:
    """For ``check`` or ``apply``: a temporary topology file to add (when ``--source`` changes the
    worker's units), the topology file the change carries (explicit ``--topology`` or that one), and
    whether the change commits (an ``apply`` that is no dry run). ``serve`` lists the worker's units
    in the topology, and the control plane takes a role's listed units as they are: a unit added to
    the workspace would not load, and one removed would be missed. So the list is worked out again
    from the workspace over ``running_topology(run)``."""
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--source", type=Path)
    options.add_argument("--topology", type=Path)
    options.add_argument("--dry-run", action="store_true")
    given = options.parse_known_args(rest[1:])[0] if rest[:1] in (["check"], ["apply"]) else None
    if given is None:
        return None, None, False
    commits = rest[0] == "apply" and not given.dry_run
    if given.topology is not None:
        return None, given.topology.resolve(), commits
    recipe_name = engine_record(run).get("recipe")
    recipe = next((r.module for r in _installed_recipes(given.source) if r.module.NAME == recipe_name), None)
    if recipe is None:
        recipe = next((r.module for r in _installed_recipes() if r.module.NAME == recipe_name), None)
    topology = running_topology(run) if recipe is not None and given.source is not None else None
    if topology is None or recipe is None or given.source is None or not (given.source / "engine").is_dir():
        return None, None, False
    workers = [r for r in topology["roles"] if r["name"] == "worker"]
    units = worker_units(given.source, recipe)
    if not workers or not workers[0]["units"] or units == workers[0]["units"]:
        return None, None, False
    workers[0]["units"] = units
    changed = run / "topology.changed.json"
    changed.write_text(json.dumps(topology))
    return changed, changed, commits


def cmd_control(args: argparse.Namespace) -> int:
    from core.control.client import main as client

    rest = list(args.rest)
    if rest and rest[0] == "--":
        rest = rest[1:]
    run = args.run.resolve()
    # An engine named by its address alone has no run directory to tell its topology by.
    added, carried, commits = (None, None, False) if args.control else changed_topology(run, rest)
    try:
        code = client([*control_argv(args), *rest, *(["--topology", str(added)] if added else [])])
        if carried is not None and commits and code == 0 and run.is_dir():
            target = run / "topology.json"
            if carried != target:  # committed: keep the run directory's topology.json in sync
                shutil.copyfile(carried, target)
        return code
    finally:
        if added is not None:
            added.unlink(missing_ok=True)


def cmd_sleep(args: argparse.Namespace, asleep: bool) -> int:
    """``holder.sleep``: the worker gives back its weights, state pools and decode graphs (a
    change: the engine must be empty, or ``--wait-empty`` / ``--force``); waking loads the weights
    from the checkpoint again."""
    from core.control.client import main as client

    busy = ["--force"] if getattr(args, "force", False) else \
        ["--wait-empty", str(args.wait_empty)] if getattr(args, "wait_empty", None) is not None else []
    return client([*control_argv(args), "apply", "--config", json.dumps({"holder.sleep": asleep}),
                   "--intent", "sleep" if asleep else "wake", *busy])


# ------------------------------------------------------------------ chat, complete


def _target(args: argparse.Namespace) -> tuple[str, str]:
    record = engine_record(args.run.resolve()) if args.url is None else {}
    url = args.url or record.get("url") or "http://127.0.0.1:8000"
    name = args.model_name or record.get("served_model_name")
    if not name:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=10) as r:
                name = json.loads(r.read())["data"][0]["id"]
        except (urllib.error.URLError, OSError, KeyError, IndexError):
            installed = _installed_recipes()
            name = installed[0].module.SERVED_NAME if installed else "default"
    return url.rstrip("/"), str(name)


def cmd_chat(args: argparse.Namespace, completion: bool) -> int:
    """One request, its answer streamed to stdout (server-sent events)."""
    url, name = _target(args)
    if completion:
        path, body = "/v1/completions", {"prompt": args.prompt}
    else:
        path, body = "/v1/chat/completions", {"messages": [{"role": "user", "content": args.prompt}]}
    body |= {"model": name, "max_tokens": args.max_tokens, "temperature": args.temperature, "stream": True}
    request = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        response = urllib.request.urlopen(request, timeout=args.timeout)
    except urllib.error.HTTPError as e:
        print(f"error: HTTP {e.code}: {e.read().decode()}", file=sys.stderr)
        return 1
    with response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[len("data: "):])
            if "error" in event:
                print(f"\nerror: {event['error']}", file=sys.stderr)
                return 1
            choice = event["choices"][0]
            text = choice.get("text") if completion else (choice.get("delta") or {}).get("content")
            print(text or "", end="", flush=True)
            if choice.get("finish_reason"):
                print(f"\n[{choice['finish_reason']}]", file=sys.stderr)
    return 0


def cmd_checkpoint(args: argparse.Namespace) -> int:
    ws: Path | None = getattr(args, "workspace", None)
    if ws is not None:
        ws_resolved = ws.resolve()
        if not ws_resolved.is_dir() or not (ws_resolved / "engine" / "framework.toml").is_file():
            raise SystemExit(
                f"workspace {ws_resolved} does not exist or is not initialized: "
                f"run `rsinfer pkg install <model-pkg> -w {ws}` first"
            )
        ws = ws_resolved
    _add_package_units_to_sys_path(ws if ws is not None else REPO)
    return recipe_for(read_config(args.config.resolve()), workspace=ws).module.checkpoint(args)


# ------------------------------------------------------------------ the command line


def _run_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run", type=Path, default=DEFAULT_RUN, help=f"the engine's run directory (default {DEFAULT_RUN})")


def _serve_options(s: argparse.ArgumentParser, *, workspace: Path | None = None) -> None:
    s.add_argument("model", nargs="?", help="Hugging Face model directory (config.json, tokenizer, *.safetensors)")
    s.add_argument("--model", dest="model_option", help=argparse.SUPPRESS)
    m = s.add_argument_group("model")
    m.add_argument("--weights", type=Path, help="directory of *.safetensors (default: the model directory)")
    m.add_argument("--dummy", action="store_true", help="dummy weights")
    m.add_argument("--tokenizer", type=Path, help="tokenizer directory (default: the model directory)")
    m.add_argument("--layers", type=int, default=0, help="keep only the first N decoder layers")
    m.add_argument("--dtype", choices=("bf16", "f32"), default="bf16")
    m.add_argument("--served-model-name", "--name", dest="served_model_name",
                   help="the model name the frontend answers with (default: the recipe's)")
    for entry in _installed_recipes(workspace):
        entry.module.add_arguments(s.add_argument_group(f"{entry.module.NAME} models"))
    d = s.add_argument_group("device and memory")
    d.add_argument("--device", choices=("cuda", "cpu", "npu"), default="cuda")
    d.add_argument("--gpu", type=int, help="the worker's CUDA device, by physical index (default: the first of "
                   "CUDA_VISIBLE_DEVICES, else 0)")
    d.add_argument("--gpus", help="several workers, one on each of these CUDA devices (physical indices separated by "
                   "commas): each serves requests of its own (data parallel), and model families that shard weights "
                   "across ranks do so per their recipe")
    d.add_argument("--ranks", type=int, default=1, help="that many workers on one device (--gpu, or the CPU): for "
                   "trying several ranks where there is one card")
    d.add_argument("--mem-fraction", type=float, default=0.85, help="device share of weights and states "
                   "(holder.mem_fraction; SGLang's --mem-fraction-static)")
    d.add_argument("--page-size", type=int, default=0,
                   help="tokens per paged KV item (default: the model recipe's PAGE_SIZE, else 16)")
    d.add_argument("--kv-dtype", default=None,
                   help="state.kv.dtype when supported by the workspace's KV store (default: auto if declared)")
    d.add_argument("--max-slots", type=int, default=0, help="explicit slot pool size (0: by holder.state_ratio)")
    d.add_argument("--cpu-bytes", type=int, default=1 << 30, help="state memory on a CPU device")
    d.add_argument("--cuda-graph", choices=("auto", "off", "required"), default="off",
                   help="decode graphs (plan.cuda_graph); auto and required run the worker on cuda_graph")
    d.add_argument("--graph-buckets", type=int, nargs="*", default=[],
                   help="rows of each decode graph (default: bucket schedule up to min(--max-rows, 64); powers of "
                        "two up to 8 for fixed-extent capture kernels)")
    d.add_argument("--graph-memory-bytes", type=int, default=1 << 30, help="device memory the graphs may keep")
    sched = s.add_argument_group("scheduling")
    sched.add_argument("--max-rows", type=int, default=64, help="running requests at most")
    sched.add_argument("--max-context", type=int, default=4096, help="tokens of one request, prompt and output")
    sched.add_argument("--token-budget", type=int, default=2048, help="prompt tokens per step")
    sched.add_argument("--overlap", action="store_true", help="one step of overlap (sched.overlap)")
    sched.add_argument("--disable-radix-cache", action="store_true",
                       help="no prefix cache (alloc.radix_cache = false), as SGLang's flag")
    tiers = s.add_argument_group("hierarchical prefix cache (doc/specs/2026-11-27-hicache.md; SGLang's HiCache flags)")
    tiers.add_argument("--hicache-size", type=float, default=0.0,
                       help="GiB of host memory per worker under the GPU prefix cache (hicache.capacity_bytes); 0 off")
    tiers.add_argument("--hicache-storage-backend", choices=["mooncake"],
                       help="the shared tier below host memory (hicache.storage)")
    tiers.add_argument("--hicache-mooncake-master", default="", help="host:port of mooncake_master")
    spec = s.add_argument_group("speculative decoding")
    spec.add_argument("--speculative-algorithm", default="",
                      help="speculative decoding algorithm (spec.algorithm, e.g. eagle/nextn or a model-specific plugin); off without it")
    spec.add_argument("--speculative-num-steps", type=int, default=3)
    spec.add_argument("--speculative-eagle-topk", type=int, default=1, help="only 1, a chain")
    spec.add_argument("--speculative-num-draft-tokens", type=int, default=4)
    e = s.add_argument_group("engine")
    e.add_argument("--host", "--bind", dest="host", default="127.0.0.1",
                   help="address the frontend (HTTP) listens on, e.g. 0.0.0.0 for every interface")
    e.add_argument("--control-host", default="127.0.0.1",
                   help="address the control plane and the node agent listen on; whoever reaches it can change the "
                        "engine's code (default: this machine only)")
    e.add_argument("--port", type=int, default=8000)
    _run_option(s)
    e.add_argument("--workspace", "-w", type=Path, default=None,
                   help="installed RSInfer package workspace (created by `rsinfer pkg install`)")
    e.add_argument("--source", type=Path, default=REPO, help="workspace whose engine/ the engine starts from "
                   "(default: this repo); change it and apply it with control apply --source, without a restart")
    e.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="any other config key (a JSON value, or a string); may repeat")
    e.add_argument("--proc-tunables", type=json.loads, default={}, metavar="JSON",
                   help="process host.*, ipc.* and change.* tunables, e.g. {\"ipc.shm_capacity\":16777216}")
    e.add_argument("--timeout", type=int, default=3600, help="seconds for start-up and for a response; "
                   "above 3600, also for a change's execution (a wake reads the weights again)")
    e.add_argument("--detach", action="store_true", help="run in the background: return once the engine is up")
    e.add_argument("--dry-run", action="store_true", help="write topology.json and config.json, print the "
                   "command, start nothing")


def _engine_target(p: argparse.ArgumentParser) -> None:
    _run_option(p)
    p.add_argument("--control", help="the control address (default: the run directory's engine's)")


def _extract_workspace_from_argv(argv: list[str]) -> Path | None:
    """Pre-scan argv for ``--workspace`` / ``-w`` / ``--source`` so model recipes load before full parsing."""
    if argv and argv[0] == "pkg":
        return None
    for flag in ("--workspace", "-w", "--source"):
        for i, tok in enumerate(argv):
            p: Path | None = None
            if tok == flag and i + 1 < len(argv):
                p = Path(argv[i + 1])
            elif tok.startswith(f"{flag}="):
                p = Path(tok.split("=", 1)[1])
            if p is not None:
                try:
                    if read_lockfile(p) is not None:
                        return p
                except WorkspaceError:
                    return None
    return None


def parser(*, workspace: Path | None = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rsinfer", description="Run this engine on one machine, and change it while "
                                 "it runs. Every command finds its engine through a run directory (--run).")
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")
    _serve_options(sub.add_parser("serve", help="start an engine for a model"), workspace=workspace)
    st = sub.add_parser("status", help="whether the run directory's engine runs, and how it is")
    _run_option(st)
    st.add_argument("--json", action="store_true", help="also the control plane's whole status")
    stop = sub.add_parser("stop", help="stop the run directory's engine")
    _run_option(stop)
    stop.add_argument("--timeout", type=float, default=60.0, help="seconds before what is left is killed")
    for name, text in (("sleep", "give the device memory back (holder.sleep); requests are refused"),
                       ("wake", "load the weights again and serve")):
        p = sub.add_parser(name, help=text)
        _engine_target(p)
        if name == "sleep":
            busy = p.add_mutually_exclusive_group()
            busy.add_argument("--wait-empty", type=float, nargs="?", const=3600.0, default=None, metavar="SECONDS")
            busy.add_argument("--force", action="store_true")
    c = sub.add_parser("control", help="the control client: check, apply, status, introspect, logs",
                       description="Arguments after the command go to python -m core.control.client; "
                                   "e.g. control apply --source . --dry-run")
    _engine_target(c)
    c.add_argument("rest", nargs=argparse.REMAINDER, metavar="COMMAND ...")
    for name in ("chat", "complete"):
        p = sub.add_parser(name, help="send one request and stream the answer" +
                           (" (/v1/completions)" if name == "complete" else " (/v1/chat/completions)"))
        p.add_argument("prompt")
        _run_option(p)
        p.add_argument("--url", help="the frontend (default: the run directory's engine's)")
        p.add_argument("--model-name", help="the model the request names (default: what the engine serves)")
        p.add_argument("--max-tokens", type=int, default=128)
        p.add_argument("--temperature", type=float, default=0.0)
        p.add_argument("--timeout", type=int, default=3600)
    k = sub.add_parser("checkpoint", help="random weights in a model's checkpoint layout, for tests")
    k.add_argument("--workspace", "-w", type=Path, default=None,
                   help="installed RSInfer package workspace supplying the model recipe")
    k.add_argument("--config", required=True, type=Path, help="directory with the config.json to follow")
    k.add_argument("--layers", type=int, default=0)
    k.add_argument("--out", required=True, type=Path)
    k.add_argument("--tokenizer", type=Path, help="copy the tokenizer files from here (default: --config)")
    k.add_argument("--dtype", choices=("bf16", "f32"), default="bf16")
    k.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="where to initialize")
    k.add_argument("--seed", type=int, default=0)
    roofline.options(sub.add_parser("roofline", help="generate an offline NPU operator roofline report"))
    register_pkg_subparser(sub, REPO)
    return ap


def _hoist(argv: list[str]) -> list[str]:
    """``control apply --source . --run X``: the engine options may come after the client's
    command too; move them before it, where argparse looks for them."""
    if not argv or argv[0] != "control":
        return argv
    head, rest = ["control"], argv[1:]
    out: list[str] = []
    i = 0
    while i < len(rest):
        if rest[i] in ("--run", "--control") and i + 1 < len(rest):
            head += rest[i:i + 2]
            i += 2
        else:
            out.append(rest[i])
            i += 1
    return [*head, *out]


def main(argv: list[str]) -> int:
    hoisted = _hoist(argv)
    ws = _extract_workspace_from_argv(hoisted)
    args = parser(workspace=ws).parse_args(hoisted)
    match args.command:
        case "serve":
            return cmd_serve(args)
        case "stop":
            return cmd_stop(args)
        case "status":
            return cmd_status(args)
        case "control":
            return cmd_control(args)
        case "sleep" | "wake":
            return cmd_sleep(args, args.command == "sleep")
        case "chat" | "complete":
            return cmd_chat(args, args.command == "complete")
        case "roofline":
            return roofline.run(args)
        case "checkpoint":
            return cmd_checkpoint(args)
        case "pkg":
            return int(args.func(args))
        case _:
            raise AssertionError(args.command)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
