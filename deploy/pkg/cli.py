"""CLI subcommands for ``python deploy/rsinfer.py pkg ...``."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import PACKAGE_FILE
from .adapt import cli_prefix, create_adapt_scaffold, profile_cli_flags
from .env import TargetProfile, check_compat, merge_profile, probe_environment
from .manifest import PackageManifest, discover_variants, load_package, search_packages
from .registry import (
    RegistryError,
    configured_registries,
    default_publish_registry,
    fetch_remote_variants,
    is_http_registry,
    materialize_artifact_url,
    materialize_package,
    publish_package,
    read_user_config,
    user_config_path,
    write_user_config,
    yank_package,
)
from .registry_server import RegistryServer
from .resolver import resolve_packages
from .static_registry import build_static_registry
from .verify import VerifyReport, verify_workspace
from .versioning import parse_requirement
from .workspace import (
    Lockfile,
    MaterializeMode,
    WorkspaceError,
    assemble_workspace,
    init_workspace,
    locked_package_manifests,
    lockfile_dict,
    read_lockfile,
    read_lockfile_path,
    validate_workspace_path,
    workspace_lock,
)


class _CandidateVerifyFailed(Exception):
    def __init__(self, report: VerifyReport) -> None:
        super().__init__("candidate workspace verification failed")
        self.report = report


def _add_profile_flags(parser: argparse.ArgumentParser, *, allow_reprobe: bool = False) -> None:
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None, help="Target device override (default: probe or inherit)")
    parser.add_argument("--arch", default=None, help="Target GPU SM arch override, e.g. sm90, sm100, sm103")
    parser.add_argument("--cuda", default=None, help="Target CUDA version override, e.g. 12.8, 13.2")
    parser.add_argument("--with-runtime", action="append", default=[],
                        help="Pretend runtime package is available (e.g. triton, flashinfer, tilelang, deep_gemm)")
    parser.add_argument("--without-runtime", action="append", default=[],
                        help="Exclude runtime package from target profile")
    parser.add_argument("--no-probe-runtimes", action="store_true",
                        help="Do not auto-probe installed Python runtimes (only use --with-runtime)")
    if allow_reprobe:
        parser.add_argument("--reprobe", action="store_true",
                            help="Re-probe the current host instead of inheriting the workspace lockfile profile")
    parser.add_argument("--registry", type=str, action="append", default=[],
                        help="Additional package registry directory or HTTP URL (repeatable; takes priority over built-in packages/)")
    parser.add_argument("--no-builtin", action="store_true",
                        help="Ignore built-in <repo>/packages/ directory and resolve only from explicit/configured registries")
    parser.add_argument("--offline", action="store_true",
                        help="Use only locally cached remote registry indexes and artifacts (no network requests)")


def _effective_profile(args: argparse.Namespace, lock_prev: Lockfile | None = None) -> TargetProfile:
    """Resolve target profile: field-wise inherit from ``lock_prev`` unless ``--reprobe`` is given."""
    reprobe = bool(getattr(args, "reprobe", False))
    if lock_prev is not None and not reprobe:
        return merge_profile(
            lock_prev.profile,
            device=args.device,
            arch=args.arch,
            cuda=args.cuda,
            with_runtimes=args.with_runtime,
            without_runtimes=args.without_runtime,
            clear_runtimes=bool(args.no_probe_runtimes),
        )
    return probe_environment(
        device=args.device,
        arch=args.arch,
        cuda=args.cuda,
        with_runtimes=args.with_runtime,
        without_runtimes=args.without_runtime,
        detect_runtimes=not args.no_probe_runtimes,
    )


def _split_package_specs(raw_specs: Sequence[str]) -> tuple[list[str], list[PackageManifest]]:
    """Separate direct local package paths (containing ``package.toml``) from named specs."""
    names: list[str] = []
    direct_pkgs: list[PackageManifest] = []
    for raw in raw_specs:
        candidate = Path(raw)
        if candidate.is_file() and candidate.name == PACKAGE_FILE:
            pkg = load_package(candidate)
            direct_pkgs.append(pkg)
            names.append(pkg.name)
        elif candidate.is_dir() and (candidate / PACKAGE_FILE).is_file():
            pkg = load_package(candidate)
            direct_pkgs.append(pkg)
            names.append(pkg.name)
        else:
            names.append(raw)
    return names, direct_pkgs


def _registry_variants(
    repo_root: Path,
    args: argparse.Namespace,
    *,
    workspace: Path | None = None,
    direct_pkgs: Sequence[PackageManifest] = (),
) -> dict[str, tuple[PackageManifest, ...]]:
    """Build multi-variant registry in priority order:

    1. Direct local package paths passed on the command line (exclusively pinned for those package names
       so an incompatible local build fails loudly instead of silently falling back to a built-in copy)
    2. Explicit ``--registry`` directories or HTTP registry URLs
    3. Already-locked packages in ``workspace`` (preserves adapted/self-contained copy builds)
    4. Configured registries (``RSINFER_REGISTRY`` / ``~/.config/rsinfer/config.toml``) and ``RSINFER_PKG_PATH``
    5. Built-in ``<repo_root>/packages`` (unless ``--no-builtin``)
    """
    grouped: dict[str, list[PackageManifest]] = {}
    seen_keys: dict[str, set[str]] = {}
    direct_names: set[str] = set()
    offline = bool(getattr(args, "offline", False))
    no_builtin = bool(getattr(args, "no_builtin", False))

    def _dedup_key(pkg: PackageManifest) -> str:
        if pkg.remote is not None:
            return f"remote:{pkg.remote.registry_url}:{pkg.remote.sha256}:{pkg.remote.variant_key}"
        return f"local:{pkg.root.resolve()}"

    def _add(pkg: PackageManifest, *, allow_direct: bool = False) -> None:
        if not allow_direct and pkg.name in direct_names:
            return
        k = _dedup_key(pkg)
        if k in seen_keys.get(pkg.name, ()):
            return
        seen_keys.setdefault(pkg.name, set()).add(k)
        grouped.setdefault(pkg.name, []).append(pkg)

    def _add_source(spec: str | Path, *, required: bool) -> None:
        raw = str(spec).strip()
        if not raw:
            return
        if is_http_registry(raw):
            try:
                remote_map = fetch_remote_variants(raw, offline=offline)
            except RegistryError as exc:
                if required:
                    raise
                print(f"warning: skipping unreachable configured registry {raw}: {exc}", file=sys.stderr)
                return
            for items in remote_map.values():
                for pkg in items:
                    _add(pkg)
        else:
            p = Path(raw).expanduser().resolve()
            for items in discover_variants([p]).values():
                for pkg in items:
                    _add(pkg)

    for pkg in direct_pkgs:
        direct_names.add(pkg.name)
        _add(pkg, allow_direct=True)

    for reg_entry in getattr(args, "registry", ()):
        _add_source(reg_entry, required=True)

    if workspace is not None:
        for pkg in locked_package_manifests(workspace).values():
            _add(pkg)

    for cfg_reg in configured_registries():
        _add_source(cfg_reg, required=False)

    env_roots: list[Path] = []
    env_paths = os.environ.get("RSINFER_PKG_PATH", "")
    if env_paths:
        for item in env_paths.split(os.pathsep):
            if item.strip():
                env_roots.append(Path(item.strip()).resolve())
    fallback_roots = list(env_roots)
    if not no_builtin:
        fallback_roots.append((repo_root / "packages").resolve())
    for items in discover_variants(fallback_roots).values():
        for pkg in items:
            _add(pkg)

    return {name: tuple(items) for name, items in grouped.items()}


def register_pkg_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser], repo_root: Path) -> None:
    """Attach ``pkg`` command tree to ``deploy/rsinfer.py``."""
    p_pkg = sub.add_parser("pkg", help="Manage modular RSInfer model, state, kernel, policy, and feature packages")
    pkg_sub = p_pkg.add_subparsers(dest="pkg_cmd", required=True)

    # init
    p_init = pkg_sub.add_parser("init", help="Initialize a lean workspace with RSInfer core only (zero packages)")
    p_init.add_argument("--workspace", "-w", type=Path, required=True, help="Target workspace directory")
    p_init.add_argument("--mode", choices=("symlink", "copy"), default="symlink")
    p_init.add_argument("--force-overwrite", action="store_true", help="Discard local edits in an existing workspace")
    p_init.add_argument("--json", action="store_true")
    _add_profile_flags(p_init)
    p_init.set_defaults(func=lambda a: cmd_init(a, repo_root))

    # list
    p_list = pkg_sub.add_parser("list", help="List packages (in registry, or installed in --workspace)")
    p_list.add_argument("--workspace", "-w", type=Path, default=None)
    p_list.add_argument("--category", default="")
    p_list.add_argument("--json", action="store_true")
    _add_profile_flags(p_list)
    p_list.set_defaults(func=lambda a: cmd_list(a, repo_root))

    # search
    p_search = pkg_sub.add_parser("search", help="Search packages by keyword, tag, model architecture, or capability")
    p_search.add_argument("query", nargs="?", default="")
    p_search.add_argument("--category", default="")
    p_search.add_argument("--json", action="store_true")
    _add_profile_flags(p_search)
    p_search.set_defaults(func=lambda a: cmd_search(a, repo_root))

    # info
    p_info = pkg_sub.add_parser("info", help="Show detailed manifest and compatibility status for a package")
    p_info.add_argument("package")
    p_info.add_argument("--json", action="store_true")
    _add_profile_flags(p_info)
    p_info.set_defaults(func=lambda a: cmd_info(a, repo_root))

    # resolve
    p_res = pkg_sub.add_parser("resolve", help="Dry-run dependency & capability resolution for target hardware")
    p_res.add_argument("packages", nargs="+")
    p_res.add_argument("--workspace", "-w", type=Path, default=None)
    p_res.add_argument("--no-recommends", action="store_true")
    p_res.add_argument("--allow-multiple-models", action="store_true")
    p_res.add_argument("--pre", action="store_true", help="Allow prerelease/dev versions (e.g. 0.2.0.dev1)")
    p_res.add_argument("--json", action="store_true")
    _add_profile_flags(p_res, allow_reprobe=True)
    p_res.set_defaults(func=lambda a: cmd_resolve(a, repo_root))

    # install
    p_inst = pkg_sub.add_parser("install", help="Resolve, stage, verify (Gate 0-1), and commit into --workspace/engine")
    p_inst.add_argument("packages", nargs="+")
    p_inst.add_argument("--workspace", "-w", type=Path, required=True)
    p_inst.add_argument("--base-workspace", type=Path, default=None,
                        help="Read locked packages, profile, and local edits from this workspace without mutating it")
    p_inst.add_argument("--mode", choices=("symlink", "copy"), default=None,
                        help="Materialize mode (default: inherit existing workspace mode, else symlink)")
    p_inst.add_argument("--no-recommends", action="store_true")
    p_inst.add_argument("--allow-multiple-models", action="store_true")
    p_inst.add_argument("--pre", action="store_true", help="Allow prerelease/dev versions (e.g. 0.2.0.dev1)")
    p_inst.add_argument("--skip-verify", action="store_true")
    p_inst.add_argument("--force-overwrite", action="store_true",
                        help="Overwrite conflicting local workspace edits instead of aborting")
    p_inst.add_argument("--json", action="store_true")
    _add_profile_flags(p_inst, allow_reprobe=True)
    p_inst.set_defaults(func=lambda a: cmd_install(a, repo_root))

    # remove
    p_rm = pkg_sub.add_parser("remove", help="Remove package(s) from --workspace and re-resolve remaining stack")
    p_rm.add_argument("packages", nargs="+")
    p_rm.add_argument("--workspace", "-w", type=Path, required=True)
    p_rm.add_argument("--no-recommends", action="store_true")
    p_rm.add_argument("--pre", action="store_true", help="Allow prerelease/dev versions when re-resolving")
    p_rm.add_argument("--force-overwrite", action="store_true",
                      help="Remove even if files belonging to the removed package were edited locally")
    p_rm.add_argument("--json", action="store_true")
    _add_profile_flags(p_rm, allow_reprobe=True)
    p_rm.set_defaults(func=lambda a: cmd_remove(a, repo_root))

    # sync
    p_sync = pkg_sub.add_parser("sync", help="Reproduce a workspace deterministically from an rsinfer.lock.toml")
    p_sync.add_argument("--lock", type=Path, required=True, help="Path to rsinfer.lock.toml")
    p_sync.add_argument("--workspace", "-w", type=Path, required=True, help="Target workspace directory")
    p_sync.add_argument("--mode", choices=("symlink", "copy"), default=None,
                        help="Materialize mode (default: inherit lockfile mode)")
    p_sync.add_argument("--skip-verify", action="store_true")
    p_sync.add_argument("--force-overwrite", action="store_true")
    p_sync.add_argument("--json", action="store_true")
    _add_profile_flags(p_sync)
    p_sync.set_defaults(func=lambda a: cmd_sync(a, repo_root))

    # publish
    p_pub = pkg_sub.add_parser("publish", help="Pack and publish a package directory to an HTTP Package Registry")
    p_pub.add_argument("package_dir", type=Path, help="Package directory containing package.toml")
    p_pub.add_argument("--registry", default=None, help="Target HTTP registry URL (default: RSINFER_REGISTRY or user config)")
    p_pub.add_argument("--version", dest="version_override", default="",
                       help="Override version inside the published tarball (e.g. 0.2.0.dev1 or 0.2.0+g<sha>) without editing package.toml")
    p_pub.add_argument("--publisher", default="", help="Publisher name recorded in registry metadata")
    p_pub.add_argument("--json", action="store_true")
    p_pub.set_defaults(func=cmd_publish)

    # yank
    p_yank = pkg_sub.add_parser("yank", help="Soft-yank (or --undo) a published package release on an HTTP Registry")
    p_yank.add_argument("package", help="Package name")
    p_yank.add_argument("version", help="Release version to yank")
    p_yank.add_argument("--registry", default=None, help="Target HTTP registry URL")
    p_yank.add_argument("--reason", default="", help="Optional yank reason shown to users")
    p_yank.add_argument("--variant", default="", help="Optional specific variant_key to yank")
    p_yank.add_argument("--undo", action="store_true", help="Unyank a previously yanked release")
    p_yank.add_argument("--json", action="store_true")
    p_yank.set_defaults(func=cmd_yank)

    # config
    p_cfg = pkg_sub.add_parser("config", help="View or edit user-level RSInfer package config (~/.config/rsinfer/config.toml)")
    p_cfg.add_argument(
        "action",
        choices=("show", "set-registry", "add-registry", "remove-registry", "unset-registry", "set-publisher"),
        default="show",
        nargs="?",
    )
    p_cfg.add_argument("value", nargs="?", default="")
    p_cfg.add_argument("--json", action="store_true")
    p_cfg.set_defaults(func=cmd_config)

    # serve-registry
    p_srv = pkg_sub.add_parser("serve-registry", help="Start an HTTP Package Registry server")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8900)
    p_srv.add_argument("--data-dir", type=Path, required=True)
    p_srv.add_argument("--public-url", default="")
    p_srv.set_defaults(func=cmd_serve_registry)

    # build-static
    p_st = pkg_sub.add_parser(
        "build-static",
        help="Build a static HTTP Package Registry (v1/index.json + tarballs + Web UI) for GitHub Pages / CDN hosting",
    )
    p_st.add_argument("packages_dirs", nargs="+", type=Path, help="One or more directories containing RSInfer packages")
    p_st.add_argument("--out", "-o", type=Path, required=True, help="Output directory for static registry site")
    p_st.add_argument(
        "--artifact-base-url",
        default="",
        help="Optional external base URL for .tar.gz artifacts (e.g. https://github.com/<org>/<repo>/releases/download/<tag>)",
    )
    p_st.add_argument("--public-url", default="", help="Public base URL shown in static Web UI install snippets")
    p_st.add_argument("--publisher", default="open-agent-infra", help="Publisher recorded in static index metadata")
    p_st.add_argument("--title", default="RSInfer Package Registry", help="HTML title for the generated catalog page")
    p_st.add_argument("--merge-index", type=Path, default=None, help="Optional existing v1/index.json to merge prior versions from")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=cmd_build_static)

    # verify
    p_ver = pkg_sub.add_parser("verify", help="Run Gate 0-3 verification on an assembled workspace")
    p_ver.add_argument("--workspace", "-w", type=Path, required=True)
    p_ver.add_argument("--pyright", action="store_true", help="Also run Gate 2 pyright")
    p_ver.add_argument("--pytest", action="store_true", help="Also run Gate 3 package verify pytest suites")
    p_ver.add_argument("--json", action="store_true")
    p_ver.set_defaults(func=lambda a: cmd_verify(a, repo_root))

    # lock
    p_lock = pkg_sub.add_parser("lock", help="Print the workspace lockfile")
    p_lock.add_argument("--workspace", "-w", type=Path, required=True)
    p_lock.add_argument("--json", action="store_true")
    p_lock.set_defaults(func=cmd_lock)

    # adapt
    p_adapt = pkg_sub.add_parser("adapt", help="Emit Tier-2 Agent porting scaffold for a near-match package")
    p_adapt.add_argument("package")
    p_adapt.add_argument("--out", "-o", type=Path, required=True, help="Output directory for adaptation scaffold")
    p_adapt.add_argument("--workspace", "-w", type=Path, default=None,
                         help="Existing workspace whose locked packages are replayed during adapt verification")
    p_adapt.add_argument("--with", dest="companions", action="append", default=[],
                         help="Additional companion package spec/path to install alongside the adapted package during verification")
    p_adapt.add_argument("--no-recommends", action="store_true")
    p_adapt.add_argument("--allow-multiple-models", action="store_true")
    p_adapt.add_argument("--force", action="store_true", help="Overwrite existing adaptation directory")
    p_adapt.add_argument("--json", action="store_true")
    _add_profile_flags(p_adapt, allow_reprobe=True)
    p_adapt.set_defaults(func=lambda a: cmd_adapt(a, repo_root))


def cmd_init(args: argparse.Namespace, repo_root: Path) -> int:
    profile = _effective_profile(args)
    mode: MaterializeMode = args.mode
    try:
        lock = init_workspace(args.workspace, repo_root, profile, mode=mode, force_overwrite=args.force_overwrite)
    except WorkspaceError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(lockfile_dict(lock), indent=2))
    else:
        print(f"Initialized lean RSInfer workspace at {args.workspace.resolve()} ({profile.summary()})")
    return 0


def cmd_list(args: argparse.Namespace, repo_root: Path) -> int:
    if args.workspace is not None:
        lock = read_lockfile(args.workspace)
        if lock is None:
            raise SystemExit(f"no {args.workspace}/rsinfer.lock.toml found; run `rsinfer pkg init` first")
        pkgs = [p for p in lock.packages if not args.category or p.category == args.category]
        if args.json:
            print(json.dumps(lockfile_dict(lock), indent=2))
            return 0
        print(f"Workspace {args.workspace.resolve()} ({lock.profile.summary()}, mode={lock.mode}):")
        if not pkgs:
            print("  (no packages installed; core engine only)")
            return 0
        for p in pkgs:
            print(f"  {p.name:<24} {p.version:<8} [{p.category:<7}] units={len(p.units)} digest={p.digest}")
        return 0

    profile = _effective_profile(args)
    reg = _registry_variants(repo_root, args)
    matches = search_packages(reg, "", category=args.category)
    return _print_search(matches, profile, as_json=args.json)


def cmd_search(args: argparse.Namespace, repo_root: Path) -> int:
    profile = _effective_profile(args)
    reg = _registry_variants(repo_root, args)
    matches = search_packages(reg, args.query, category=args.category)
    return _print_search(matches, profile, as_json=args.json)


def _print_search(matches: Sequence[PackageManifest], profile: TargetProfile, *, as_json: bool) -> int:
    rows: list[dict[str, Any]] = []
    for pkg in matches:
        chk = check_compat(pkg, profile)
        rows.append({
            "name": pkg.name,
            "version": pkg.version,
            "category": pkg.category,
            "root": str(pkg.root),
            "compatible": chk.compatible,
            "near_match_score": chk.near_match_score,
            "reasons": list(chk.reasons),
            "description": pkg.description,
            "provides_capabilities": list(pkg.provides.capabilities),
        })
    if as_json:
        print(json.dumps({"profile": profile.summary(), "packages": rows}, indent=2))
        return 0
    print(f"Target profile: {profile.summary()}")
    for r in rows:
        status = "exact" if r["compatible"] else f"near({r['near_match_score']:.2f})"
        print(f"  {r['name']:<24} {r['version']:<8} [{r['category']:<7}] {status:<10} {r['description']}")
        if not r["compatible"]:
            print(f"    -> gap: {'; '.join(r['reasons'])}")
    return 0


def cmd_info(args: argparse.Namespace, repo_root: Path) -> int:
    profile = _effective_profile(args)
    names, direct_pkgs = _split_package_specs([args.package])
    reg = _registry_variants(repo_root, args, direct_pkgs=direct_pkgs)
    variants = reg.get(names[0])
    if not variants:
        raise SystemExit(f"unknown package {args.package!r}")
    pkg = variants[0]
    chk = check_compat(pkg, profile)
    data = {
        "name": pkg.name,
        "version": pkg.version,
        "category": pkg.category,
        "description": pkg.description,
        "root": str(pkg.root),
        "variants": len(variants),
        "units": list(pkg.unit_ids()),
        "provides": {
            "services": list(pkg.provides.services),
            "capabilities": list(pkg.provides.capabilities),
            "models": list(pkg.provides.models),
        },
        "requires": {
            "packages": list(pkg.requires.packages),
            "capabilities": list(pkg.requires.capabilities),
        },
        "recommends": list(pkg.recommends.packages),
        "compat": {
            "rsinfer": pkg.compat.rsinfer,
            "devices": list(pkg.compat.devices),
            "archs": list(pkg.compat.archs),
            "cuda": pkg.compat.cuda,
            "python_packages": list(pkg.compat.python_packages),
        },
        "target_check": {
            "profile": profile.summary(),
            "compatible": chk.compatible,
            "near_match_score": chk.near_match_score,
            "reasons": list(chk.reasons),
        },
    }
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(f"{pkg.name}@{pkg.version} [{pkg.category}] (variants={len(variants)})")
        print(f"  {pkg.description}")
        print(f"  units:      {', '.join(pkg.unit_ids()) or '(none)'}")
        print(f"  provides:   services={list(pkg.provides.services)} caps={list(pkg.provides.capabilities)}")
        print(f"  requires:   pkgs={list(pkg.requires.packages)} caps={list(pkg.requires.capabilities)}")
        print(f"  recommends: {list(pkg.recommends.packages)}")
        print(f"  target:     {profile.summary()} -> {'COMPATIBLE' if chk.compatible else 'NEAR-MATCH'}")
        for r in chk.reasons:
            print(f"    gap: {r}")
    return 0


def _normalize_companion_spec(raw: str) -> tuple[str, str]:
    """Return ``(package_name, cli_spec)`` for a companion package name or local path."""
    candidate = Path(raw)
    if candidate.is_file() and candidate.name == PACKAGE_FILE:
        pkg = load_package(candidate)
        return pkg.name, str(pkg.root.resolve())
    if candidate.is_dir() and (candidate / PACKAGE_FILE).is_file():
        pkg = load_package(candidate)
        return pkg.name, str(pkg.root.resolve())
    spec = raw.strip()
    return spec.partition("@")[0].strip(), spec


def _adapt_command(
    pkg: PackageManifest,
    profile: TargetProfile,
    repo_root: Path,
    *,
    workspace: Path | None = None,
    companions: Sequence[str] = (),
    registries: Sequence[Path | str] = (),
    no_recommends: bool = False,
    allow_multiple_models: bool = False,
) -> str:
    """Build a directly runnable ``pkg adapt`` command preserving exact package root, companions, and full target profile."""
    target_spec = f"{pkg.name}=={pkg.version}" if pkg.remote is not None else str(pkg.root.resolve())
    parts = [
        cli_prefix(repo_root),
        "pkg",
        "adapt",
        shlex.quote(target_spec),
        "--out",
        shlex.quote(f"./adapt-{pkg.name}"),
    ]
    if workspace is not None and (workspace.resolve() / "rsinfer.lock.toml").is_file():
        parts.extend(["--workspace", shlex.quote(str(workspace.resolve()))])
    seen_comp: set[str] = {pkg.name}
    for raw in companions:
        comp_name, comp_spec = _normalize_companion_spec(raw)
        if not comp_name or comp_name in seen_comp:
            continue
        seen_comp.add(comp_name)
        parts.extend(["--with", shlex.quote(comp_spec)])
    emitted_regs: list[str] = []
    for reg_entry in registries:
        reg_str = str(reg_entry)
        norm = reg_str if is_http_registry(reg_str) else str(Path(reg_str).resolve())
        if norm not in emitted_regs:
            emitted_regs.append(norm)
            parts.extend(["--registry", shlex.quote(norm)])
    if pkg.remote is not None and pkg.remote.registry_url and pkg.remote.registry_url not in emitted_regs:
        parts.extend(["--registry", shlex.quote(pkg.remote.registry_url)])
    if no_recommends:
        parts.append("--no-recommends")
    if allow_multiple_models:
        parts.append("--allow-multiple-models")
    parts.extend(profile_cli_flags(profile))
    return " ".join(parts)


def _resolve_payload(
    res: Any,
    profile: TargetProfile,
    repo_root: Path,
    *,
    workspace: Path | None = None,
    companions: Sequence[str] = (),
    registries: Sequence[Path | str] = (),
    no_recommends: bool = False,
    allow_multiple_models: bool = False,
) -> dict[str, Any]:
    return {
        "ok": res.ok,
        "profile": profile.summary(),
        "packages": [
            {"name": p.name, "version": p.version, "category": p.category, "root": str(p.root), "units": list(p.unit_ids())}
            for p in res.packages
        ],
        "skipped_recommends": [
            {"package": s.package, "reasons": list(s.reasons), "near_match_score": s.near_match_score}
            for s in res.skipped_recommends
        ],
        "errors": list(res.errors),
        "near_matches": [
            {
                "requested": n.requested,
                "package": n.package.name,
                "version": n.package.version,
                "root": str(n.package.root.resolve()),
                "score": n.score,
                "reasons": list(n.reasons),
                "adapt_cmd": _adapt_command(
                    n.package,
                    profile,
                    repo_root,
                    workspace=workspace,
                    companions=companions,
                    registries=registries,
                    no_recommends=no_recommends,
                    allow_multiple_models=allow_multiple_models,
                ),
            }
            for n in res.near_matches
        ],
    }


def _verify_payload(rep: VerifyReport) -> dict[str, Any]:
    return {
        "ok": rep.ok,
        "gates": [
            {"gate": g.gate, "ok": g.ok, "summary": g.summary, "details": list(g.details)}
            for g in rep.gates
        ],
    }


def cmd_resolve(args: argparse.Namespace, repo_root: Path) -> int:
    lock_prev = read_lockfile(args.workspace) if args.workspace is not None else None
    profile = _effective_profile(args, lock_prev)
    req_names, direct_pkgs = _split_package_specs(args.packages)
    try:
        reg = _registry_variants(repo_root, args, workspace=args.workspace, direct_pkgs=direct_pkgs)
    except RegistryError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    existing: tuple[str, ...] = lock_prev.requested if lock_prev is not None else ()
    allow_multi = bool(args.allow_multiple_models) or bool(lock_prev and lock_prev.allow_multiple_models)
    res = resolve_packages(
        req_names,
        reg,
        profile,
        existing=existing,
        include_recommends=not args.no_recommends,
        allow_multiple_models=allow_multi,
        allow_prerelease=bool(getattr(args, "pre", False)),
    )
    payload = _resolve_payload(
        res,
        profile,
        repo_root,
        workspace=args.workspace,
        companions=args.packages,
        registries=args.registry,
        no_recommends=args.no_recommends,
        allow_multiple_models=allow_multi,
    )
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Target: {profile.summary()}")
        if res.ok:
            print(f"Resolved {len(res.packages)} package(s):")
            for p in res.packages:
                print(f"  + {p.name}@{p.version} [{p.category}]")
            for s in res.skipped_recommends:
                print(f"  ~ skipped recommend {s.package}: {'; '.join(s.reasons)}")
        else:
            print("Resolution failed:", file=sys.stderr)
            for err in res.errors:
                print(f"  ! {err}", file=sys.stderr)
            for nm in res.near_matches:
                cmd = _adapt_command(
                    nm.package,
                    profile,
                    repo_root,
                    workspace=args.workspace,
                    companions=args.packages,
                    registries=args.registry,
                    no_recommends=args.no_recommends,
                    allow_multiple_models=args.allow_multiple_models,
                )
                print(f"  ? Tier-2 near-match ({nm.score:.2f}): `{cmd}`", file=sys.stderr)
    return 0 if res.ok else 1


def cmd_install(args: argparse.Namespace, repo_root: Path) -> int:
    try:
        validate_workspace_path(args.workspace, repo_root)
    except WorkspaceError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    base_ws: Path | None = getattr(args, "base_workspace", None)
    if base_ws is not None and base_ws.resolve() != args.workspace.resolve():
        # Lock both workspaces in deterministic resolved-path order to prevent deadlocks.
        first, second = sorted((args.workspace.resolve(), base_ws.resolve()))
        with workspace_lock(first):
            with workspace_lock(second):
                return _cmd_install_locked(args, repo_root)
    with workspace_lock(args.workspace):
        return _cmd_install_locked(args, repo_root)


def _cmd_install_locked(args: argparse.Namespace, repo_root: Path) -> int:
    base_ws: Path | None = getattr(args, "base_workspace", None)
    source_ws = base_ws.resolve() if base_ws is not None else args.workspace.resolve()
    lock_prev = read_lockfile(source_ws)
    profile = _effective_profile(args, lock_prev)
    req_names, direct_pkgs = _split_package_specs(args.packages)
    try:
        reg = _registry_variants(repo_root, args, workspace=source_ws, direct_pkgs=direct_pkgs)
    except RegistryError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    existing = lock_prev.requested if lock_prev is not None else ()
    allow_multi = bool(args.allow_multiple_models) or bool(lock_prev and lock_prev.allow_multiple_models)
    res = resolve_packages(
        req_names,
        reg,
        profile,
        existing=existing,
        include_recommends=not args.no_recommends,
        allow_multiple_models=allow_multi,
        allow_prerelease=bool(getattr(args, "pre", False)),
    )
    if not res.ok:
        if args.json:
            print(
                json.dumps(
                    _resolve_payload(
                        res,
                        profile,
                        repo_root,
                        workspace=source_ws,
                        companions=args.packages,
                        registries=args.registry,
                        no_recommends=args.no_recommends,
                        allow_multiple_models=allow_multi,
                    ),
                    indent=2,
                )
            )
        else:
            for err in res.errors:
                print(f"error: {err}", file=sys.stderr)
            for nm in res.near_matches:
                cmd = _adapt_command(
                    nm.package,
                    profile,
                    repo_root,
                    workspace=source_ws,
                    companions=args.packages,
                    registries=args.registry,
                    no_recommends=args.no_recommends,
                    allow_multiple_models=allow_multi,
                )
                print(f"hint: port nearest package with: {cmd}", file=sys.stderr)
        return 1

    offline = bool(getattr(args, "offline", False))
    try:
        materialized = tuple(materialize_package(p, offline=offline) for p in res.packages)
    except RegistryError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    mode: MaterializeMode = args.mode if args.mode is not None else (lock_prev.mode if lock_prev is not None else "symlink")
    # Merge requested specs cleanly: if a newly requested spec updates an existing package name, replace the old spec.
    merged_req: dict[str, str] = {}
    for spec in existing:
        r_name, _ = parse_requirement(spec)
        merged_req[r_name or spec] = spec
    for spec in req_names:
        r_name, _ = parse_requirement(spec)
        merged_req[r_name or spec] = spec
    requested = sorted(merged_req.values())

    verify_rep_holder: list[VerifyReport] = []

    def _validate_candidate(staging_dir: Path) -> None:
        rep = verify_workspace(
            staging_dir,
            repo_root=repo_root,
            allow_multiple_models=allow_multi,
        )
        verify_rep_holder.append(rep)
        if not rep.ok:
            raise _CandidateVerifyFailed(rep)

    try:
        lock = assemble_workspace(
            args.workspace,
            repo_root,
            materialized,
            profile,
            mode=mode,
            requested=requested,
            force_overwrite=args.force_overwrite,
            validator=None if args.skip_verify else _validate_candidate,
            preserve_from=source_ws if base_ws is not None else None,
            allow_multiple_models=allow_multi,
        )
    except _CandidateVerifyFailed as failed:
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "workspace": str(args.workspace.resolve()),
                        "resolve": _resolve_payload(res, profile, repo_root),
                        "verify": _verify_payload(failed.report),
                    },
                    indent=2,
                )
            )
        else:
            print(f"Installation aborted; existing workspace {args.workspace.resolve()} was left untouched:", file=sys.stderr)
            for g in failed.report.gates:
                status = "PASS" if g.ok else "FAIL"
                print(f"  [{status}] {g.gate}: {g.summary}", file=sys.stderr)
                for d in g.details:
                    print(f"    {d}", file=sys.stderr)
        return 1
    except WorkspaceError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    verify_rep = verify_rep_holder[0] if verify_rep_holder else None
    if args.json:
        out: dict[str, Any] = {
            "ok": True if verify_rep is None else verify_rep.ok,
            "workspace": str(args.workspace.resolve()),
            "resolve": _resolve_payload(res, profile, repo_root),
            "lock": lockfile_dict(lock),
        }
        if verify_rep is not None:
            out["verify"] = _verify_payload(verify_rep)
        print(json.dumps(out, indent=2))
    else:
        print(f"Installed {len(res.packages)} package(s) into {args.workspace.resolve()} ({profile.summary()}, mode={mode}):")
        for p in res.packages:
            print(f"  + {p.name}@{p.version} [{p.category}]")
        for s in res.skipped_recommends:
            print(f"  ~ skipped recommend {s.package} ({'; '.join(s.reasons)})")
        if verify_rep is not None:
            for g in verify_rep.gates:
                status = "PASS" if g.ok else "FAIL"
                print(f"  [{status}] {g.gate}: {g.summary}")
                for d in g.details:
                    print(f"    {d}", file=sys.stderr)
    return 0


def cmd_remove(args: argparse.Namespace, repo_root: Path) -> int:
    try:
        validate_workspace_path(args.workspace, repo_root)
    except WorkspaceError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    with workspace_lock(args.workspace):
        return _cmd_remove_locked(args, repo_root)


def _cmd_remove_locked(args: argparse.Namespace, repo_root: Path) -> int:
    lock_prev = read_lockfile(args.workspace)
    if lock_prev is None:
        raise SystemExit(f"no {args.workspace}/rsinfer.lock.toml found")
    to_remove = set(args.packages)
    remaining_req = [r for r in lock_prev.requested if parse_requirement(r)[0] not in to_remove]
    profile = _effective_profile(args, lock_prev)
    reg = _registry_variants(repo_root, args, workspace=args.workspace)
    allow_multi = bool(lock_prev.allow_multiple_models)
    if remaining_req:
        res = resolve_packages(
            remaining_req,
            reg,
            profile,
            include_recommends=not args.no_recommends,
            allow_multiple_models=allow_multi,
            allow_prerelease=bool(getattr(args, "pre", False)),
        )
        if not res.ok:
            for err in res.errors:
                print(f"error: {err}", file=sys.stderr)
            return 1
        offline = bool(getattr(args, "offline", False))
        pkgs = tuple(materialize_package(p, offline=offline) for p in res.packages)
    else:
        pkgs = ()

    verify_rep_holder: list[VerifyReport] = []

    def _validate_candidate(staging_dir: Path) -> None:
        rep = verify_workspace(staging_dir, repo_root=repo_root, allow_multiple_models=allow_multi)
        verify_rep_holder.append(rep)
        if not rep.ok:
            raise _CandidateVerifyFailed(rep)

    try:
        lock = assemble_workspace(
            args.workspace,
            repo_root,
            pkgs,
            profile,
            mode=lock_prev.mode,
            requested=remaining_req,
            force_overwrite=args.force_overwrite,
            validator=_validate_candidate,
            allow_multiple_models=allow_multi,
        )
    except _CandidateVerifyFailed as failed:
        if args.json:
            print(json.dumps({"ok": False, "verify": _verify_payload(failed.report)}, indent=2))
        else:
            print(f"Removal aborted; existing workspace {args.workspace.resolve()} was left untouched:", file=sys.stderr)
            for g in failed.report.gates:
                print(f"  [{'PASS' if g.ok else 'FAIL'}] {g.gate}: {g.summary}", file=sys.stderr)
                for d in g.details:
                    print(f"    {d}", file=sys.stderr)
        return 1
    except WorkspaceError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    rep = verify_rep_holder[0]
    if args.json:
        print(json.dumps({"ok": rep.ok, "removed": sorted(to_remove), "lock": lockfile_dict(lock)}, indent=2))
    else:
        print(f"Removed {sorted(to_remove)}; workspace now has {len(lock.packages)} package(s).")
        for g in rep.gates:
            print(f"  [{'PASS' if g.ok else 'FAIL'}] {g.gate}: {g.summary}")
    return 0


def cmd_verify(args: argparse.Namespace, repo_root: Path) -> int:
    rep = verify_workspace(
        args.workspace,
        run_pyright=args.pyright,
        run_pytest=args.pytest,
        repo_root=repo_root,
    )
    if args.json:
        print(json.dumps(_verify_payload(rep), indent=2))
    else:
        for g in rep.gates:
            print(f"[{'PASS' if g.ok else 'FAIL'}] {g.gate}: {g.summary}")
            for d in g.details:
                print(f"  {d}", file=sys.stderr)
    return 0 if rep.ok else 1


def cmd_lock(args: argparse.Namespace) -> int:
    lock = read_lockfile(args.workspace)
    if lock is None:
        raise SystemExit(f"no {args.workspace}/rsinfer.lock.toml found")
    if args.json:
        print(json.dumps(lockfile_dict(lock), indent=2))
    else:
        print((args.workspace.resolve() / "rsinfer.lock.toml").read_text(encoding="utf-8"), end="")
    return 0


def cmd_adapt(args: argparse.Namespace, repo_root: Path) -> int:
    lock_prev = read_lockfile(args.workspace) if args.workspace is not None else None
    profile = _effective_profile(args, lock_prev)
    names, direct_pkgs = _split_package_specs([args.package])
    reg = _registry_variants(repo_root, args, workspace=args.workspace, direct_pkgs=direct_pkgs)
    req_name, req_ver = parse_requirement(names[0])
    variants = reg.get(req_name)
    if not variants:
        raise SystemExit(f"unknown package {args.package!r}")
    pkg = variants[0]
    if req_ver:
        from .versioning import version_matches

        matched = [v for v in variants if version_matches(v.version, req_ver)]
        if matched:
            pkg = matched[0]
    pkg = materialize_package(pkg, offline=bool(getattr(args, "offline", False)))

    # Replay ONLY the extra request specs alongside --base-workspace so verification executes the
    # exact same install/resolution/3-way-preserve path as a real `pkg install` on args.workspace.
    companions: list[str] = []
    seen: set[str] = {pkg.name}
    for raw in args.companions:
        comp_name, comp_spec = _normalize_companion_spec(raw)
        if not comp_name or comp_name in seen:
            continue
        seen.add(comp_name)
        companions.append(comp_spec)

    try:
        scaffold = create_adapt_scaffold(
            pkg,
            profile,
            args.out,
            repo_root,
            force=args.force,
            base_workspace=args.workspace,
            verify_companions=companions,
            registries=args.registry,
            no_recommends=args.no_recommends,
            allow_multiple_models=bool(args.allow_multiple_models) or bool(lock_prev and lock_prev.allow_multiple_models),
        )
    except FileExistsError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(
            json.dumps(
                {
                    "out_dir": str(scaffold.out_dir),
                    "package": pkg.name,
                    "plan": str(scaffold.plan_path),
                    "prompt": str(scaffold.prompt_path),
                    "score": scaffold.score,
                    "reasons": list(scaffold.reasons),
                    "verify_companions": companions,
                },
                indent=2,
            )
        )
    else:
        print(f"Created Tier-2 adaptation scaffold for {pkg.name}@{pkg.version} -> {profile.summary()}")
        print(f"  directory: {scaffold.out_dir}")
        print(f"  plan:      {scaffold.plan_path}")
        print(f"  prompt:    {scaffold.prompt_path}")
    return 0


def cmd_sync(args: argparse.Namespace, repo_root: Path) -> int:
    try:
        validate_workspace_path(args.workspace, repo_root)
    except WorkspaceError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    lock_in = read_lockfile_path(args.lock)
    offline = bool(getattr(args, "offline", False))
    reg_variants: dict[str, tuple[PackageManifest, ...]] | None = None
    materialized: list[PackageManifest] = []

    try:
        for lp in lock_in.packages:
            pkg: PackageManifest | None = None
            if lp.source_type == "registry" and lp.artifact_url:
                pkg = materialize_artifact_url(
                    lp.name,
                    lp.version,
                    lp.artifact_url,
                    lp.sha256,
                    registry_url=lp.registry_url,
                    provenance_commit=lp.provenance_commit,
                    offline=offline,
                )
            else:
                # Look up by exact name + version + digest in local source or configured registries.
                if lp.root.is_dir() and (lp.root / PACKAGE_FILE).is_file():
                    cand = load_package(lp.root)
                    if cand.version == lp.version and (not lp.digest or cand.content_digest() == lp.digest):
                        pkg = cand
                if pkg is None and lp.source_root is not None and lp.source_root.is_dir() and (lp.source_root / PACKAGE_FILE).is_file():
                    cand = load_package(lp.source_root)
                    if cand.version == lp.version and (not lp.digest or cand.content_digest() == lp.digest):
                        pkg = cand
                if pkg is None:
                    if reg_variants is None:
                        reg_variants = _registry_variants(repo_root, args)
                    cands = [v for v in reg_variants.get(lp.name, ()) if v.version == lp.version]
                    if lp.sha256:
                        by_sha = [v for v in cands if v.remote is not None and v.remote.sha256 == lp.sha256]
                        if by_sha:
                            cands = by_sha
                    elif lp.digest:
                        by_dig = [v for v in cands if v.content_digest() == lp.digest]
                        if by_dig:
                            cands = by_dig
                    if cands:
                        pkg = materialize_package(cands[0], offline=offline)
            if pkg is None:
                raise RegistryError(f"unable to locate locked package {lp.name}@{lp.version} (digest={lp.digest})")
            if lp.digest and pkg.content_digest() != lp.digest:
                raise RegistryError(
                    f"digest mismatch for {lp.name}@{lp.version}: lockfile expects {lp.digest}, got {pkg.content_digest()}"
                )
            materialized.append(pkg)
    except (RegistryError, ValueError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    mode: MaterializeMode = args.mode if args.mode is not None else lock_in.mode
    verify_rep_holder: list[VerifyReport] = []

    def _validate_candidate(staging_dir: Path) -> None:
        rep = verify_workspace(
            staging_dir,
            repo_root=repo_root,
            allow_multiple_models=lock_in.allow_multiple_models,
        )
        verify_rep_holder.append(rep)
        if not rep.ok:
            raise _CandidateVerifyFailed(rep)

    try:
        lock_out = assemble_workspace(
            args.workspace,
            repo_root,
            materialized,
            lock_in.profile,
            mode=mode,
            requested=lock_in.requested,
            force_overwrite=args.force_overwrite,
            validator=None if args.skip_verify else _validate_candidate,
            allow_multiple_models=lock_in.allow_multiple_models,
        )
    except _CandidateVerifyFailed as failed:
        if args.json:
            print(json.dumps({"ok": False, "verify": _verify_payload(failed.report)}, indent=2))
        else:
            print(f"Sync aborted; workspace {args.workspace.resolve()} was left untouched:", file=sys.stderr)
            for g in failed.report.gates:
                print(f"  [{'PASS' if g.ok else 'FAIL'}] {g.gate}: {g.summary}", file=sys.stderr)
        return 1
    except WorkspaceError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"ok": True, "workspace": str(args.workspace.resolve()), "lock": lockfile_dict(lock_out)}, indent=2))
    else:
        print(f"Synced {len(lock_out.packages)} package(s) from {args.lock} into {args.workspace.resolve()} (mode={mode})")
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    try:
        reg_url = default_publish_registry(args.registry)
        res = publish_package(
            args.package_dir,
            reg_url,
            version_override=args.version_override,
            publisher=args.publisher,
        )
    except (RegistryError, ValueError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        rel = res.get("release") or {}
        verb = "Published" if res.get("created") else "Already published (identical)"
        print(
            f"{verb} {rel.get('name')}@{rel.get('version')} [{rel.get('variant_key')}] "
            f"sha256={str(rel.get('sha256', ''))[:12]} -> {reg_url}"
        )
    return 0


def cmd_yank(args: argparse.Namespace) -> int:
    try:
        reg_url = default_publish_registry(args.registry)
        res = yank_package(
            args.package,
            args.version,
            reg_url,
            yanked=not args.undo,
            reason=args.reason,
            variant_key=args.variant,
        )
    except RegistryError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        verb = "Unyanked" if args.undo else "Yanked"
        print(f"{verb} {args.package}@{args.version} on {reg_url} (updated={res.get('updated', 0)})")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    cfg = read_user_config()
    if args.action == "set-registry":
        if not args.value:
            raise SystemExit("set-registry requires a registry URL or path")
        cfg.pop("registries", None)
        cfg["registry"] = args.value.strip().rstrip("/")
        path = write_user_config(cfg)
    elif args.action == "add-registry":
        if not args.value:
            raise SystemExit("add-registry requires a registry URL or path")
        val = args.value.strip().rstrip("/")
        raw = cfg.get("registries") or cfg.get("registry") or cfg.get("default_registry")
        existing = [str(x).strip().rstrip("/") for x in raw] if isinstance(raw, list) else ([str(raw).strip().rstrip("/")] if isinstance(raw, str) and raw.strip() else [])
        if val not in existing:
            existing.append(val)
        cfg.pop("registry", None)
        cfg.pop("default_registry", None)
        cfg["registries"] = existing
        path = write_user_config(cfg)
    elif args.action == "remove-registry":
        if not args.value:
            raise SystemExit("remove-registry requires a registry URL or path")
        val = args.value.strip().rstrip("/")
        raw = cfg.get("registries") or cfg.get("registry") or cfg.get("default_registry")
        existing = [str(x).strip().rstrip("/") for x in raw] if isinstance(raw, list) else ([str(raw).strip().rstrip("/")] if isinstance(raw, str) and raw.strip() else [])
        existing = [x for x in existing if x != val]
        cfg.pop("registry", None)
        cfg.pop("default_registry", None)
        if existing:
            cfg["registries"] = existing
        else:
            cfg.pop("registries", None)
        path = write_user_config(cfg)
    elif args.action == "unset-registry":
        cfg.pop("registries", None)
        cfg.pop("registry", None)
        cfg.pop("default_registry", None)
        path = write_user_config(cfg)
    elif args.action == "set-publisher":
        if not args.value:
            raise SystemExit("set-publisher requires a publisher name")
        cfg["publisher"] = args.value.strip()
        path = write_user_config(cfg)
    else:
        path = user_config_path()

    out = {"config_path": str(path), "config": cfg, "effective_registries": configured_registries()}
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"Config file: {path}")
        print(f"Effective registries: {out['effective_registries'] or ['(none configured)']}")
        for k, v in sorted(cfg.items()):
            print(f"  {k} = {v!r}")
    return 0


def cmd_build_static(args: argparse.Namespace) -> int:
    summary = build_static_registry(
        args.packages_dirs,
        args.out,
        artifact_base_url=args.artifact_base_url,
        public_url=args.public_url,
        publisher=args.publisher,
        title=args.title,
        merge_existing_index=args.merge_index,
    )
    payload = {
        "ok": True,
        "out_dir": str(summary.out_dir),
        "index_path": str(summary.index_path),
        "packages": summary.packages_count,
        "releases": summary.releases_count,
        "artifacts": [str(a) for a in summary.artifacts],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Built static registry at {summary.out_dir}: "
            f"{summary.packages_count} package(s), {summary.releases_count} release(s)"
        )
        print(f"  index: {summary.index_path}")
    return 0


def cmd_serve_registry(args: argparse.Namespace) -> int:
    srv = RegistryServer(args.host, args.port, args.data_dir, public_url=args.public_url)
    print(
        f"RSInfer Package Registry listening on http://{args.host}:{srv.port} (data={args.data_dir.resolve()})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
    return 0
