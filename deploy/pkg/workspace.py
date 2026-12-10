"""Transactional workspace assembly, 3-way local edit preservation, and ``rsinfer.lock.toml`` management.

Overlays core ``engine/`` with resolved packages' ``units/`` trees into ``<workspace>/engine/``,
creating real directories and file-level symlinks (or copies) so ``Path.rglob`` and ``core.control``
snapshot ingestion traverse every unit cleanly without modifying ``engine/framework.toml``.

Key safety guarantees:
- Refuses source/target path overlap against core ``engine/`` or external package roots while still
  allowing workspaces nested under ``<repo>/run/...``.
- Stages every install/remove into ``<workspace>/.candidate.staging/`` and runs Gate validation on
  the candidate BEFORE touching live ``engine/`` or ``rsinfer.lock.toml``.
- Tracks managed file hashes in ``<workspace>/.rsinfer/managed-files.json``: preserves non-conflicting
  local edits and user-added files across incremental installs (both ``copy`` and ``symlink`` modes),
  and aborts with explicit conflict diagnostics when an incoming/removed package touches the same file.
- In ``copy`` mode, embeds each installed package under ``<workspace>/.rsinfer/packages/<name>/`` with
  workspace-relative lockfile paths so the workspace remains fully usable even if the source registry
  is moved or deleted.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import threading
import tomllib
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from . import LOCKFILE_NAME, PACKAGE_FILE, RSINFER_CORE_VERSION
from .env import TargetProfile
from .manifest import (
    RESERVED_CORE_FILES,
    RESERVED_CORE_PREFIXES,
    PackageManifest,
    discover_packages,
    ensure_no_symlinks_under,
    load_package,
    validate_package_name,
    validate_sha256,
)
from .versioning import parse_version

MaterializeMode = Literal["symlink", "copy"]
_SKIP_NAMES = frozenset({"__pycache__", ".DS_Store"})
_META_DIR = ".rsinfer"
_MANAGED_FILE = "managed-files.json"
_PACKAGES_SUBDIR = "packages"
_LOCK_FILENAME = ".rsinfer.lock"
_RESERVED_CORE_PREFIXES = RESERVED_CORE_PREFIXES
_RESERVED_CORE_FILES = RESERVED_CORE_FILES

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.RLock] = {}
_PROCESS_LOCK_DEPTH: dict[Path, int] = {}


@contextmanager
def workspace_lock(workspace: Path) -> Generator[None]:
    """Serialize all mutations to ``workspace`` across threads and processes (re-entrant).

    If ``workspace`` did not exist before acquiring the lock and remains uninitialized
    (no ``rsinfer.lock.toml`` and no ``engine/``) when releasing, cleans up the empty
    directory and ``.rsinfer.lock`` so failed installs leave no stray artifacts on disk.
    """
    ws = workspace.resolve()
    with _THREAD_LOCKS_GUARD:
        tlock = _THREAD_LOCKS.setdefault(ws, threading.RLock())
    with tlock:
        depth = _PROCESS_LOCK_DEPTH.get(ws, 0)
        if depth > 0:
            _PROCESS_LOCK_DEPTH[ws] = depth + 1
            try:
                yield
            finally:
                _PROCESS_LOCK_DEPTH[ws] = depth
            return
        existed_before = ws.exists()
        ws.mkdir(parents=True, exist_ok=True)
        lock_file = ws / _LOCK_FILENAME
        fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX)
            _PROCESS_LOCK_DEPTH[ws] = 1
            try:
                yield
            finally:
                _PROCESS_LOCK_DEPTH.pop(ws, None)
                # Closing fd releases both POSIX and Windows locks.
        finally:
            os.close(fd)
            if not existed_before and not (ws / LOCKFILE_NAME).exists() and not (ws / "engine").exists():
                try:
                    lock_file.unlink(missing_ok=True)
                    ws.rmdir()
                except OSError:
                    pass


class WorkspaceError(ValueError):
    """Raised when workspace assembly violates path isolation or integrity rules."""


class LocalConflictError(WorkspaceError):
    """Raised when incoming package changes conflict with local edits or untracked files."""

    def __init__(self, conflicts: Sequence[str]) -> None:
        self.conflicts = tuple(conflicts)
        msg = "local workspace conflict(s) detected (pass --force-overwrite to discard local edits):\n" + "\n".join(
            f"  - {c}" for c in self.conflicts
        )
        super().__init__(msg)


@dataclass(frozen=True)
class LockedPackage:
    name: str
    version: str
    category: str
    root: Path
    recipe: Path | None
    units: tuple[str, ...]
    digest: str
    source_root: Path | None = None
    source_type: str = "local"
    registry_url: str = ""
    artifact_url: str = ""
    sha256: str = ""
    provenance_commit: str = ""


@dataclass(frozen=True)
class Lockfile:
    rsinfer_version: str
    repo_root: Path
    mode: MaterializeMode
    requested: tuple[str, ...]
    profile: TargetProfile
    packages: tuple[LockedPackage, ...]
    allow_multiple_models: bool = False


def _toml_str(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _toml_list(values: Sequence[str]) -> str:
    return "[" + ", ".join(_toml_str(v) for v in values) + "]"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _paths_overlap(a: Path, b: Path) -> bool:
    """Return True if ``a`` and ``b`` are equal or one is an ancestor of the other."""
    ra, rb = a.resolve(), b.resolve()
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def validate_workspace_path(workspace: Path, repo_root: Path) -> None:
    """Validate that ``workspace`` does not overlap ``repo_root`` or core ``engine/``."""
    _validate_no_overlap(workspace, repo_root, ())


def _validate_no_overlap(ws: Path, repo: Path, packages: Sequence[PackageManifest]) -> None:
    """Reject dangerous source/target overlaps while permitting ``<repo>/run/<name>/workspace``."""
    core_engine = (repo / "engine").resolve()
    ws_resolved = ws.resolve()
    ws_engine = (ws_resolved / "engine").resolve()
    ws_meta = (ws_resolved / _META_DIR).resolve()
    ws_staging = (ws_resolved / ".candidate.staging").resolve()

    if ws_resolved == repo.resolve():
        raise WorkspaceError(
            f"refusing to use repository root {repo.resolve()} as a package workspace "
            "(choose a separate directory such as ./ws or ./run/ws)"
        )
    for target in (ws_engine, ws_meta, ws_staging):
        if _paths_overlap(target, core_engine):
            raise WorkspaceError(
                f"workspace path {target} overlaps core engine source {core_engine}"
            )
    if ws_resolved.is_relative_to(core_engine):
        raise WorkspaceError(
            f"workspace {ws_resolved} must not be inside core engine source {core_engine}"
        )

    for pkg in packages:
        pkg_root = pkg.root.resolve()
        # Allow re-assembling from already-embedded copy-mode packages inside this workspace's .rsinfer/
        if pkg_root.is_relative_to(ws_meta):
            continue
        if ws_resolved == pkg_root or ws_resolved.is_relative_to(pkg_root) or pkg_root.is_relative_to(ws_resolved):
            raise WorkspaceError(
                f"workspace {ws_resolved} overlaps package {pkg.name!r} source at {pkg_root}"
            )
        for target in (ws_engine, ws_meta, ws_staging):
            if _paths_overlap(target, pkg_root):
                raise WorkspaceError(
                    f"workspace path {target} overlaps package {pkg.name!r} source at {pkg_root}"
                )


def _ensure_owner_writable(path: Path) -> None:
    try:
        st = path.stat().st_mode
        if path.is_dir():
            path.chmod(st | stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        else:
            path.chmod(st | stat.S_IWUSR)
    except OSError:
        pass


def _overlay_tree(
    src_root: Path,
    dst_root: Path,
    *,
    mode: MaterializeMode,
    owner_label: str,
    file_owners: dict[str, str],
    managed: dict[str, dict[str, str]],
) -> None:
    """Overlay files from ``src_root`` into ``dst_root`` using real dirs and file symlinks/copies."""
    src_resolved = src_root.resolve()
    for dirpath, dirnames, filenames in os.walk(src_resolved, followlinks=False):
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in _SKIP_NAMES or d.startswith("."):
                continue
            dpath = Path(dirpath) / d
            if owner_label != "rsinfer-core" and dpath.is_symlink():
                rel_d = dpath.relative_to(src_resolved).as_posix()
                raise WorkspaceError(f"package {owner_label!r} contains forbidden symlink directory {rel_d!r}")
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        rel_dir = Path(dirpath).relative_to(src_resolved)
        target_dir = dst_root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in sorted(filenames):
            if fname in _SKIP_NAMES or fname.startswith("._") or fname.endswith(".pyc"):
                continue
            src_file = Path(dirpath) / fname
            rel_posix = (rel_dir / fname).as_posix()
            if owner_label != "rsinfer-core":
                if src_file.is_symlink():
                    raise WorkspaceError(f"package {owner_label!r} contains forbidden symlink file {rel_posix!r}")
                if not src_file.resolve().is_relative_to(src_resolved):
                    raise WorkspaceError(f"package {owner_label!r} file {rel_posix!r} escapes package units root")
                if rel_posix in _RESERVED_CORE_FILES or rel_posix.startswith(_RESERVED_CORE_PREFIXES):
                    raise WorkspaceError(
                        f"package {owner_label!r} is forbidden from writing into reserved core path engine/{rel_posix}"
                    )
            if rel_posix in file_owners:
                raise WorkspaceError(
                    f"file collision at engine/{rel_posix}: provided by both "
                    f"{file_owners[rel_posix]!r} and {owner_label!r}"
                )
            file_owners[rel_posix] = owner_label
            dst_file = target_dir / fname
            if mode == "symlink":
                os.symlink(src_file.resolve(), dst_file)
            else:
                shutil.copy2(src_file, dst_file)
                _ensure_owner_writable(dst_file)
            managed[rel_posix] = {"owner": owner_label, "sha256": _sha256_file(src_file)}


def _ensure_namespace_inits(engine_dir: Path, managed: dict[str, dict[str, str]]) -> None:
    """Ensure every Python package directory in ``engine_dir`` has ``__init__.py`` for ``scan_root``."""
    for child in sorted(engine_dir.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name in _SKIP_NAMES:
            continue
        if not child.name.isidentifier():
            continue
        init = child / "__init__.py"
        if not init.exists():
            init.write_text('"""Assembled package namespace."""\n', encoding="utf-8")
            rel_posix = f"{child.name}/__init__.py"
            managed[rel_posix] = {"owner": "rsinfer-namespace", "sha256": _sha256_file(init)}


def _read_managed_files(ws: Path) -> dict[str, dict[str, str]]:
    path = ws / _META_DIR / _MANAGED_FILE
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise WorkspaceError(f"{path}: corrupt managed-files metadata: {exc}") from exc
    if not isinstance(raw, dict):
        raise WorkspaceError(f"{path}: corrupt managed-files metadata (expected JSON object)")
    return {
        str(k): {"owner": str(v.get("owner", "")), "sha256": str(v.get("sha256", ""))}
        for k, v in raw.items()
        if isinstance(v, dict)
    }


def _scan_existing_engine(engine_dir: Path) -> dict[str, Path]:
    """Return relative POSIX paths of all non-cache files currently in ``engine_dir``."""
    found: dict[str, Path] = {}
    if not engine_dir.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(engine_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_NAMES and not d.startswith("."))
        rel_dir = Path(dirpath).relative_to(engine_dir)
        for fname in sorted(filenames):
            if fname in _SKIP_NAMES or fname.startswith("._") or fname.endswith(".pyc"):
                continue
            rel_posix = (rel_dir / fname).as_posix()
            found[rel_posix] = Path(dirpath) / fname
    return found


def _reconstruct_legacy_baseline(ws: Path, repo: Path, live_engine: Path) -> dict[str, dict[str, str]] | None:
    """Reconstruct ``managed-files`` baseline for a legacy workspace lacking ``.rsinfer/managed-files.json``.

    Only includes paths that actually exist in ``live_engine`` so files newly introduced by a newer
    core/package version are merged in cleanly instead of being mistaken for user deletions.
    """
    lock_prev = read_lockfile(ws)
    if lock_prev is None:
        return None
    core_engine = (repo / "engine").resolve()
    if not (core_engine / "framework.toml").is_file():
        return None
    existing_rels = set(_scan_existing_engine(live_engine))
    baseline: dict[str, dict[str, str]] = {}

    def _hash_tree(src_root: Path, owner_label: str) -> None:
        for dirpath, dirnames, filenames in os.walk(src_root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_NAMES and not d.startswith("."))
            rel_dir = Path(dirpath).relative_to(src_root)
            for fname in sorted(filenames):
                if fname in _SKIP_NAMES or fname.startswith("._") or fname.endswith(".pyc"):
                    continue
                rel_posix = (rel_dir / fname).as_posix()
                if rel_posix not in existing_rels:
                    continue
                src_file = Path(dirpath) / fname
                baseline[rel_posix] = {"owner": owner_label, "sha256": _sha256_file(src_file)}

    _hash_tree(core_engine, "rsinfer-core")
    top_dirs: set[str] = {p.split("/", 1)[0] for p in existing_rels if "/" in p}
    for lp in lock_prev.packages:
        if not (lp.root / "package.toml").is_file():
            return None
        pkg = load_package(lp.root)
        if pkg.units_dir.is_dir():
            _hash_tree(pkg.units_dir, pkg.name)
    ns_bytes = b'"""Assembled package namespace."""\n'
    ns_sha = hashlib.sha256(ns_bytes).hexdigest()
    for name in sorted(top_dirs):
        rel_init = f"{name}/__init__.py"
        if name.isidentifier() and rel_init in existing_rels and rel_init not in baseline:
            baseline[rel_init] = {"owner": "rsinfer-namespace", "sha256": ns_sha}
    return baseline


def _preserve_local_changes(
    source_ws: Path,
    repo: Path,
    staging_engine: Path,
    new_managed: dict[str, dict[str, str]],
    *,
    force_overwrite: bool,
) -> tuple[list[str], list[str]]:
    """3-way preserve non-conflicting local edits and untracked files from ``source_ws`` into ``staging_engine``.

    Returns ``(preserved_files, conflicts)``. Raises ``LocalConflictError`` if conflicts exist
    and ``force_overwrite`` is False.
    """
    live_engine = source_ws / "engine"
    if not live_engine.is_dir():
        return [], []
    try:
        prev_managed = _read_managed_files(source_ws)
    except WorkspaceError:
        if not force_overwrite:
            raise
        return [], []
    if not prev_managed:
        reconstructed = _reconstruct_legacy_baseline(source_ws, repo, live_engine)
        if reconstructed is None:
            if not force_overwrite:
                raise LocalConflictError([
                    f"existing {live_engine} has no managed-files baseline and cannot be safely migrated "
                    "(pass --force-overwrite to replace)"
                ])
            return [], []
        prev_managed = reconstructed

    current_files = _scan_existing_engine(live_engine)
    preserved: list[str] = []
    conflicts: list[str] = []

    # 1. Check previously managed files for local modifications or local deletions.
    for rel, prev_info in sorted(prev_managed.items()):
        cur_path = current_files.get(rel)
        new_info = new_managed.get(rel)
        if cur_path is None:
            # User deleted a managed file locally.
            if new_info is not None:
                if not force_overwrite:
                    conflicts.append(
                        f"engine/{rel}: deleted locally, but required by {new_info['owner']!r}"
                    )
            continue

        try:
            cur_sha = _sha256_file(cur_path)
        except OSError:
            # Broken symlink or unreadable file: treat as modified locally.
            cur_sha = ""
        if cur_sha == prev_info["sha256"]:
            continue  # Untouched by user; let candidate version take effect cleanly.
        if new_info is not None and cur_sha == new_info["sha256"]:
            continue  # Already identical to incoming candidate (e.g. direct edit through symlink).

        # User modified this managed file locally!
        if new_info is not None and new_info["sha256"] == prev_info["sha256"]:
            # Incoming package set did NOT change this file -> safe to preserve user's edit!
            dst = staging_engine / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if cur_path.is_symlink():
                os.symlink(os.readlink(cur_path), dst)
            else:
                shutil.copy2(cur_path, dst)
            preserved.append(rel)
        else:
            if not force_overwrite:
                reason = (
                    f"removed by updated package set (was {prev_info['owner']!r})"
                    if new_info is None
                    else f"updated by incoming package {new_info['owner']!r}"
                )
                conflicts.append(f"engine/{rel}: modified locally and {reason}")

    # 2. Check untracked user-added files (applies to BOTH copy and symlink modes!).
    for rel, cur_path in sorted(current_files.items()):
        if rel in prev_managed:
            continue
        new_info = new_managed.get(rel)
        if new_info is None:
            # Disjoint user-added file -> preserve automatically!
            dst = staging_engine / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if cur_path.is_symlink():
                os.symlink(os.readlink(cur_path), dst)
            else:
                shutil.copy2(cur_path, dst)
            preserved.append(rel)
        else:
            try:
                cur_sha = _sha256_file(cur_path)
            except OSError:
                cur_sha = ""
            if cur_sha != new_info["sha256"] and not force_overwrite:
                conflicts.append(
                    f"engine/{rel}: untracked local file collides with incoming package {new_info['owner']!r}"
                )

    if conflicts and not force_overwrite:
        raise LocalConflictError(conflicts)
    return preserved, conflicts


def _copy_package_bundle(pkg: PackageManifest, dst_dir: Path, *, packages_root: Path) -> None:
    """Copy a package's full directory into ``dst_dir``, strictly confined under ``packages_root``."""
    resolved_root = packages_root.resolve()
    resolved_dst = dst_dir.resolve()
    if resolved_dst == resolved_root or not resolved_dst.is_relative_to(resolved_root):
        raise WorkspaceError(
            f"refusing to copy package {pkg.name!r} outside {resolved_root}: {resolved_dst}"
        )
    try:
        ensure_no_symlinks_under(pkg.root, label=pkg.name)
    except ValueError as exc:
        raise WorkspaceError(str(exc)) from exc
    if resolved_dst.exists():
        shutil.rmtree(resolved_dst)
    shutil.copytree(
        pkg.root,
        resolved_dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "._*"),
    )
    _ensure_owner_writable(resolved_dst)
    for dirpath, dirnames, filenames in os.walk(resolved_dst):
        for d in dirnames:
            _ensure_owner_writable(Path(dirpath) / d)
        for f in filenames:
            _ensure_owner_writable(Path(dirpath) / f)


def _write_lockfile(
    target_dir: Path,
    *,
    repo_root: Path,
    mode: MaterializeMode,
    requested: Sequence[str],
    profile: TargetProfile,
    packages: Sequence[PackageManifest],
    embedded_roots: dict[str, tuple[str, str]] | None = None,
    origin_sources: dict[str, Path] | None = None,
    prev_locked: dict[str, LockedPackage] | None = None,
    allow_multiple_models: bool = False,
) -> Path:
    multi_flag = allow_multiple_models or sum(1 for p in packages if p.category == "model") > 1
    lines: list[str] = [
        "# Auto-generated by `rsinfer pkg`. Do not edit manually.",
        "[workspace]",
        f"rsinfer_version = {_toml_str(RSINFER_CORE_VERSION)}",
        f"repo_root = {_toml_str(str(repo_root.resolve()))}",
        f"mode = {_toml_str(mode)}",
        f"requested = {_toml_list(sorted(set(requested)))}",
    ]
    if multi_flag:
        lines.append("allow_multiple_models = true")
    lines += [
        "",
        "[profile]",
        f"rsinfer_version = {_toml_str(profile.rsinfer_version)}",
        f"python_version = {_toml_str(profile.python_version)}",
        f"os_name = {_toml_str(profile.os_name)}",
        f"device = {_toml_str(profile.device)}",
        f"arch = {_toml_str(profile.arch)}",
        f"cuda_version = {_toml_str(profile.cuda_version)}",
        f"runtimes = {_toml_list(sorted(profile.runtimes))}",
        "",
    ]
    for pkg in packages:
        origin = origin_sources.get(pkg.name) if origin_sources else None
        if embedded_roots and pkg.name in embedded_roots:
            root_str, recipe_str = embedded_roots[pkg.name]
            src_str = str((origin or pkg.root).resolve())
        else:
            root_str = str(pkg.root.resolve())
            recipe_str = str(pkg.recipe_path.resolve()) if pkg.recipe_path and pkg.recipe_path.is_file() else ""
            src_str = str((origin or pkg.root).resolve())
        digest = pkg.content_digest()
        prev_lp = prev_locked.get(pkg.name) if prev_locked else None
        if pkg.remote is not None:
            source_type = "registry"
            registry_url = pkg.remote.registry_url
            artifact_url = pkg.remote.artifact_url
            sha256 = pkg.remote.sha256
            prov_commit = pkg.remote.git_commit
        elif prev_lp is not None and prev_lp.digest == digest and prev_lp.source_type == "registry":
            source_type = prev_lp.source_type
            registry_url = prev_lp.registry_url
            artifact_url = prev_lp.artifact_url
            sha256 = prev_lp.sha256
            prov_commit = prev_lp.provenance_commit
        else:
            source_type = "local"
            registry_url = ""
            artifact_url = ""
            sha256 = ""
            prov_commit = ""
        lines += [
            "[[packages]]",
            f"name = {_toml_str(pkg.name)}",
            f"version = {_toml_str(pkg.version)}",
            f"category = {_toml_str(pkg.category)}",
            f"root = {_toml_str(root_str)}",
            f"source_root = {_toml_str(src_str)}",
            f"recipe = {_toml_str(recipe_str)}",
            f"units = {_toml_list(pkg.unit_ids())}",
            f"digest = {_toml_str(digest)}",
            f"source_type = {_toml_str(source_type)}",
        ]
        if registry_url:
            lines.append(f"registry_url = {_toml_str(registry_url)}")
        if artifact_url:
            lines.append(f"artifact_url = {_toml_str(artifact_url)}")
        if sha256:
            lines.append(f"sha256 = {_toml_str(sha256)}")
        if prov_commit:
            lines.append(f"provenance_commit = {_toml_str(prov_commit)}")
        lines.append("")
    lock_path = target_dir / LOCKFILE_NAME
    lock_path.write_text("\n".join(lines), encoding="utf-8")
    return lock_path


def _resolve_lock_path(ws: Path, raw: str) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (ws / p).resolve()


def read_lockfile_path(lock_path: Path) -> Lockfile:
    """Parse any ``rsinfer.lock.toml`` file into a :class:`Lockfile`."""
    lp = lock_path.resolve()
    if not lp.is_file():
        raise WorkspaceError(f"lockfile not found: {lock_path}")
    ws = lp.parent
    try:
        raw = tomllib.loads(lp.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise WorkspaceError(f"{lp}: corrupt lockfile TOML: {exc}") from exc
    except OSError as exc:
        raise WorkspaceError(f"{lp}: cannot read lockfile: {exc}") from exc
    ws_sec = raw.get("workspace") or {}
    prof = raw.get("profile") or {}
    if not isinstance(ws_sec, dict) or not isinstance(prof, dict):
        raise WorkspaceError(f"{lp}: [workspace] and [profile] must be tables")
    profile = TargetProfile(
        rsinfer_version=str(prof.get("rsinfer_version", RSINFER_CORE_VERSION)),
        python_version=str(prof.get("python_version", "")),
        os_name=str(prof.get("os_name", "")),
        device=str(prof.get("device", "cpu")),
        arch=str(prof.get("arch", "")),
        cuda_version=str(prof.get("cuda_version", "")),
        runtimes=frozenset(str(x) for x in prof.get("runtimes", ())),
    )
    pkgs: list[LockedPackage] = []
    for idx, entry in enumerate(raw.get("packages") or []):
        if not isinstance(entry, dict):
            raise WorkspaceError(f"{lp}: packages[{idx}] must be a table")
        if "name" not in entry or "version" not in entry:
            raise WorkspaceError(f"{lp}: packages[{idx}] missing required 'name' or 'version' field")
        try:
            pkg_name = validate_package_name(str(entry["name"]))
            pkg_ver = str(entry["version"]).strip()
            parse_version(pkg_ver)
            pkg_sha = validate_sha256(str(entry.get("sha256", "")), allow_empty=True)
        except ValueError as exc:
            raise WorkspaceError(f"{lp}: packages[{idx}]: {exc}") from exc
        src_type = str(entry.get("source_type", "local")).strip() or "local"
        art_url = str(entry.get("artifact_url", "")).strip()
        if src_type == "registry" and art_url and not art_url.lower().startswith(("http://", "https://")):
            raise WorkspaceError(f"{lp}: packages[{idx}]: disallowed artifact_url scheme {art_url!r}")
        pkg_root = _resolve_lock_path(ws, str(entry.get("root", ".")))
        recipe_raw = str(entry.get("recipe", "")).strip()
        recipe_resolved = _resolve_lock_path(ws, recipe_raw) if recipe_raw else None
        if recipe_resolved is not None and not recipe_resolved.is_relative_to(pkg_root):
            raise WorkspaceError(
                f"{lp}: packages[{idx}]: recipe {recipe_raw!r} resolves outside package root {pkg_root}"
            )
        src_raw = str(entry.get("source_root", "")).strip()
        pkgs.append(
            LockedPackage(
                name=pkg_name,
                version=pkg_ver,
                category=str(entry.get("category", "")),
                root=pkg_root,
                recipe=recipe_resolved,
                units=tuple(str(u) for u in entry.get("units", ())),
                digest=str(entry.get("digest", "")),
                source_root=Path(src_raw) if src_raw else None,
                source_type=src_type,
                registry_url=str(entry.get("registry_url", "")),
                artifact_url=art_url,
                sha256=pkg_sha,
                provenance_commit=str(entry.get("provenance_commit", "")),
            )
        )
    mode_raw = str(ws_sec.get("mode", "symlink"))
    mode: MaterializeMode = "copy" if mode_raw == "copy" else "symlink"
    multi = bool(ws_sec.get("allow_multiple_models", False)) or sum(1 for p in pkgs if p.category == "model") > 1
    return Lockfile(
        rsinfer_version=str(ws_sec.get("rsinfer_version", RSINFER_CORE_VERSION)),
        repo_root=Path(str(ws_sec.get("repo_root", ""))),
        mode=mode,
        requested=tuple(str(x) for x in ws_sec.get("requested", ())),
        profile=profile,
        packages=tuple(pkgs),
        allow_multiple_models=multi,
    )


def read_lockfile(workspace: Path) -> Lockfile | None:
    """Read ``<workspace>/rsinfer.lock.toml`` if present."""
    lock_path = workspace.resolve() / LOCKFILE_NAME
    if not lock_path.is_file():
        return None
    return read_lockfile_path(lock_path)


def locked_package_manifests(workspace: Path) -> dict[str, PackageManifest]:
    """Load ``PackageManifest`` objects for already-locked packages in ``workspace`` (self-contained fallback)."""
    lock = read_lockfile(workspace)
    if lock is None:
        return {}
    out: dict[str, PackageManifest] = {}
    for lp in lock.packages:
        if (lp.root / "package.toml").is_file():
            out[lp.name] = load_package(lp.root)
    return out


def _swap_committed_tree(ws: Path, staging: Path) -> None:
    """Commit staged ``engine/``, ``.rsinfer/``, and ``rsinfer.lock.toml`` with full rollback on error."""
    items = ("engine", _META_DIR, LOCKFILE_NAME)
    if not (staging / "engine").is_dir() or not (staging / _META_DIR).is_dir() or not (staging / LOCKFILE_NAME).is_file():
        raise WorkspaceError(f"refusing to commit incomplete staging candidate at {staging}")

    backup_root = Path(tempfile.mkdtemp(prefix=".candidate.backup.", dir=str(ws)))
    moved_old: list[str] = []
    moved_new: list[str] = []
    try:
        for name in items:
            live = ws / name
            if live.exists() or live.is_symlink():
                live.rename(backup_root / name)
                moved_old.append(name)
        for name in items:
            cand = staging / name
            if not (cand.exists() or cand.is_symlink()):
                raise WorkspaceError(f"staged candidate missing {name!r} during commit")
            cand.rename(ws / name)
            moved_new.append(name)
    except BaseException:
        for name in reversed(moved_new):
            p = ws / name
            if p.exists() or p.is_symlink():
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
        for name in reversed(moved_old):
            b = backup_root / name
            if b.exists() or b.is_symlink():
                b.rename(ws / name)
        shutil.rmtree(backup_root, ignore_errors=True)
        raise
    else:
        shutil.rmtree(backup_root, ignore_errors=True)


def _resolve_package_for_mode(
    pkg: PackageManifest,
    *,
    ws_meta: Path,
    mode: MaterializeMode,
    prev_sources: dict[str, Path],
) -> tuple[PackageManifest, MaterializeMode, bool]:
    """Ensure ``copy -> symlink`` switches never create dangling links into replaced ``.rsinfer/packages``."""
    if mode == "copy":
        return pkg, "copy", True
    if not pkg.root.resolve().is_relative_to(ws_meta):
        return pkg, "symlink", False
    # Package currently lives inside ws/.rsinfer/packages/<name>: try restoring its external source_root.
    src = prev_sources.get(pkg.name)
    if src is not None and (src / "package.toml").is_file() and not src.resolve().is_relative_to(ws_meta):
        candidate = load_package(src)
        if candidate.content_digest() == pkg.content_digest():
            return candidate, "symlink", False
    # External source no longer exists or diverged: keep embedded copy so workspace never breaks!
    return pkg, "copy", True


def assemble_workspace(
    workspace: Path,
    repo_root: Path,
    packages: Sequence[PackageManifest],
    profile: TargetProfile,
    *,
    mode: MaterializeMode = "symlink",
    requested: Sequence[str] = (),
    force_overwrite: bool = False,
    validator: Callable[[Path], Any] | None = None,
    preserve_from: Path | None = None,
    allow_multiple_models: bool = False,
    preserve_local: bool = True,
) -> Lockfile:
    """Transactionally assemble ``<workspace>/engine/`` from core ``engine/`` + ``packages``.

    Serializes writes per workspace via ``workspace_lock``, builds into a unique staging directory,
    preserves non-conflicting local edits/untracked files from ``preserve_from`` (default: ``workspace``),
    runs optional ``validator(staging_dir)`` BEFORE mutating live files, and commits only after
    validation passes.
    """
    ws = workspace.resolve()
    src_ws = preserve_from.resolve() if preserve_from is not None else ws
    repo = repo_root.resolve()
    core_engine = repo / "engine"
    if not (core_engine / "framework.toml").is_file():
        raise WorkspaceError(f"core engine not found at {core_engine}")

    _validate_no_overlap(ws, repo, packages)

    with workspace_lock(ws):
        try:
            lock_prev = read_lockfile(src_ws)
        except WorkspaceError:
            if not force_overwrite:
                raise
            lock_prev = None
        prev_sources: dict[str, Path] = {}
        prev_locked_map: dict[str, LockedPackage] = {}
        if lock_prev is not None:
            for lp in lock_prev.packages:
                prev_locked_map[lp.name] = lp
                if lp.source_root is not None:
                    prev_sources[lp.name] = lp.source_root

        ws_meta = (ws / _META_DIR).resolve()
        src_ws_meta = (src_ws / _META_DIR).resolve()
        staging = Path(tempfile.mkdtemp(prefix=".candidate.staging.", dir=str(ws)))
        staging_engine = staging / "engine"
        staging_meta = staging / _META_DIR
        staging_packages_root = staging_meta / _PACKAGES_SUBDIR
        staging_engine.mkdir(parents=True, exist_ok=True)
        staging_meta.mkdir(parents=True, exist_ok=True)

        file_owners: dict[str, str] = {}
        managed: dict[str, dict[str, str]] = {}
        embedded_roots: dict[str, tuple[str, str]] = {}
        origin_sources: dict[str, Path] = {}
        effective_packages: list[PackageManifest] = []
        try:
            _overlay_tree(
                core_engine,
                staging_engine,
                mode=mode,
                owner_label="rsinfer-core",
                file_owners=file_owners,
                managed=managed,
            )
            for pkg in packages:
                pkg_resolved = pkg.root.resolve()
                # Preserve original external source_root whenever a locked package is re-read
                # from .rsinfer/packages/<name>/ on subsequent incremental installs.
                if (pkg_resolved.is_relative_to(ws_meta) or pkg_resolved.is_relative_to(src_ws_meta)) and pkg.name in prev_sources:
                    origin_sources[pkg.name] = prev_sources[pkg.name]
                else:
                    origin_sources[pkg.name] = pkg_resolved
                eff_pkg, eff_mode, embed = _resolve_package_for_mode(
                    pkg, ws_meta=src_ws_meta, mode=mode, prev_sources=prev_sources
                )
                effective_packages.append(eff_pkg)
                if eff_pkg.units_dir.is_dir():
                    _overlay_tree(
                        eff_pkg.units_dir,
                        staging_engine,
                        mode=eff_mode,
                        owner_label=eff_pkg.name,
                        file_owners=file_owners,
                        managed=managed,
                    )
                if embed:
                    staging_packages_root.mkdir(parents=True, exist_ok=True)
                    rel_pkg_dir = f"{_META_DIR}/{_PACKAGES_SUBDIR}/{eff_pkg.name}"
                    _copy_package_bundle(eff_pkg, staging / rel_pkg_dir, packages_root=staging_packages_root)
                    rel_recipe = ""
                    if eff_pkg.recipe_path and eff_pkg.recipe_path.is_file():
                        rel_recipe = f"{rel_pkg_dir}/{eff_pkg.entry.recipe}"
                    embedded_roots[eff_pkg.name] = (rel_pkg_dir, rel_recipe)
            _ensure_namespace_inits(staging_engine, managed)
            if preserve_local:
                _preserve_local_changes(src_ws, repo, staging_engine, managed, force_overwrite=force_overwrite)

            (staging_meta / _MANAGED_FILE).write_text(
                json.dumps(managed, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            _write_lockfile(
                staging,
                repo_root=repo,
                mode=mode,
                requested=requested,
                profile=profile,
                packages=effective_packages,
                embedded_roots=embedded_roots or None,
                origin_sources=origin_sources,
                prev_locked=prev_locked_map,
                allow_multiple_models=allow_multiple_models,
            )

            if validator is not None:
                validator(staging)

            _swap_committed_tree(ws, staging)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        lock = read_lockfile(ws)
        assert lock is not None
        return lock


def init_workspace(
    workspace: Path,
    repo_root: Path,
    profile: TargetProfile,
    *,
    mode: MaterializeMode = "symlink",
    force_overwrite: bool = False,
) -> Lockfile:
    """Initialize a lean workspace with core ``engine/`` only (zero installed packages)."""
    return assemble_workspace(
        workspace,
        repo_root,
        (),
        profile,
        mode=mode,
        requested=(),
        force_overwrite=force_overwrite,
    )


def assemble_all_engine(
    target_dir: Path,
    repo_root: Path,
    *,
    mode: MaterializeMode = "symlink",
    exclude: Sequence[str] = (),
) -> Path:
    """Assemble core ``engine/`` plus all packages under ``repo_root / 'packages'`` (for tests/tools)."""
    excl = set(exclude)
    all_pkgs = [p for name, p in sorted(discover_packages([repo_root / "packages"]).items()) if name not in excl]
    assemble_workspace(
        target_dir,
        repo_root,
        all_pkgs,
        TargetProfile(device="cpu"),
        mode=mode,
        requested=[p.name for p in all_pkgs],
        force_overwrite=True,
    )
    return target_dir / "engine"


def default_registry_roots(repo_root: Path, extra: Sequence[Path] = ()) -> list[Path]:
    """Return registry roots in priority order: explicit ``--registry`` > ``RSINFER_PKG_PATH`` > ``repo/packages``."""
    roots: list[Path] = []
    for p in extra:
        roots.append(p.resolve())
    env_paths = os.environ.get("RSINFER_PKG_PATH", "")
    if env_paths:
        for item in env_paths.split(os.pathsep):
            if item.strip():
                roots.append(Path(item.strip()).resolve())
    roots.append((repo_root / "packages").resolve())
    return roots


def lockfile_dict(lock: Lockfile) -> dict[str, Any]:
    return {
        "rsinfer_version": lock.rsinfer_version,
        "repo_root": str(lock.repo_root),
        "mode": lock.mode,
        "requested": list(lock.requested),
        "allow_multiple_models": lock.allow_multiple_models,
        "profile": {
            "device": lock.profile.device,
            "arch": lock.profile.arch,
            "cuda_version": lock.profile.cuda_version,
            "python_version": lock.profile.python_version,
            "runtimes": sorted(lock.profile.runtimes),
        },
        "packages": [
            {
                "name": p.name,
                "version": p.version,
                "category": p.category,
                "units": list(p.units),
                "root": str(p.root),
                "recipe": str(p.recipe) if p.recipe else "",
                "digest": p.digest,
                "source_type": p.source_type,
                **({"registry_url": p.registry_url} if p.registry_url else {}),
                **({"artifact_url": p.artifact_url} if p.artifact_url else {}),
                **({"sha256": p.sha256} if p.sha256 else {}),
                **({"provenance_commit": p.provenance_commit} if p.provenance_commit else {}),
            }
            for p in lock.packages
        ],
    }


@dataclass(frozen=True)
class WorkspaceStatus:
    """Summary of local modifications inside an assembled workspace compared to its lockfile baseline."""

    workspace: Path
    lock: Lockfile
    modified_by_owner: dict[str, tuple[str, ...]]
    deleted_by_owner: dict[str, tuple[str, ...]]
    untracked_files: tuple[str, ...]

    @property
    def dirty(self) -> bool:
        return bool(self.modified_by_owner or self.deleted_by_owner or self.untracked_files)

    def modified_packages(self) -> frozenset[str]:
        pkg_names = {p.name for p in self.lock.packages}
        out = {o for o in self.modified_by_owner if o in pkg_names}
        out.update(o for o in self.deleted_by_owner if o in pkg_names)
        return frozenset(out)


def workspace_status(workspace: Path) -> WorkspaceStatus:
    """Inspect ``<workspace>/engine/`` against ``.rsinfer/managed-files.json``."""
    ws = workspace.resolve()
    lock = read_lockfile(ws)
    if lock is None:
        raise WorkspaceError(f"no {ws / LOCKFILE_NAME} found; run `rsinfer pkg init` or `rsinfer pkg install` first")
    live_engine = ws / "engine"
    prev_managed = _read_managed_files(ws)
    current_files = _scan_existing_engine(live_engine)
    mod: dict[str, list[str]] = {}
    deleted: dict[str, list[str]] = {}
    for rel, info in sorted(prev_managed.items()):
        owner = info.get("owner", "")
        cur_path = current_files.get(rel)
        if cur_path is None:
            deleted.setdefault(owner, []).append(rel)
            continue
        try:
            cur_sha = _sha256_file(cur_path)
        except OSError:
            cur_sha = ""
        if cur_sha != info.get("sha256", ""):
            mod.setdefault(owner, []).append(rel)
    untracked = tuple(sorted(rel for rel in current_files if rel not in prev_managed))
    return WorkspaceStatus(
        workspace=ws,
        lock=lock,
        modified_by_owner={k: tuple(v) for k, v in sorted(mod.items())},
        deleted_by_owner={k: tuple(v) for k, v in sorted(deleted.items())},
        untracked_files=untracked,
    )


@dataclass(frozen=True)
class ExportSummary:
    package: PackageManifest
    out_dir: Path
    exported_files: int
    modified_files: tuple[str, ...]
    added_files: tuple[str, ...]


def export_package_from_workspace(
    workspace: Path,
    package_name: str,
    out_dir: Path,
    *,
    version_override: str = "",
    force: bool = False,
) -> ExportSummary:
    """Export an installed package (merging live RSI edits from ``<ws>/engine/``) into a publishable directory."""
    from .registry import _rewrite_package_version_toml

    if version_override.strip():
        try:
            parse_version(version_override.strip())
        except ValueError as exc:
            raise WorkspaceError(str(exc)) from exc

    ws = workspace.resolve()
    status = workspace_status(ws)
    lp = next((p for p in status.lock.packages if p.name == package_name), None)
    if lp is None:
        installed = sorted(p.name for p in status.lock.packages)
        raise WorkspaceError(f"package {package_name!r} is not installed in {ws} (installed: {installed})")

    src_root = lp.root if (lp.root / PACKAGE_FILE).is_file() else lp.source_root
    if src_root is None or not (src_root / PACKAGE_FILE).is_file():
        raise WorkspaceError(f"cannot locate base package metadata for {package_name!r} (expected at {lp.root})")
    try:
        ensure_no_symlinks_under(src_root, label=package_name)
    except ValueError as exc:
        raise WorkspaceError(str(exc)) from exc
    base_pkg = load_package(src_root)

    dst = out_dir.resolve()
    if dst == ws or dst.is_relative_to(ws / "engine") or ws.is_relative_to(dst):
        raise WorkspaceError(f"export output directory {dst} must be separate from workspace {ws}")
    if dst.exists():
        if not force:
            raise WorkspaceError(f"export directory {dst} already exists; pass --force to overwrite")
        shutil.rmtree(dst)

    allowed_roots = [ws, src_root.resolve(), lp.root.resolve()]
    if lp.source_root is not None:
        allowed_roots.append(lp.source_root.resolve())

    def _safe_copy_live(live_file: Path, target: Path) -> None:
        if live_file.is_symlink():
            resolved = live_file.resolve()
            if not any(resolved.is_relative_to(ar) for ar in allowed_roots):
                raise WorkspaceError(f"refusing to export symlink {live_file} resolving outside workspace/package")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(live_file, target)
        _ensure_owner_writable(target)

    try:
        shutil.copytree(
            src_root,
            dst,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "._*"),
        )
        _ensure_owner_writable(dst)
        for dirpath, dirnames, filenames in os.walk(dst):
            for d in dirnames:
                _ensure_owner_writable(Path(dirpath) / d)
            for f in filenames:
                _ensure_owner_writable(Path(dirpath) / f)

        # Overlay live files owned by package_name from <ws>/engine/ into dst/<units_root>/.
        managed = _read_managed_files(ws)
        live_engine = ws / "engine"
        units_dst = dst / base_pkg.entry.units_root
        owned_rels = sorted(rel for rel, info in managed.items() if info.get("owner") == package_name)

        # Compute directories exclusively owned by this package (never shared namespace roots like
        # `layers` or `kernels` where sibling packages also live).
        other_dir_prefixes: set[str] = set()
        for rel, info in managed.items():
            if info.get("owner") == package_name:
                continue
            p = Path(rel).parent
            while p.as_posix() not in ("", "."):
                other_dir_prefixes.add(p.as_posix())
                p = p.parent
        exclusive_dirs = {
            Path(rel).parent.as_posix()
            for rel in owned_rels
            if Path(rel).parent.as_posix() not in ("", ".") and Path(rel).parent.as_posix() not in other_dir_prefixes
        }

        if units_dst.exists():
            shutil.rmtree(units_dst)
        units_dst.mkdir(parents=True, exist_ok=True)

        exported_count = 0
        for rel in owned_rels:
            live_file = live_engine / rel
            if not live_file.is_file():
                continue
            _safe_copy_live(live_file, units_dst / rel)
            exported_count += 1

        # Capture untracked files added inside this package's exclusive unit directories.
        added: list[str] = []
        for rel in status.untracked_files:
            rel_p = Path(rel)
            if any(rel == d or rel.startswith(d + "/") for d in exclusive_dirs):
                live_file = live_engine / rel_p
                if live_file.is_file():
                    _safe_copy_live(live_file, units_dst / rel_p)
                    added.append(rel)
                    exported_count += 1

        if version_override.strip():
            manifest_file = dst / PACKAGE_FILE
            patched = _rewrite_package_version_toml(manifest_file.read_text(encoding="utf-8"), version_override.strip())
            manifest_file.write_text(patched, encoding="utf-8")

        exported_pkg = load_package(dst)
    except BaseException:
        shutil.rmtree(dst, ignore_errors=True)
        raise

    return ExportSummary(
        package=exported_pkg,
        out_dir=dst,
        exported_files=exported_count,
        modified_files=status.modified_by_owner.get(package_name, ()),
        added_files=tuple(added),
    )
