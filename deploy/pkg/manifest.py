"""``package.toml`` manifest parser and monorepo/registry package discovery."""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import PACKAGE_FILE
from .versioning import parse_version, version_sort_key

CATEGORIES = frozenset({"model", "state", "layer", "kernel", "policy", "feature"})
_VALID_PKG_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_VALID_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
RESERVED_CORE_PREFIXES = ("core/", "unit/")
RESERVED_CORE_FILES = frozenset({"framework.toml"})


def validate_package_name(name: str) -> str:
    """Validate package name to prevent path traversal or invalid filesystem segments."""
    cleaned = name.strip()
    if not cleaned or not _VALID_PKG_NAME.match(cleaned) or ".." in cleaned:
        raise ValueError(
            f"invalid package name {name!r}; must match {_VALID_PKG_NAME.pattern} without '..'"
        )
    return cleaned


def validate_sha256(sha256: str, *, allow_empty: bool = False) -> str:
    """Validate a 64-character hexadecimal SHA-256 digest."""
    cleaned = sha256.strip().lower()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError("missing required SHA-256 digest")
    if not _VALID_SHA256.match(cleaned):
        raise ValueError(f"invalid SHA-256 digest {sha256!r}: expected 64 hex characters")
    return cleaned


def ensure_no_symlinks_under(
    root: Path,
    *,
    label: str,
    skip_dirs: frozenset[str] = frozenset({"__pycache__", ".git", ".pytest_cache"}),
) -> None:
    """Reject any file or directory symlinks anywhere under ``root`` (prevents exfiltration & dangling links)."""
    root_resolved = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in skip_dirs or d.startswith("."):
                continue
            dpath = Path(dirpath) / d
            if dpath.is_symlink():
                rel = dpath.relative_to(root_resolved).as_posix()
                raise ValueError(f"package {label!r} contains forbidden symlink directory {rel!r}")
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            if fname.startswith("._") or fname == ".DS_Store":
                continue
            fpath = Path(dirpath) / fname
            if fpath.is_symlink():
                rel = fpath.relative_to(root_resolved).as_posix()
                raise ValueError(f"package {label!r} contains forbidden symlink file {rel!r}")


def validate_package_tree(pkg_root: Path, units_root: str, *, pkg_name: str) -> None:
    """Ensure a package directory has no symlinks and does not write into reserved core engine paths."""
    ensure_no_symlinks_under(pkg_root, label=pkg_name)
    units_dir = (pkg_root / units_root).resolve()
    if not units_dir.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(units_dir, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__" and not d.startswith("."))
        rel_dir = Path(dirpath).relative_to(units_dir)
        for fname in sorted(filenames):
            if fname == ".DS_Store" or fname.startswith("._") or fname.endswith(".pyc"):
                continue
            rel_posix = (rel_dir / fname).as_posix()
            if rel_posix in RESERVED_CORE_FILES or rel_posix.startswith(RESERVED_CORE_PREFIXES):
                raise ValueError(
                    f"package {pkg_name!r} is forbidden from writing into reserved core path engine/{rel_posix}"
                )


@dataclass(frozen=True)
class CompatSpec:
    rsinfer: str = ">=0.1.0,<1.0.0"
    python: str = ">=3.12"
    devices: tuple[str, ...] = ("cpu", "cuda")
    archs: tuple[str, ...] = ()
    cuda: str = ""
    python_packages: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProvidesSpec:
    services: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    models: tuple[str, ...] = ()


@dataclass(frozen=True)
class RequiresSpec:
    packages: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()


@dataclass(frozen=True)
class RecommendsSpec:
    packages: tuple[str, ...] = ()


@dataclass(frozen=True)
class EntrySpec:
    units_root: str = "units"
    recipe: str = ""


@dataclass(frozen=True)
class VerifySpec:
    pytest: tuple[str, ...] = ()


@dataclass(frozen=True)
class AdaptSpec:
    design: str = ""
    notes: str = ""


@dataclass(frozen=True)
class RemoteOrigin:
    """Metadata describing a package release hosted on an HTTP RSInfer Package Registry."""

    registry_url: str
    artifact_url: str
    sha256: str
    variant_key: str = ""
    publisher: str = ""
    published_at: str = ""
    git_repo: str = ""
    git_branch: str = ""
    git_commit: str = ""
    yanked: bool = False
    yank_reason: str = ""


@dataclass(frozen=True)
class PackageManifest:
    name: str
    version: str
    category: str
    description: str
    root: Path
    tags: tuple[str, ...] = ()
    compat: CompatSpec = field(default_factory=CompatSpec)
    provides: ProvidesSpec = field(default_factory=ProvidesSpec)
    requires: RequiresSpec = field(default_factory=RequiresSpec)
    recommends: RecommendsSpec = field(default_factory=RecommendsSpec)
    entry: EntrySpec = field(default_factory=EntrySpec)
    verify: VerifySpec = field(default_factory=VerifySpec)
    adapt: AdaptSpec = field(default_factory=AdaptSpec)
    remote: RemoteOrigin | None = None
    _cached_units: tuple[str, ...] | None = None
    _cached_service_roles: tuple[tuple[str, str, str], ...] | None = None
    _cached_digest: str = ""

    @property
    def units_dir(self) -> Path:
        return self.root / self.entry.units_root

    @property
    def recipe_path(self) -> Path | None:
        return (self.root / self.entry.recipe) if self.entry.recipe else None

    @property
    def design_path(self) -> Path | None:
        return (self.root / self.adapt.design) if self.adapt.design else None

    def unit_ids(self) -> tuple[str, ...]:
        """Unit IDs declared by ``unit.toml`` files inside this package's ``units_dir``."""
        if not self.units_dir.is_dir():
            return self._cached_units if self._cached_units is not None else ()
        ids: list[str] = []
        for path in sorted(self.units_dir.rglob("unit.toml")):
            try:
                data = tomllib.loads(path.read_text(encoding="utf-8"))
            except tomllib.TOMLDecodeError as exc:
                raise ValueError(f"{path}: invalid unit.toml: {exc}") from exc
            uid = str(data.get("unit", {}).get("id", ""))
            if uid:
                ids.append(uid)
        return tuple(ids)

    def unit_service_roles(self) -> tuple[tuple[str, str, str], ...]:
        """Return ``(unit_id, role, service)`` triples declared by all units in this package."""
        if not self.units_dir.is_dir():
            return self._cached_service_roles if self._cached_service_roles is not None else ()
        out: list[tuple[str, str, str]] = []
        for path in sorted(self.units_dir.rglob("unit.toml")):
            try:
                data = tomllib.loads(path.read_text(encoding="utf-8"))
            except tomllib.TOMLDecodeError as exc:
                raise ValueError(f"{path}: invalid unit.toml: {exc}") from exc
            unit_sec = data.get("unit") or {}
            uid = str(unit_sec.get("id", ""))
            roles = [str(r) for r in (unit_sec.get("process") or ())]
            svcs = [str(s) for s in ((data.get("provides") or {}).get("services") or ())]
            for role in roles:
                for svc in svcs:
                    out.append((uid, role, svc))
        return tuple(out)

    def content_digest(self) -> str:
        """Deterministic SHA-256 digest of ``package.toml``, optional recipe, and all unit files."""
        if not (self.root / PACKAGE_FILE).is_file() and self._cached_digest:
            return self._cached_digest
        h = hashlib.sha256()
        files: list[Path] = [self.root / PACKAGE_FILE]
        if self.recipe_path and (self.recipe_path.is_symlink() or self.recipe_path.is_file()):
            if self.recipe_path.is_symlink():
                raise ValueError(f"package {self.name!r} contains forbidden symlink recipe {self.entry.recipe!r}")
            files.append(self.recipe_path)
        if self.units_dir.is_dir():
            for p in sorted(self.units_dir.rglob("*")):
                if "__pycache__" in p.parts or p.name.startswith("._"):
                    continue
                if p.is_symlink():
                    rel = p.relative_to(self.root).as_posix()
                    raise ValueError(f"package {self.name!r} contains forbidden symlink {rel!r}")
                if p.is_file():
                    files.append(p)
        for f in files:
            rel = f.relative_to(self.root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(f.read_bytes())
            h.update(b"\0")
        return h.hexdigest()[:16]


def _tuple_str(section: dict[str, Any], key: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    raw = section.get(key)
    if raw is None:
        return default
    return tuple(str(x) for x in raw)


def _ensure_contained_relpath(root: Path, rel: str, *, field_name: str, manifest_file: Path) -> str:
    """Validate that relative package path ``rel`` does not escape ``root`` via ``..`` or absolute paths."""
    cleaned = rel.strip()
    if not cleaned:
        return ""
    p = Path(cleaned)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"{manifest_file}: {field_name}={cleaned!r} must be a relative path inside {root}")
    resolved = (root / p).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{manifest_file}: {field_name}={cleaned!r} resolves outside package root {root}")
    return cleaned


def load_package(path: Path) -> PackageManifest:
    """Parse one ``package.toml`` (accepts either the file or its containing directory)."""
    manifest_file = path / PACKAGE_FILE if path.is_dir() else path
    root = manifest_file.parent.resolve()
    try:
        raw = tomllib.loads(manifest_file.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{manifest_file}: invalid TOML: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"{manifest_file}: cannot read manifest: {exc}") from exc
    pkg = raw.get("package") or {}
    name = str(pkg.get("name", "")).strip()
    version = str(pkg.get("version", "")).strip()
    category = str(pkg.get("category", "")).strip()
    if not name or not version:
        raise ValueError(f"{manifest_file}: [package] requires non-empty name and version")
    if not _VALID_PKG_NAME.match(name) or ".." in name:
        raise ValueError(
            f"{manifest_file}: invalid package name {name!r}; must match {_VALID_PKG_NAME.pattern} without '..'"
        )
    try:
        parse_version(version)
    except ValueError as exc:
        raise ValueError(f"{manifest_file}: {exc}") from exc
    if category not in CATEGORIES:
        raise ValueError(f"{manifest_file}: invalid category {category!r}; expected one of {sorted(CATEGORIES)}")

    compat_raw = raw.get("compat") or {}
    compat = CompatSpec(
        rsinfer=str(compat_raw.get("rsinfer", ">=0.1.0,<1.0.0")),
        python=str(compat_raw.get("python", ">=3.12")),
        devices=_tuple_str(compat_raw, "devices", ("cpu", "cuda")),
        archs=_tuple_str(compat_raw, "archs", ()),
        cuda=str(compat_raw.get("cuda", "")).strip(),
        python_packages=_tuple_str(compat_raw, "python_packages", ()),
    )
    provides_raw = raw.get("provides") or {}
    provides = ProvidesSpec(
        services=_tuple_str(provides_raw, "services"),
        capabilities=_tuple_str(provides_raw, "capabilities"),
        models=_tuple_str(provides_raw, "models"),
    )
    requires_raw = raw.get("requires") or {}
    requires = RequiresSpec(
        packages=_tuple_str(requires_raw, "packages"),
        capabilities=_tuple_str(requires_raw, "capabilities"),
    )
    recommends_raw = raw.get("recommends") or {}
    recommends = RecommendsSpec(packages=_tuple_str(recommends_raw, "packages"))
    entry_raw = raw.get("entry") or {}
    units_root = _ensure_contained_relpath(
        root, str(entry_raw.get("units_root", "units")), field_name="[entry].units_root", manifest_file=manifest_file
    ) or "units"
    recipe_rel = _ensure_contained_relpath(
        root, str(entry_raw.get("recipe", "")), field_name="[entry].recipe", manifest_file=manifest_file
    )
    entry = EntrySpec(units_root=units_root, recipe=recipe_rel)
    verify_raw = raw.get("verify") or {}
    pytest_rels = tuple(
        _ensure_contained_relpath(root, item, field_name="[verify].pytest", manifest_file=manifest_file)
        for item in _tuple_str(verify_raw, "pytest")
        if item.strip()
    )
    verify = VerifySpec(pytest=pytest_rels)
    adapt_raw = raw.get("adapt") or {}
    design_rel = _ensure_contained_relpath(
        root, str(adapt_raw.get("design", "")), field_name="[adapt].design", manifest_file=manifest_file
    )
    adapt = AdaptSpec(
        design=design_rel,
        notes=str(adapt_raw.get("notes", "")),
    )
    return PackageManifest(
        name=name,
        version=version,
        category=category,
        description=str(pkg.get("description", "")).strip(),
        root=root,
        tags=_tuple_str(pkg, "tags"),
        compat=compat,
        provides=provides,
        requires=requires,
        recommends=recommends,
        entry=entry,
        verify=verify,
        adapt=adapt,
    )


def discover_variants(roots: Sequence[Path]) -> dict[str, tuple[PackageManifest, ...]]:
    """Scan package registry roots in priority order, preserving multi-variant hardware builds.

    Earlier roots take priority over later roots (e.g. explicit ``--registry`` overrides built-in
    ``packages/``). Duplicate identical builds within the same root raise ``ValueError``.
    """
    grouped: dict[str, list[PackageManifest]] = {}
    seen_roots: set[Path] = set()
    for root in roots:
        resolved_root = root.resolve()
        if resolved_root in seen_roots or not resolved_root.is_dir():
            continue
        seen_roots.add(resolved_root)
        in_root_keys: dict[tuple[str, str, tuple[str, ...], str], Path] = {}
        root_grouped: dict[str, list[PackageManifest]] = {}
        for manifest_file in sorted(resolved_root.rglob(PACKAGE_FILE)):
            rel_parts = manifest_file.relative_to(resolved_root).parts
            if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
                continue
            try:
                pkg = load_package(manifest_file)
            except ValueError as exc:
                print(f"warning: skipping invalid package manifest: {exc}", file=sys.stderr)
                continue
            key = (pkg.name, pkg.version, tuple(a.lower() for a in pkg.compat.archs), pkg.compat.cuda)
            if key in in_root_keys:
                raise ValueError(
                    f"duplicate package {pkg.name!r} in {in_root_keys[key]} and {pkg.root}"
                )
            in_root_keys[key] = pkg.root
            root_grouped.setdefault(pkg.name, []).append(pkg)
        for name, items in root_grouped.items():
            items.sort(key=lambda p: (version_sort_key(p.version), str(p.root)), reverse=True)
            existing_paths = {p.root for p in grouped.get(name, ())}
            for pkg in items:
                if pkg.root not in existing_paths:
                    grouped.setdefault(name, []).append(pkg)
                    existing_paths.add(pkg.root)
    return {name: tuple(items) for name, items in grouped.items()}


def discover_packages(roots: Sequence[Path]) -> dict[str, PackageManifest]:
    """Return the highest-priority ``PackageManifest`` per package name across ``roots``."""
    return {name: items[0] for name, items in discover_variants(roots).items()}


def search_packages(
    packages: dict[str, PackageManifest] | dict[str, tuple[PackageManifest, ...]],
    query: str,
    *,
    category: str = "",
) -> list[PackageManifest]:
    """Case-insensitive substring search over package name, description, tags, models, and capabilities."""
    q = query.strip().lower()
    flat: list[PackageManifest] = []
    for val in packages.values():
        if isinstance(val, tuple):
            flat.extend(val)
        else:
            flat.append(val)
    out: list[PackageManifest] = []
    # Group by (category, name) and sort versions descending (non-yanked first) while preserving registry priority order.
    grouped_rows: dict[tuple[str, str], list[tuple[int, PackageManifest]]] = {}
    for idx, pkg in enumerate(flat):
        grouped_rows.setdefault((pkg.category, pkg.name), []).append((idx, pkg))
    ordered_flat: list[PackageManifest] = []
    for key in sorted(grouped_rows):
        rows_for_pkg = grouped_rows[key]
        rows_for_pkg.sort(key=lambda item: item[0])
        rows_for_pkg.sort(
            key=lambda item: (
                0 if (item[1].remote is not None and item[1].remote.yanked) else 1,
                version_sort_key(item[1].version),
            ),
            reverse=True,
        )
        ordered_flat.extend(p for _, p in rows_for_pkg)
    for pkg in ordered_flat:
        if category and pkg.category != category:
            continue
        if not q:
            out.append(pkg)
            continue
        haystack = " ".join((
            pkg.name,
            pkg.category,
            pkg.description,
            *pkg.tags,
            *pkg.provides.models,
            *pkg.provides.capabilities,
            *pkg.provides.services,
            *pkg.compat.archs,
            pkg.compat.cuda,
        )).lower()
        if q in haystack:
            out.append(pkg)
    return out
