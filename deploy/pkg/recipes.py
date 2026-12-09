"""Dynamic model recipe discovery from installed workspaces or monorepo ``packages/``.

Replaces hardcoded ``from deploy.models import ds1017, qwen38`` in ``deploy/rsinfer.py``.
"""

from __future__ import annotations

import importlib.util
import types
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .manifest import PackageManifest, discover_packages
from .registry import RegistryError, configured_registries, fetch_remote_variants, is_http_registry
from .workspace import WorkspaceError, default_registry_roots, read_lockfile


@dataclass(frozen=True)
class RecipeEntry:
    package_name: str
    recipe_path: Path
    module: types.ModuleType


def _load_module_from_path(package_name: str, recipe_path: Path) -> types.ModuleType:
    mod_name = f"rsinfer_pkg_recipe_{package_name.replace('-', '_').replace('.', '_')}"
    spec = importlib.util.spec_from_file_location(mod_name, str(recipe_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load recipe module from {recipe_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def discover_recipes(
    *,
    workspace: Path | None = None,
    repo_root: Path,
    extra_registries: Sequence[Path] = (),
) -> list[RecipeEntry]:
    """Discover model recipes from an installed workspace's lockfile, or all packages in monorepo mode."""
    entries: list[RecipeEntry] = []
    if workspace is not None:
        try:
            lock = read_lockfile(workspace)
        except WorkspaceError:
            return entries
        if lock is not None:
            for lp in lock.packages:
                if lp.recipe is not None and lp.recipe.is_file():
                    entries.append(RecipeEntry(lp.name, lp.recipe, _load_module_from_path(lp.name, lp.recipe)))
            return entries

    registry = discover_packages(default_registry_roots(repo_root, extra_registries))
    for pkg in sorted(registry.values(), key=lambda p: p.name):
        if pkg.recipe_path is not None and pkg.recipe_path.is_file():
            entries.append(RecipeEntry(pkg.name, pkg.recipe_path, _load_module_from_path(pkg.name, pkg.recipe_path)))
    return entries


def load_recipe(name: str, repo_root: Path, *, extra_registries: Sequence[Path] = ()) -> types.ModuleType:
    """Load a single model recipe by package or recipe name (e.g. ``'qwen38'``, ``'ds1017'``)."""
    for entry in discover_recipes(workspace=repo_root, repo_root=repo_root, extra_registries=extra_registries):
        if getattr(entry.module, "NAME", "") == name or entry.package_name == name:
            return entry.module
    registry = discover_packages(default_registry_roots(repo_root, extra_registries))
    pkg: PackageManifest | None = registry.get(name)
    if pkg is not None and pkg.recipe_path is not None and pkg.recipe_path.is_file():
        return _load_module_from_path(pkg.name, pkg.recipe_path)
    for entry in discover_recipes(repo_root=repo_root, extra_registries=extra_registries):
        if getattr(entry.module, "NAME", "") == name or entry.package_name == name:
            return entry.module
    raise KeyError(f"no recipe found for model package {name!r}")


def _suggest_registry_model_package(cfg: dict[str, Any], repo_root: Path | None) -> str:
    """Look up a matching model package in local or configured HTTP registries for actionable hints."""
    if repo_root is not None:
        for cand in discover_recipes(repo_root=repo_root):
            if cand.module.matches(cfg):
                return cand.package_name
    archs = {str(a) for a in (cfg.get("architectures") or ())}
    model_type = str(cfg.get("model_type") or "")
    for reg_spec in configured_registries():
        try:
            if is_http_registry(reg_spec):
                variants_map = fetch_remote_variants(reg_spec, timeout_s=5.0)
                candidates = [vs[0] for vs in variants_map.values() if vs]
            else:
                candidates = list(discover_packages([Path(reg_spec).expanduser().resolve()]).values())
        except (RegistryError, OSError, ValueError):
            continue
        for pkg in sorted(candidates, key=lambda p: p.name):
            if pkg.category != "model":
                continue
            if archs and archs.intersection(pkg.provides.models):
                return pkg.name
            if model_type and model_type.lower() in " ".join((pkg.name, *pkg.tags, *pkg.provides.models)).lower():
                return pkg.name
    return ""


def recipe_for_config(
    cfg: dict[str, Any],
    recipes: Sequence[RecipeEntry],
    *,
    repo_root: Path | None = None,
) -> RecipeEntry:
    """Find the installed recipe matching HF ``config.json``; suggest ``rsinfer pkg install`` if missing."""
    for entry in recipes:
        if entry.module.matches(cfg):
            return entry
    kinds = cfg.get("architectures") or cfg.get("model_type")
    known = [getattr(r.module, "NAME", r.package_name) for r in recipes]
    suggested = _suggest_registry_model_package(cfg, repo_root)
    if suggested:
        hint = (
            f" (available in registry: install with `rsinfer pkg install {suggested} -w ./ws` "
            "and serve with `--workspace ./ws`)"
        )
    elif not configured_registries():
        hint = (
            " (no package registry configured; run "
            "`rsinfer pkg config set-registry https://open-agent-infra.github.io/rsinfer-packages`, "
            "then `rsinfer pkg install <model-pkg> -w ./ws` and serve with `--workspace ./ws`)"
        )
    else:
        hint = (
            " (install a matching model package into a workspace with "
            "`rsinfer pkg install <model-pkg> -w ./ws` and serve with `--workspace ./ws`)"
        )
    raise SystemExit(
        f"no installed model recipe serves {kinds}: installed are {known}{hint}"
    )
