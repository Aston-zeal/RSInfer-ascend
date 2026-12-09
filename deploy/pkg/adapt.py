"""Tier-2 near-match Agent adaptation scaffold (``rsinfer pkg adapt``).

When no exact-match package exists for the user's hardware/runtime (e.g. a package supports
``sm100`` and the user targets ``sm103``), copies the nearest package into an isolated workspace
along with ``adapt_plan.json`` and ``ADAPT_PROMPT.md`` so an RSI coding agent can port it cleanly
and validate against Gate 0-3.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .env import TargetProfile, check_compat
from .manifest import PackageManifest, ensure_no_symlinks_under


def cli_prefix(repo_root: Path) -> str:
    """Return a directly runnable CLI invocation prefix using the current Python and ``deploy/rsinfer.py``."""
    return f"{shlex.quote(sys.executable)} {shlex.quote(str((repo_root / 'deploy' / 'rsinfer.py').resolve()))}"


def profile_cli_flags(profile: TargetProfile) -> list[str]:
    """Return shell-quoted CLI flags reproducing ``profile`` exactly (including runtimes)."""
    flags = ["--device", shlex.quote(profile.device)]
    if profile.arch:
        flags.extend(["--arch", shlex.quote(profile.arch)])
    if profile.cuda_version:
        flags.extend(["--cuda", shlex.quote(profile.cuda_version)])
    flags.append("--no-probe-runtimes")
    for rt in sorted(profile.runtimes):
        flags.extend(["--with-runtime", shlex.quote(rt)])
    return flags


@dataclass(frozen=True)
class AdaptScaffold:
    out_dir: Path
    source_package: PackageManifest
    plan_path: Path
    prompt_path: Path
    reasons: tuple[str, ...]
    score: float


def create_adapt_scaffold(
    pkg: PackageManifest,
    profile: TargetProfile,
    out_dir: Path,
    repo_root: Path,
    *,
    force: bool = False,
    base_workspace: Path | None = None,
    verify_companions: Sequence[str] = (),
    registries: Sequence[Path | str] = (),
    no_recommends: bool = False,
    allow_multiple_models: bool = False,
    no_builtin: bool = False,
    offline: bool = False,
) -> AdaptScaffold:
    """Create a self-contained adaptation scaffold for porting ``pkg`` to ``profile``.

    Refuses to overwrite an existing ``<out_dir>/<pkg.name>`` directory unless ``force=True``,
    so repeated invocations never erase in-progress agent edits.
    """
    ensure_no_symlinks_under(pkg.root, label=pkg.name)
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pkg_dst = out / pkg.name
    if pkg_dst.exists():
        if not force:
            raise FileExistsError(
                f"adaptation directory {pkg_dst} already exists; pass --force to overwrite existing edits"
            )
        shutil.rmtree(pkg_dst)
    shutil.copytree(
        pkg.root,
        pkg_dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "._*"),
    )
    for dirpath, _, filenames in os.walk(pkg_dst):
        for fname in filenames:
            fp = Path(dirpath) / fname
            try:
                fp.chmod(fp.stat().st_mode | stat.S_IWUSR)
            except OSError:
                pass

    compat = check_compat(pkg, profile)
    design_text = ""
    if pkg.design_path and pkg.design_path.is_file():
        design_text = pkg.design_path.read_text(encoding="utf-8").strip()

    extra_flags: list[str] = []
    base_ws_resolved: Path | None = None
    if base_workspace is not None and (base_workspace.resolve() / "rsinfer.lock.toml").is_file():
        base_ws_resolved = base_workspace.resolve()
        extra_flags.extend(["--base-workspace", shlex.quote(str(base_ws_resolved))])
    for reg_entry in registries:
        reg_str = str(reg_entry)
        if reg_str.lower().startswith(("http://", "https://")):
            extra_flags.extend(["--registry", shlex.quote(reg_str)])
        else:
            extra_flags.extend(["--registry", shlex.quote(str(Path(reg_str).resolve()))])
    if no_recommends:
        extra_flags.append("--no-recommends")
    if allow_multiple_models:
        extra_flags.append("--allow-multiple-models")
    if no_builtin:
        extra_flags.append("--no-builtin")
    if offline:
        extra_flags.append("--offline")
    flags_str = " ".join([*extra_flags, *profile_cli_flags(profile)])
    entry = cli_prefix(repo_root)
    ws_dir = out / "ws"
    install_targets = " ".join([*(shlex.quote(c) for c in verify_companions), shlex.quote(str(pkg_dst))])

    plan_data = {
        "source_package": {
            "name": pkg.name,
            "version": pkg.version,
            "category": pkg.category,
            "root": str(pkg.root),
            "units": list(pkg.unit_ids()),
            "provides_services": list(pkg.provides.services),
            "provides_capabilities": list(pkg.provides.capabilities),
            "compat": {
                "rsinfer": pkg.compat.rsinfer,
                "devices": list(pkg.compat.devices),
                "archs": list(pkg.compat.archs),
                "cuda": pkg.compat.cuda,
                "python_packages": list(pkg.compat.python_packages),
            },
        },
        "target_profile": {
            "rsinfer_version": profile.rsinfer_version,
            "python_version": profile.python_version,
            "device": profile.device,
            "arch": profile.arch,
            "cuda_version": profile.cuda_version,
            "runtimes": sorted(profile.runtimes),
        },
        "compatibility_diff": {
            "exact_match": compat.compatible,
            "near_match_score": compat.near_match_score,
            "reasons": list(compat.reasons),
        },
        "scaffold_package_dir": str(pkg_dst),
        "base_workspace": str(base_ws_resolved) if base_ws_resolved is not None else "",
        "verify_companions": list(verify_companions),
        "verify_commands": [
            f"{entry} pkg install {install_targets} --workspace {shlex.quote(str(ws_dir))} {flags_str}",
            f"{entry} pkg verify --workspace {shlex.quote(str(ws_dir))} --pyright --pytest",
        ],
        "publish_command": f"{entry} pkg publish {shlex.quote(str(pkg_dst))} --version <new-version>",
        "repo_root": str(repo_root.resolve()),
    }
    plan_path = out / "adapt_plan.json"
    plan_path.write_text(json.dumps(plan_data, indent=2) + "\n", encoding="utf-8")

    prompt_lines = [
        f"# Adaptation Task: Port `{pkg.name}@{pkg.version}` to `{profile.summary()}`",
        "",
        "## Compatibility Gap (Why Tier-1 Exact Install Stopped)",
        *(f"- {r}" for r in (compat.reasons or ("Exact match already satisfied; customizing package.",))),
        "",
        "## Source Package Scaffold",
        f"- Editable copy: `{pkg_dst}`",
        f"- Units owned: `{', '.join(pkg.unit_ids()) or '(library only)'}`",
        f"- Notes: {pkg.adapt.notes or pkg.description}",
        "",
        "## Design Context",
        design_text or "(No DESIGN.md provided; inspect `package.toml` and `units/`.)",
        "",
        "## Instructions for the Adaptation Agent",
        "1. Edit ONLY inside the package directory above (do not touch `engine/framework.toml` or core framework).",
        f"2. Update `{pkg_dst / 'package.toml'}` `[compat]` to declare support for `{profile.device}`"
        + (f" / `{profile.arch}`" if profile.arch else "") + " once adapted.",
        "3. Preserve all RSInfer unit contracts (`[provides]`, `[requires]`, `[reads]`, zero cross-unit imports).",
        "4. Verify numerical parity against `kernels-reference` (or model reference tests) and pass all gates:",
        "```sh",
        *plan_data["verify_commands"],
        "```",
        "5. Once verified, bump version and publish to your HTTP registry:",
        "```sh",
        str(plan_data["publish_command"]),
        "```",
        "",
    ]
    prompt_path = out / "ADAPT_PROMPT.md"
    prompt_path.write_text("\n".join(prompt_lines), encoding="utf-8")
    return AdaptScaffold(
        out_dir=out,
        source_package=pkg,
        plan_path=plan_path,
        prompt_path=prompt_path,
        reasons=compat.reasons,
        score=compat.near_match_score,
    )
