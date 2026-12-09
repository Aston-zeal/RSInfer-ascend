"""Capability-based dependency resolver with Tier-1 exact matching and Tier-2 near-match diagnosis."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import difflib

from .env import CompatCheck, TargetProfile, check_compat
from .manifest import PackageManifest
from .versioning import (
    is_exact_pin,
    is_prerelease,
    parse_requirement,
    specifier_allows_prerelease,
    version_matches,
    version_sort_key,
)


@dataclass(frozen=True)
class SkippedRecommend:
    package: str
    reasons: tuple[str, ...]
    near_match_score: float


@dataclass(frozen=True)
class NearMatchCandidate:
    requested: str
    package: PackageManifest
    reasons: tuple[str, ...]
    score: float


@dataclass(frozen=True)
class ResolveResult:
    ok: bool
    packages: tuple[PackageManifest, ...] = ()
    skipped_recommends: tuple[SkippedRecommend, ...] = ()
    errors: tuple[str, ...] = ()
    near_matches: tuple[NearMatchCandidate, ...] = ()
    warnings: tuple[str, ...] = ()


def _parse_req(spec: str) -> tuple[str, str]:
    """Split ``name[@version]`` or PEP 440 ``name==ver`` / ``name>=a,<b`` into ``(name, spec)``."""
    return parse_requirement(spec)


def _is_yanked(pkg: PackageManifest) -> bool:
    return pkg.remote is not None and pkg.remote.yanked


def _combine_specs(a: str, b: str) -> str:
    """Merge comma-separated version clauses while preserving order and removing exact duplicates."""
    seen: set[str] = set()
    parts: list[str] = []
    for raw in (a, b):
        if not raw:
            continue
        for clause in raw.split(","):
            c = clause.strip()
            if c and c not in seen:
                seen.add(c)
                parts.append(c)
    return ",".join(parts)


def _normalize_registry(
    registry: Mapping[str, PackageManifest] | Mapping[str, Sequence[PackageManifest]],
) -> dict[str, tuple[PackageManifest, ...]]:
    out: dict[str, tuple[PackageManifest, ...]] = {}
    for name, val in registry.items():
        if isinstance(val, PackageManifest):
            out[name] = (val,)
        else:
            items = tuple(val)
            if items:
                out[name] = items
    return out


def _select_variant(
    variants: Sequence[PackageManifest],
    profile: TargetProfile,
    *,
    version: str = "",
    allow_prerelease: bool = False,
) -> tuple[PackageManifest | None, CompatCheck | None]:
    """Pick the best variant for ``profile``, respecting registry priority order and PEP 440 specs."""
    exact_pin = is_exact_pin(version)
    allow_pre = allow_prerelease or specifier_allows_prerelease(version)
    filtered = [
        p
        for p in variants
        if version_matches(p.version, version)
        and (exact_pin is not None or not _is_yanked(p))
        and (allow_pre or not is_prerelease(p.version))
    ]
    if not filtered:
        return None, None
    # Highest compatible version wins across registries; for identical (name, version),
    # hardware-specific builds beat generic builds and earlier registries win ties.
    compat_hits: list[tuple[int, int, PackageManifest, CompatCheck]] = []
    near_hits: list[tuple[float, int, PackageManifest, CompatCheck]] = []
    for idx, pkg in enumerate(filtered):
        chk = check_compat(pkg, profile)
        if chk.compatible:
            specificity = 0 if (pkg.compat.archs or pkg.compat.cuda) else 1
            compat_hits.append((idx, specificity, pkg, chk))
        else:
            near_hits.append((chk.near_match_score, -idx, pkg, chk))
    if compat_hits:
        compat_hits.sort(key=lambda item: (item[1], item[0]))
        compat_hits.sort(key=lambda item: version_sort_key(item[2].version), reverse=True)
        _, _, pkg, chk = compat_hits[0]
        return pkg, chk
    near_hits.sort(key=lambda item: (-item[0], -item[1]))
    _, _, best_pkg, best_chk = near_hits[0]
    return best_pkg, best_chk


def resolve_packages(
    requested: Sequence[str],
    registry: Mapping[str, PackageManifest] | Mapping[str, Sequence[PackageManifest]],
    profile: TargetProfile,
    *,
    existing: Sequence[str] = (),
    include_recommends: bool = True,
    allow_multiple_models: bool = False,
    allow_prerelease: bool = False,
    has_registries: bool | None = None,
) -> ResolveResult:
    """Resolve ``requested`` (plus ``existing``) packages and virtual capabilities for ``profile``."""
    variants_map = _normalize_registry(registry)

    # Capability index -> candidate package variants sorted by priority then name.
    cap_providers: dict[str, list[PackageManifest]] = {}
    for name in sorted(variants_map):
        for pkg in variants_map[name]:
            for cap in pkg.provides.capabilities:
                cap_providers.setdefault(cap, []).append(pkg)

    # Monotonic version-constraint hints discovered when a transitive dependency constrains a
    # package that was initially selected unconstrained.
    pin_hints: dict[str, str] = {}
    max_passes = len(variants_map) + 1
    errors: list[str] = []
    near_matches: list[NearMatchCandidate] = []
    skipped_recs: dict[str, SkippedRecommend] = {}
    selected: dict[str, PackageManifest] = {}
    warnings: list[str] = []

    for _ in range(max_passes):
        errors = []
        near_matches = []
        skipped_recs = {}
        selected = {}
        warnings = []
        explicit_pins: dict[str, str] = {}
        newly_pinned = False

        queue: deque[tuple[str, str, bool, PackageManifest | None]] = deque()
        required_versions: list[tuple[str, str, str]] = []  # (requester, pkg_name, version_spec)
        required_caps: list[tuple[str, str]] = []  # (requester, capability)
        for spec in list(existing) + list(requested):
            if not spec or not spec.strip():
                errors.append("empty package specifier is not allowed")
                continue
            try:
                name, ver = _parse_req(spec)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if not name:
                errors.append(f"invalid empty package name in specifier {spec!r}")
                continue
            if name not in variants_map:
                # Maybe user requested a virtual capability directly (e.g. "policy.order@1").
                cands = cap_providers.get(spec.strip(), [])
                if cands:
                    required_caps.append(("request", spec.strip()))
                    chosen = _pick_capability(
                        spec.strip(),
                        cands,
                        selected,
                        profile,
                        near_matches,
                        errors,
                        pin_hints=pin_hints,
                        allow_prerelease=allow_prerelease,
                    )
                    if chosen is not None:
                        queue.append((chosen.name, f"=={chosen.version}", True, chosen))
                    continue
                suggestions = difflib.get_close_matches(name.lower(), [k.lower() for k in variants_map], n=3, cutoff=0.5)
                if suggestions:
                    lower_to_real = {k.lower(): k for k in variants_map}
                    pretty = ", ".join(lower_to_real[s] for s in suggestions)
                    errors.append(f"unknown package {spec!r} (did you mean: {pretty}?)")
                elif not variants_map and has_registries is not True:
                    errors.append(
                        f"unknown package {spec!r} (no package registries configured; "
                        "run `rsinfer pkg config set-registry https://open-agent-infra.github.io/rsinfer-packages` "
                        "or pass `--registry <url-or-dir>`)"
                    )
                else:
                    errors.append(f"unknown package {spec!r}")
                continue
            if ver and not any(version_matches(p.version, ver) for p in variants_map[name]):
                avail = ", ".join(sorted({p.version for p in variants_map[name]}))
                errors.append(f"package {name!r} has version(s) {avail}, requested {ver}")
                continue
            if ver:
                required_versions.append(("request", name, ver))
                explicit_pins[name] = _combine_specs(explicit_pins.get(name, ""), ver)
            queue.append((name, _combine_specs(ver, pin_hints.get(name, "")), True, None))

        visited: set[str] = set()
        pending_caps: deque[tuple[str, str]] = deque()
        while queue or pending_caps:
            while queue:
                pkg_name, pinned_ver, is_required, pinned_pkg = queue.popleft()
                if pkg_name in visited:
                    if pinned_ver and pkg_name in selected and not version_matches(selected[pkg_name].version, pinned_ver):
                        merged_hint = _combine_specs(
                            _combine_specs(pin_hints.get(pkg_name, ""), explicit_pins.get(pkg_name, "")),
                            pinned_ver,
                        )
                        if merged_hint != pin_hints.get(pkg_name, ""):
                            pin_hints[pkg_name] = merged_hint
                            newly_pinned = True
                        else:
                            errors.append(
                                f"version conflict for {pkg_name!r}: selected {selected[pkg_name].version}, "
                                f"also requested {pinned_ver}"
                            )
                    continue
                variants = variants_map.get(pkg_name)
                if not variants:
                    if is_required:
                        errors.append(f"missing required package {pkg_name!r}")
                    continue

                effective_ver = _combine_specs(
                    _combine_specs(pinned_ver, explicit_pins.get(pkg_name, "")),
                    pin_hints.get(pkg_name, ""),
                )
                if pinned_pkg is not None:
                    pkg = pinned_pkg
                    compat = check_compat(pkg, profile)
                else:
                    pkg, compat = _select_variant(
                        variants,
                        profile,
                        version=effective_ver,
                        allow_prerelease=allow_prerelease,
                    )
                if pkg is None or compat is None:
                    if is_required:
                        pre_only = [p.version for p in variants if version_matches(p.version, effective_ver) and is_prerelease(p.version) and not _is_yanked(p)]
                        yanked_only = [p for p in variants if version_matches(p.version, effective_ver) and _is_yanked(p)]
                        if pre_only and not allow_prerelease:
                            errors.append(
                                f"package {pkg_name!r} only has prerelease version(s) {', '.join(sorted(set(pre_only)))}; "
                                f"pass --pre or pin exact version (e.g. {pkg_name}=={pre_only[0]})"
                            )
                        elif yanked_only:
                            y_desc = ", ".join(
                                f"{p.version}" + (f" ({p.remote.yank_reason})" if p.remote and p.remote.yank_reason else "")
                                for p in yanked_only
                            )
                            errors.append(
                                f"package {pkg_name!r} matching {effective_ver or '*'} only has yanked release(s): {y_desc} "
                                f"(pin exact version e.g. {pkg_name}=={yanked_only[0].version} to override)"
                            )
                        elif "," in effective_ver:
                            errors.append(
                                f"version conflict for {pkg_name!r}: no variant satisfies combined constraints {effective_ver!r}"
                            )
                        else:
                            errors.append(f"no variant of {pkg_name!r} matches version {effective_ver!r}")
                    continue
                if not compat.compatible:
                    if is_required:
                        errors.append(
                            f"package {pkg.name}@{pkg.version} is incompatible with {profile.summary()}: "
                            + "; ".join(compat.reasons)
                        )
                        near_matches.append(
                            NearMatchCandidate(
                                requested=pkg.name,
                                package=pkg,
                                reasons=compat.reasons,
                                score=compat.near_match_score,
                            )
                        )
                    else:
                        skipped_recs[pkg.name] = SkippedRecommend(
                            package=pkg.name,
                            reasons=compat.reasons,
                            near_match_score=compat.near_match_score,
                        )
                    continue

                visited.add(pkg_name)
                selected[pkg.name] = pkg
                if _is_yanked(pkg):
                    reason_txt = f": {pkg.remote.yank_reason}" if pkg.remote and pkg.remote.yank_reason else ""
                    warnings.append(f"selected yanked release {pkg.name}@{pkg.version}{reason_txt}")

                for dep in pkg.requires.packages:
                    dep_name, dep_ver = _parse_req(dep)
                    if dep_name not in variants_map:
                        errors.append(f"{pkg.name} requires unknown package {dep!r}")
                    elif dep_ver and not any(version_matches(p.version, dep_ver) for p in variants_map[dep_name]):
                        avail = ", ".join(sorted({p.version for p in variants_map[dep_name]}))
                        errors.append(f"{pkg.name} requires {dep!r}, found {avail}")
                    else:
                        if dep_ver:
                            required_versions.append((pkg.name, dep_name, dep_ver))
                        if dep_name not in visited:
                            queue.append((dep_name, _combine_specs(dep_ver, pin_hints.get(dep_name, "")), True, None))
                        elif dep_ver and dep_name in selected and not version_matches(selected[dep_name].version, dep_ver):
                            merged_hint = _combine_specs(
                                _combine_specs(pin_hints.get(dep_name, ""), explicit_pins.get(dep_name, "")),
                                dep_ver,
                            )
                            if merged_hint != pin_hints.get(dep_name, ""):
                                pin_hints[dep_name] = merged_hint
                                newly_pinned = True
                            else:
                                errors.append(
                                    f"version conflict for {dep_name!r}: {pkg.name} requires {dep_ver}, "
                                    f"but {selected[dep_name].version} is selected"
                                )

                for cap in pkg.requires.capabilities:
                    required_caps.append((pkg.name, cap))
                    pending_caps.append((pkg.name, cap))

                if include_recommends:
                    for rec in pkg.recommends.packages:
                        rec_name, rec_ver = _parse_req(rec)
                        if rec_name in variants_map and rec_name not in visited:
                            queue.append((rec_name, _combine_specs(rec_ver, pin_hints.get(rec_name, "")), False, None))

            if pending_caps:
                requester, cap = pending_caps.popleft()
                cands = cap_providers.get(cap, [])
                chosen = _pick_capability(
                    cap,
                    cands,
                    selected,
                    profile,
                    near_matches,
                    errors,
                    requester=requester,
                    pin_hints=pin_hints,
                    allow_prerelease=allow_prerelease,
                )
                if chosen is not None and chosen.name not in visited:
                    queue.append((chosen.name, f"=={chosen.version}", True, chosen))

        if newly_pinned:
            continue

        # Final post-validation against the concrete selected variants: catch any order-dependent
        # version or capability mismatch that slipped past incremental queuing.
        for requester, req_name, req_ver in required_versions:
            chosen_pkg = selected.get(req_name)
            if chosen_pkg is not None and not version_matches(chosen_pkg.version, req_ver):
                msg = (
                    f"version conflict for {req_name!r}: {requester} requires {req_ver}, "
                    f"but selected {chosen_pkg.name}@{chosen_pkg.version}"
                )
                if msg not in errors and not any(
                    f"version conflict for {req_name!r}:" in e for e in errors
                ):
                    errors.append(msg)

        selected_caps = {cap for p in selected.values() for cap in p.provides.capabilities}
        for requester, cap in required_caps:
            if cap not in selected_caps:
                msg = f"capability {cap!r} required by {requester} is not provided by the selected package variants"
                if not any(cap in e for e in errors):
                    errors.append(msg)
        break

    # Validate exclusive services per process role (not only model@1, also policy.order@1,
    # policy.compose@1, ledger@1, etc.) based on actual unit manifests placed into each role.
    role_service_owners: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for pkg in sorted(selected.values(), key=lambda p: p.name):
        try:
            roles_list = pkg.unit_service_roles()
        except ValueError as exc:
            errors.append(str(exc))
            continue
        for uid, role, svc in roles_list:
            role_service_owners.setdefault((role, svc), []).append((pkg.name, uid))

    for (role, svc), owners in sorted(role_service_owners.items()):
        if len(owners) <= 1:
            continue
        if svc == "model@1" and allow_multiple_models:
            continue
        desc = ", ".join(f"{pkg_name} ({uid})" for pkg_name, uid in owners)
        if svc == "model@1":
            errors.append(
                f"multiple packages provide exclusive service 'model@1' in role {role!r}: {desc} "
                "(install one model per workspace, or pass --allow-multiple-models)"
            )
        else:
            errors.append(
                f"service conflict in role {role!r} for {svc!r}: provided by {desc} "
                "(remove or replace one provider so only one unit serves it per process)"
            )

    ordered = tuple(sorted(selected.values(), key=lambda p: (p.category, p.name)))
    return ResolveResult(
        ok=not errors,
        packages=ordered,
        skipped_recommends=tuple(sorted(skipped_recs.values(), key=lambda s: s.package)),
        errors=tuple(errors),
        near_matches=tuple(sorted(near_matches, key=lambda n: (-n.score, n.package.name))),
        warnings=tuple(warnings),
    )


def _pick_capability(
    cap: str,
    candidates: Sequence[PackageManifest],
    selected: dict[str, PackageManifest],
    profile: TargetProfile,
    near_matches: list[NearMatchCandidate],
    errors: list[str],
    *,
    requester: str = "",
    pin_hints: Mapping[str, str] | None = None,
    allow_prerelease: bool = False,
) -> PackageManifest | None:
    # Prefer an already-selected provider if one exists.
    for pkg in selected.values():
        if cap in pkg.provides.capabilities:
            return pkg
    if not candidates:
        prefix = f"{requester} requires " if requester else ""
        errors.append(f"{prefix}capability {cap!r}, which no package in the registry provides")
        return None
    hints = pin_hints or {}
    compatible: list[PackageManifest] = []
    scored_near: list[tuple[float, PackageManifest, tuple[str, ...]]] = []
    for pkg in candidates:
        if _is_yanked(pkg):
            continue
        if not allow_prerelease and is_prerelease(pkg.version):
            continue
        if pkg.name in hints and not version_matches(pkg.version, hints[pkg.name]):
            continue
        chk = check_compat(pkg, profile)
        if chk.compatible:
            compatible.append(pkg)
        else:
            scored_near.append((chk.near_match_score, pkg, chk.reasons))
    if compatible:
        # Prefer packages with explicit matching arch/cuda over generic fallbacks, then alphabetical.
        compatible.sort(key=lambda p: (0 if (p.compat.archs or p.compat.cuda) else 1, p.name))
        return compatible[0]
    if not scored_near:
        prefix = f"{requester} requires " if requester else ""
        errors.append(f"{prefix}capability {cap!r}: no compatible provider matching pinned versions")
        return None
    scored_near.sort(key=lambda item: (-item[0], item[1].name))
    best_score, best_pkg, best_reasons = scored_near[0]
    near_matches.append(NearMatchCandidate(requested=cap, package=best_pkg, reasons=best_reasons, score=best_score))
    prefix = f"{requester} requires " if requester else ""
    errors.append(
        f"{prefix}capability {cap!r}: no compatible provider for {profile.summary()} "
        f"(nearest: {best_pkg.name}@{best_pkg.version}: {'; '.join(best_reasons)})"
    )
    return None
