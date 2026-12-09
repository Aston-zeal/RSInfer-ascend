"""Static HTTP Package Registry generator for GitHub Pages + GitHub Releases hosting.

Packs every ``package.toml`` under one or more package directories into deterministic ``.tar.gz``
archives and emits a fully static directory tree compatible with :class:`deploy.pkg.registry.RegistryClient`:

- ``v1/index.json`` — full catalog index (same schema as ``RegistryServer``)
- ``v1/packages/<name>/index.json`` — per-package index
- ``v1/health`` — static health metadata
- ``v1/artifacts/<name>/<version>/<filename>`` — packed tarballs (when not hosting externally)
- ``release-assets/<filename>`` — flat copy of tarballs ready for ``gh release upload`` when ``artifact_base_url`` is set
- ``index.html`` — single-page searchable static Web UI
- ``.nojekyll`` — disables Jekyll processing on GitHub Pages
"""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .manifest import discover_variants
from .registry import _detect_git_provenance, pack_package
from .registry_server import make_variant_key, safe_json_for_script, sample_install_target, serialize_manifest
from .versioning import version_sort_key


@dataclass(frozen=True)
class StaticBuildSummary:
    out_dir: Path
    packages_count: int
    releases_count: int
    artifacts: tuple[Path, ...]
    index_path: Path


def _render_static_ui(index: dict[str, list[dict[str, Any]]], *, base_url: str, title: str) -> str:
    pkgs_count = len(index)
    rels_count = sum(len(v) for v in index.values())
    display_base = base_url.rstrip("/") if base_url.strip() else "https://open-agent-infra.github.io/rsinfer-packages"
    payload = safe_json_for_script({"base_url": display_base, "packages": index})
    safe_base = html.escape(display_base)
    safe_title = html.escape(title)
    sample_pkg = html.escape(sample_install_target(index))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{safe_title}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --warn:#d29922; --err:#f85149; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:20px 28px; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; gap:16px; align-items:center; justify-content:space-between; }}
  h1 {{ margin:0; font-size:20px; }}
  .stats {{ color:var(--muted); font-size:13px; }}
  .toolbar {{ padding:16px 28px; display:flex; gap:12px; flex-wrap:wrap; align-items:center; }}
  input, select {{ background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:8px 12px; font-size:14px; }}
  input {{ flex:1; min-width:260px; }}
  main {{ padding:0 28px 40px; display:grid; grid-template-columns:repeat(auto-fill,minmax(420px,1fr)); gap:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:16px; display:flex; flex-direction:column; gap:10px; }}
  .row {{ display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }}
  .name {{ font-weight:600; font-size:16px; color:var(--accent); }}
  .badge {{ font-size:11px; padding:2px 8px; border-radius:999px; border:1px solid var(--border); color:var(--muted); }}
  .badge.cat {{ color:var(--ok); border-color:rgba(63,185,80,.4); }}
  .desc {{ font-size:13px; color:var(--muted); line-height:1.45; }}
  .cmd {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; background:#090d12; padding:8px 10px; border-radius:6px; border:1px solid var(--border); overflow-x:auto; white-space:nowrap; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ text-align:left; padding:4px 6px; border-top:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:500; }}
  .meta {{ font-size:11px; color:var(--muted); }}
  .empty {{ padding:40px 28px; color:var(--muted); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{safe_title}</h1>
    <div class="stats">{pkgs_count} package(s) &middot; {rels_count} release(s) &middot; static index <code>v1/index.json</code></div>
  </div>
  <div class="cmd">RSINFER_REGISTRY={safe_base} rsinfer pkg install {sample_pkg} -w ./ws</div>
</header>
<div class="toolbar">
  <input id="q" type="search" placeholder="Filter by package name, tag, model, capability, or description..." />
  <select id="cat">
    <option value="">All categories</option>
    <option value="model">model</option>
    <option value="kernel">kernel</option>
    <option value="feature">feature</option>
    <option value="state">state</option>
    <option value="layer">layer</option>
    <option value="policy">policy</option>
  </select>
</div>
<main id="grid"></main>
<script>
const DATA = {payload};
const grid = document.getElementById("grid");
const qEl = document.getElementById("q");
const catEl = document.getElementById("cat");
function esc(s) {{
  return String(s || "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}})[c]);
}}
function render() {{
  const q = qEl.value.trim().toLowerCase();
  const cat = catEl.value;
  const entries = Object.entries(DATA.packages || {{}});
  const cards = [];
  for (const [name, rels] of entries) {{
    if (!rels.length) continue;
    const latest = rels[0];
    const m = latest.manifest || {{}};
    if (cat && (m.category || latest.category) !== cat) continue;
    const hay = [
      name, m.category, m.description,
      ...(m.tags || []),
      ...((m.provides && m.provides.models) || []),
      ...((m.provides && m.provides.capabilities) || []),
      ...((m.compat && m.compat.archs) || [])
    ].join(" ").toLowerCase();
    if (q && !hay.includes(q)) continue;
    const archs = ((m.compat && m.compat.archs) || []).join(",") || "any";
    const rows = rels.map(r => {{
      const kb = (r.size_bytes / 1024).toFixed(1);
      return `<tr><td><code>${{esc(r.version)}}</code></td><td>${{esc(r.variant_key)}}</td><td>${{kb}} KiB</td><td class="meta">${{esc((r.sha256 || "").slice(0,12))}}</td></tr>`;
    }}).join("");
    cards.push(`<article class="card">
      <div class="row">
        <span class="name">${{esc(name)}}</span>
        <div>
          <span class="badge cat">${{esc(m.category || latest.category)}}</span>
          <span class="badge">${{esc(archs)}}</span>
        </div>
      </div>
      <div class="desc">${{esc(m.description)}}</div>
      <div class="cmd">rsinfer pkg install ${{esc(name)}} -w ./ws</div>
      <table><thead><tr><th>Version</th><th>Variant</th><th>Size</th><th>SHA-256</th></tr></thead><tbody>${{rows}}</tbody></table>
    </article>`);
  }}
  grid.innerHTML = cards.length ? cards.join("") : '<div class="empty">No packages match your filter.</div>';
}}
qEl.addEventListener("input", render);
catEl.addEventListener("change", render);
render();
</script>
</body>
</html>
"""


def build_static_registry(
    package_roots: Sequence[Path],
    out_dir: Path,
    *,
    artifact_base_url: str = "",
    public_url: str = "",
    publisher: str = "open-agent-infra",
    title: str = "RSInfer Package Registry",
    merge_existing_index: Path | None = None,
) -> StaticBuildSummary:
    """Pack all packages under ``package_roots`` into a static HTTP registry directory.

    When ``artifact_base_url`` is empty, tarballs are written under
    ``<out_dir>/v1/artifacts/<name>/<version>/<filename>`` and referenced by relative
    ``artifact_path``. When ``artifact_base_url`` is set (e.g. a GitHub Releases download
    prefix ``https://github.com/<org>/<repo>/releases/download/<tag>``), tarballs are written
    flat under ``<out_dir>/release-assets/<filename>`` for easy upload and ``artifact_path``
    is set to ``<artifact_base_url>/<filename>``.
    """
    out = out_dir.resolve()
    v1_dir = out / "v1"

    grouped: dict[str, list[dict[str, Any]]] = {}
    merge_base_dir: Path | None = None
    if merge_existing_index is not None:
        merge_path = merge_existing_index.resolve()
        if not merge_path.is_file():
            raise FileNotFoundError(f"merge index not found: {merge_existing_index}")
        merge_base_dir = merge_path.parent.parent if merge_path.parent.name == "v1" else merge_path.parent
        existing = json.loads(merge_path.read_text(encoding="utf-8"))
        for pkg_name, recs in (existing.get("packages") or {}).items():
            if isinstance(recs, list):
                grouped[str(pkg_name)] = [dict(r) for r in recs if isinstance(r, dict)]

    # Validate merged relative artifacts exist BEFORE mutating anything on disk.
    pending_copies: list[tuple[Path, Path]] = []
    merged_art_paths: dict[tuple[str, str, str], Path] = {}
    if merge_base_dir is not None:
        for pkg_name, recs in grouped.items():
            for rec in recs:
                art_path = str(rec.get("artifact_path") or "").strip()
                if not art_path or art_path.lower().startswith(("http://", "https://")):
                    continue
                rel_art = art_path.lstrip("/")
                src_art = (merge_base_dir / rel_art).resolve()
                dst_art = (out / rel_art).resolve()
                if not src_art.is_relative_to(merge_base_dir) or not dst_art.is_relative_to(out):
                    continue
                if not src_art.is_file():
                    raise FileNotFoundError(
                        f"merged release {rec.get('name')}@{rec.get('version')} references missing artifact {src_art}"
                    )
                merged_art_paths[
                    (pkg_name, str(rec.get("version") or ""), str(rec.get("variant_key") or ""))
                ] = src_art
                if merge_base_dir != out and not dst_art.is_file():
                    pending_copies.append((src_art, dst_art))

    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    ext_base = artifact_base_url.strip().rstrip("/")

    # Pack and check ALL immutability constraints in memory BEFORE writing any files to disk,
    # so an in-place `--merge-index` conflict never corrupts an existing immutable tarball!
    pending_writes: list[tuple[Path, bytes]] = []
    discovered = discover_variants(package_roots)
    for pkg_name in sorted(discovered):
        for pkg in discovered[pkg_name]:
            tar_bytes, sha256, packed_pkg = pack_package(pkg.root)
            variant_key = make_variant_key(packed_pkg.compat.archs, packed_pkg.compat.cuda)
            filename = f"{packed_pkg.name}-{packed_pkg.version}-{variant_key}.tar.gz"
            if ext_base:
                artifact_file = out / "release-assets" / filename
                artifact_path_value = f"{ext_base}/{filename}"
            else:
                artifact_file = v1_dir / "artifacts" / packed_pkg.name / packed_pkg.version / filename
                artifact_path_value = f"/v1/artifacts/{packed_pkg.name}/{packed_pkg.version}/{filename}"

            git_repo, git_branch, git_commit = _detect_git_provenance(packed_pkg.root)
            manifest_dict = serialize_manifest(packed_pkg)
            content_digest = packed_pkg.content_digest()

            bucket = grouped.setdefault(packed_pkg.name, [])
            preserved_existing = False
            new_tar_sha = hashlib.sha256(gzip.decompress(tar_bytes)).hexdigest()
            for prev in bucket:
                if prev.get("version") == packed_pkg.version and prev.get("variant_key") == variant_key:
                    prev_dig = str(prev.get("content_digest") or "")
                    prev_sha = str(prev.get("sha256") or "")
                    if prev_dig and prev_dig != content_digest and (not prev_sha or prev_sha != sha256):
                        raise ValueError(
                            f"immutable release conflict for {packed_pkg.name}@{packed_pkg.version} "
                            f"[{variant_key}]: existing digest {prev_dig[:12]} != new {content_digest[:12]} "
                            "(bump version before rebuilding with --merge-index)"
                        )
                    prev_art = merged_art_paths.get((packed_pkg.name, packed_pkg.version, variant_key))
                    if prev_art is not None:
                        prev_tar_sha = hashlib.sha256(gzip.decompress(prev_art.read_bytes())).hexdigest()
                        if prev_tar_sha != new_tar_sha:
                            raise ValueError(
                                f"immutable release conflict for {packed_pkg.name}@{packed_pkg.version} "
                                f"[{variant_key}]: archived contents changed "
                                f"(tar sha256 {prev_tar_sha[:12]} != {new_tar_sha[:12]}; "
                                "bump version before rebuilding with --merge-index)"
                            )
                    elif not prev_dig and prev_sha and prev_sha != sha256:
                        raise ValueError(
                            f"immutable release conflict for {packed_pkg.name}@{packed_pkg.version} "
                            f"[{variant_key}]: existing sha256 {prev_sha[:12]} != new {sha256[:12]} "
                            "(bump version before rebuilding with --merge-index)"
                        )
                    # Unchanged immutable release: preserve original metadata, sha256, and tarball untouched.
                    preserved_existing = True
                    break

            if preserved_existing:
                continue

            record: dict[str, Any] = {
                "name": packed_pkg.name,
                "version": packed_pkg.version,
                "variant_key": variant_key,
                "category": packed_pkg.category,
                "sha256": sha256,
                "content_digest": content_digest,
                "filename": filename,
                "artifact_path": artifact_path_value,
                "size_bytes": len(tar_bytes),
                "manifest": manifest_dict,
                "publisher": publisher.strip() or "open-agent-infra",
                "published_at": now,
                "provenance": {
                    "repo": git_repo,
                    "branch": git_branch,
                    "commit": git_commit,
                },
                "yanked": False,
                "yank_reason": "",
            }
            bucket[:] = [
                r
                for r in bucket
                if not (r.get("version") == packed_pkg.version and r.get("variant_key") == variant_key)
            ]
            bucket.append(record)
            pending_writes.append((artifact_file, tar_bytes))

    # All checks passed: now materialize output directory, merged artifacts, tarballs, and indices.
    v1_dir.mkdir(parents=True, exist_ok=True)
    (out / ".nojekyll").write_text("", encoding="utf-8")
    for src_art, dst_art in pending_copies:
        dst_art.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_art, dst_art)
    written_artifacts: list[Path] = []
    for artifact_file, tar_bytes in pending_writes:
        artifact_file.parent.mkdir(parents=True, exist_ok=True)
        artifact_file.write_bytes(tar_bytes)
        written_artifacts.append(artifact_file)

    sorted_packages: dict[str, list[dict[str, Any]]] = {}
    for pkg_name in sorted(grouped):
        items = list(grouped[pkg_name])
        items.sort(
            key=lambda r: (
                0 if r.get("yanked") else 1,
                version_sort_key(str(r.get("version", "0.0.0"))),
                str(r.get("variant_key", "")),
            ),
            reverse=True,
        )
        sorted_packages[pkg_name] = items

        pkg_index_dir = v1_dir / "packages" / pkg_name
        pkg_index_dir.mkdir(parents=True, exist_ok=True)
        (pkg_index_dir / "index.json").write_text(
            json.dumps({"schema_version": 1, "name": pkg_name, "releases": items}, indent=2) + "\n",
            encoding="utf-8",
        )

    index_path = v1_dir / "index.json"
    index_path.write_text(
        json.dumps({"schema_version": 1, "packages": sorted_packages}, indent=2) + "\n",
        encoding="utf-8",
    )

    pkgs_count = len(sorted_packages)
    rels_count = sum(len(v) for v in sorted_packages.values())
    (v1_dir / "health").write_text(
        json.dumps({"ok": True, "schema_version": 1, "packages": pkgs_count, "releases": rels_count}) + "\n",
        encoding="utf-8",
    )
    (out / "index.html").write_text(
        _render_static_ui(sorted_packages, base_url=public_url, title=title),
        encoding="utf-8",
    )

    return StaticBuildSummary(
        out_dir=out,
        packages_count=pkgs_count,
        releases_count=rels_count,
        artifacts=tuple(written_artifacts),
        index_path=index_path,
    )
