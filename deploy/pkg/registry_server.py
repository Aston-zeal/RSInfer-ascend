"""Lightweight HTTP Package Registry server for RSInfer packages (stdlib-only).

Stores immutable ``.tar.gz`` package artifacts on disk and indexed metadata in SQLite.
Supports multi-variant hardware builds per ``(name, version)`` keyed by ``(archs, cuda)``,
PEP 440 dev/local versions (e.g. ``0.2.0.dev1``, ``0.2.0+g<sha>``), soft ``yank``,
and a built-in single-page Web UI at ``GET /``.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import html
import io
import json
import os
import re
import sqlite3
import sys
import tarfile
import tempfile
import threading
import time
import zlib
from collections.abc import Sequence
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from . import PACKAGE_FILE
from .manifest import PackageManifest, load_package, validate_package_tree
from .versioning import parse_version, version_sort_key

_FORBIDDEN_SUFFIXES = frozenset({".so", ".o", ".a", ".dylib", ".dll", ".pyd", ".pyc", ".pyo"})
_FORBIDDEN_PARTS = frozenset({"__pycache__", ".git"})
_MAX_UPLOAD_BYTES = 128 * 1024 * 1024         # 128 MiB compressed tarball
_MAX_TAR_MEMBERS = 10_000
_MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024   # 512 MiB uncompressed content
_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_VALID_HOST_RE = re.compile(r"^[A-Za-z0-9._:\[\]-]+$")


def safe_json_for_script(obj: Any) -> str:
    """Serialize ``obj`` for safe embedding inside an HTML ``<script>`` tag (blocks XSS breakout)."""
    raw = json.dumps(obj, ensure_ascii=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def make_variant_key(archs: Sequence[str], cuda: str) -> str:
    """Build deterministic URL-safe variant key from ``compat.archs`` and ``compat.cuda``."""
    arch_part = "-".join(sorted({a.strip().lower() for a in archs if a.strip()})) or "any"
    cuda_part = _SAFE_SEGMENT_RE.sub("_", cuda.strip().lower()) or "any"
    return f"{arch_part}__{cuda_part}"


def serialize_manifest(pkg: PackageManifest) -> dict[str, Any]:
    """Serialize a :class:`PackageManifest` into JSON-safe registry index metadata."""
    return {
        "name": pkg.name,
        "version": pkg.version,
        "category": pkg.category,
        "description": pkg.description,
        "tags": list(pkg.tags),
        "compat": {
            "rsinfer": pkg.compat.rsinfer,
            "python": pkg.compat.python,
            "devices": list(pkg.compat.devices),
            "archs": list(pkg.compat.archs),
            "cuda": pkg.compat.cuda,
            "python_packages": list(pkg.compat.python_packages),
        },
        "provides": {
            "services": list(pkg.provides.services),
            "capabilities": list(pkg.provides.capabilities),
            "models": list(pkg.provides.models),
        },
        "requires": {
            "packages": list(pkg.requires.packages),
            "capabilities": list(pkg.requires.capabilities),
        },
        "recommends": {
            "packages": list(pkg.recommends.packages),
        },
        "entry": {
            "units_root": pkg.entry.units_root,
            "recipe": pkg.entry.recipe,
        },
        "verify": {
            "pytest": list(pkg.verify.pytest),
        },
        "adapt": {
            "design": pkg.adapt.design,
            "notes": pkg.adapt.notes,
        },
        "units": list(pkg.unit_ids()),
        "unit_service_roles": [list(t) for t in pkg.unit_service_roles()],
    }


def _safe_extract_tarball(data: bytes, dest: Path) -> Path:
    """Validate and extract a gzipped package tarball into ``dest``, returning package root."""
    if not data:
        raise ValueError("empty tarball upload")
    if len(data) > _MAX_UPLOAD_BYTES:
        raise ValueError(f"tarball exceeds {_MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit")

    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        members = tf.getmembers()
        if not members:
            raise ValueError("tarball contains no files")
        if len(members) > _MAX_TAR_MEMBERS:
            raise ValueError(f"tarball exceeds {_MAX_TAR_MEMBERS} file limit")
        dest_resolved = dest.resolve()
        for member in members:
            raw_name = member.name
            if raw_name.startswith("/") or "\\" in raw_name:
                raise ValueError(f"unsafe tarball member path {raw_name!r}")
            parts = Path(raw_name).parts
            if any(part == ".." for part in parts):
                raise ValueError(f"path traversal in tarball member {raw_name!r}")
            if any(part in _FORBIDDEN_PARTS for part in parts):
                raise ValueError(f"forbidden cache/vcs directory in tarball: {raw_name!r}")
            if member.issym() or member.islnk():
                raise ValueError(f"symlinks/hardlinks are forbidden in published packages: {raw_name!r}")
            if member.isfile():
                suffix = Path(raw_name).suffix.lower()
                if suffix in _FORBIDDEN_SUFFIXES:
                    raise ValueError(f"compiled/binary artifact forbidden in source package: {raw_name!r}")
            target = (dest_resolved / raw_name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"tarball member escapes extraction root: {raw_name!r}")
        total_bytes = 0
        for member in members:
            if member.isdir():
                (dest_resolved / member.name).mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                out = dest_resolved / member.name
                out.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    with open(out, "wb") as dst_fh:
                        while True:
                            chunk = src.read(65536)
                            if not chunk:
                                break
                            total_bytes += len(chunk)
                            if total_bytes > _MAX_UNCOMPRESSED_BYTES:
                                raise ValueError(
                                    f"tarball exceeds {_MAX_UNCOMPRESSED_BYTES // (1024 * 1024)} MiB uncompressed limit"
                                )
                            dst_fh.write(chunk)

    if (dest / PACKAGE_FILE).is_file():
        return dest
    top_dirs = [p for p in dest.iterdir() if p.is_dir() and not p.name.startswith(".")]
    if len(top_dirs) == 1 and (top_dirs[0] / PACKAGE_FILE).is_file():
        return top_dirs[0]
    raise ValueError(f"tarball must contain {PACKAGE_FILE} at archive root or inside a single top-level directory")


class RegistryConflictError(ValueError):
    """Raised when attempting to overwrite an immutable (name, version, variant) release."""


class RegistryStore:
    """Thread-safe SQLite + filesystem store for immutable RSInfer package releases."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.artifacts_dir = self.data_dir / "artifacts"
        self.db_path = self.data_dir / "registry.sqlite"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS releases (
                    name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    variant_key TEXT NOT NULL,
                    category TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    content_digest TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    manifest_json TEXT NOT NULL,
                    publisher TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    git_repo TEXT NOT NULL DEFAULT '',
                    git_branch TEXT NOT NULL DEFAULT '',
                    git_commit TEXT NOT NULL DEFAULT '',
                    yanked INTEGER NOT NULL DEFAULT 0,
                    yank_reason TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (name, version, variant_key)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_releases_name ON releases(name)")

    def _row_to_record(self, row: sqlite3.Row) -> dict[str, Any]:
        manifest = json.loads(str(row["manifest_json"]))
        name = str(row["name"])
        version = str(row["version"])
        filename = str(row["filename"])
        return {
            "name": name,
            "version": version,
            "variant_key": str(row["variant_key"]),
            "category": str(row["category"]),
            "sha256": str(row["sha256"]),
            "content_digest": str(row["content_digest"]),
            "filename": filename,
            "artifact_path": f"/v1/artifacts/{name}/{version}/{filename}",
            "size_bytes": int(row["size_bytes"]),
            "manifest": manifest,
            "publisher": str(row["publisher"]),
            "published_at": str(row["published_at"]),
            "provenance": {
                "repo": str(row["git_repo"]),
                "branch": str(row["git_branch"]),
                "commit": str(row["git_commit"]),
            },
            "yanked": bool(row["yanked"]),
            "yank_reason": str(row["yank_reason"]),
        }

    def publish(
        self,
        tarball_bytes: bytes,
        *,
        publisher: str = "anonymous",
        git_repo: str = "",
        git_branch: str = "",
        git_commit: str = "",
    ) -> tuple[dict[str, Any], bool]:
        """Validate and store a package tarball. Returns ``(record, created)``."""
        sha256 = hashlib.sha256(tarball_bytes).hexdigest()
        with tempfile.TemporaryDirectory(prefix="rsinfer-reg-pub-") as td:
            pkg_root = _safe_extract_tarball(tarball_bytes, Path(td))
            pkg = load_package(pkg_root)
            validate_package_tree(pkg_root, pkg.entry.units_root, pkg_name=pkg.name)
            # Enforce parseable PEP 440 version so dev/local/semver ordering is unambiguous.
            parse_version(pkg.version)
            variant_key = make_variant_key(pkg.compat.archs, pkg.compat.cuda)
            content_digest = pkg.content_digest()
            manifest_json = json.dumps(serialize_manifest(pkg), sort_keys=True)

        filename = f"{variant_key}-{sha256[:12]}.tar.gz"
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM releases WHERE name=? AND version=? AND variant_key=?",
                (pkg.name, pkg.version, variant_key),
            ).fetchone()
            if existing is not None:
                if str(existing["sha256"]) == sha256 or str(existing["content_digest"]) == content_digest:
                    return self._row_to_record(existing), False
                raise RegistryConflictError(
                    f"immutable release {pkg.name}@{pkg.version} ({variant_key}) already exists "
                    f"with digest {existing['content_digest']} (incoming {content_digest}); "
                    f"bump the version (e.g. next .dev1 or +g<sha>) to publish a new build"
                )

            rel_dir = self.artifacts_dir / pkg.name / pkg.version
            rel_dir.mkdir(parents=True, exist_ok=True)
            artifact_file = rel_dir / filename
            tmp_file = rel_dir / f".{filename}.{time.time_ns()}.tmp"
            tmp_file.write_bytes(tarball_bytes)
            tmp_file.replace(artifact_file)

            conn.execute(
                """
                INSERT INTO releases (
                    name, version, variant_key, category, sha256, content_digest,
                    filename, size_bytes, manifest_json, publisher, published_at,
                    git_repo, git_branch, git_commit, yanked, yank_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '')
                """,
                (
                    pkg.name,
                    pkg.version,
                    variant_key,
                    pkg.category,
                    sha256,
                    content_digest,
                    filename,
                    len(tarball_bytes),
                    manifest_json,
                    publisher.strip() or "anonymous",
                    now,
                    git_repo.strip(),
                    git_branch.strip(),
                    git_commit.strip(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM releases WHERE name=? AND version=? AND variant_key=?",
                (pkg.name, pkg.version, variant_key),
            ).fetchone()
            assert row is not None
            return self._row_to_record(row), True

    def yank(
        self,
        name: str,
        version: str,
        *,
        yanked: bool = True,
        reason: str = "",
        variant_key: str = "",
    ) -> int:
        """Mark matching release(s) yanked/unyanked; returns updated row count."""
        with self._lock, self._connect() as conn:
            if variant_key:
                cur = conn.execute(
                    "UPDATE releases SET yanked=?, yank_reason=? WHERE name=? AND version=? AND variant_key=?",
                    (1 if yanked else 0, reason.strip(), name, version, variant_key),
                )
            else:
                cur = conn.execute(
                    "UPDATE releases SET yanked=?, yank_reason=? WHERE name=? AND version=?",
                    (1 if yanked else 0, reason.strip(), name, version),
                )
            return int(cur.rowcount)

    def get_index(self, name: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Return releases grouped by package name, sorted newest version first."""
        with self._lock, self._connect() as conn:
            if name is not None:
                rows = conn.execute("SELECT * FROM releases WHERE name=?", (name,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM releases").fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            rec = self._row_to_record(row)
            grouped.setdefault(rec["name"], []).append(rec)
        for pkg_name, items in grouped.items():
            items.sort(
                key=lambda r: (
                    0 if r["yanked"] else 1,
                    version_sort_key(r["version"]),
                    r["variant_key"],
                ),
                reverse=True,
            )
            grouped[pkg_name] = items
        return dict(sorted(grouped.items()))

    def artifact_path(self, name: str, version: str, filename: str) -> tuple[Path, str] | None:
        """Look up artifact file path and sha256 if registered."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT sha256 FROM releases WHERE name=? AND version=? AND filename=?",
                (name, version, filename),
            ).fetchone()
        if row is None:
            return None
        path = (self.artifacts_dir / name / version / filename).resolve()
        if not path.is_relative_to(self.artifacts_dir) or not path.is_file():
            return None
        return path, str(row["sha256"])

    def stats(self) -> tuple[int, int]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(DISTINCT name) AS pkgs, COUNT(*) AS rels FROM releases").fetchone()
        return (int(row["pkgs"]), int(row["rels"])) if row is not None else (0, 0)


def sample_install_target(index: dict[str, list[dict[str, Any]]]) -> str:
    """Pick a representative package name from ``index`` (preferring a ``model`` package)."""
    for name, rels in index.items():
        if rels:
            top = rels[0]
            cat = (top.get("manifest") or {}).get("category") or top.get("category")
            if cat == "model":
                return name
    return next((name for name, rels in index.items() if rels), "<model-pkg>")


def _render_web_ui(store: RegistryStore, base_url: str) -> str:
    index = store.get_index()
    pkgs_count, rels_count = store.stats()
    payload = safe_json_for_script({"base_url": base_url, "packages": index})
    safe_base = html.escape(base_url)
    sample_pkg = html.escape(sample_install_target(index))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>RSInfer Package Registry</title>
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
  .badge.yanked {{ color:var(--err); border-color:rgba(248,81,73,.4); }}
  .badge.dev {{ color:var(--warn); border-color:rgba(210,153,34,.4); }}
  .desc {{ font-size:13px; color:var(--muted); line-height:1.45; }}
  .cmd {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; background:#090d12; padding:8px 10px; border-radius:6px; border:1px solid var(--border); overflow-x:auto; white-space:nowrap; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ text-align:left; padding:4px 6px; border-top:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:500; }}
  .meta {{ font-size:11px; color:var(--muted); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>RSInfer Package Registry</h1>
    <div class="stats">{pkgs_count} packages &middot; {rels_count} immutable releases &middot; Endpoint: <code>{safe_base}</code></div>
  </div>
  <div class="cmd">RSINFER_REGISTRY={safe_base} rsinfer pkg install {sample_pkg} -w ./ws</div>
</header>
<div class="toolbar">
  <input id="q" placeholder="Search by name, tag, capability, arch (sm100/sm103), or description..." />
  <select id="cat">
    <option value="">All categories</option>
    <option value="model">model</option>
    <option value="kernel">kernel</option>
    <option value="state">state</option>
    <option value="layer">layer</option>
    <option value="policy">policy</option>
    <option value="feature">feature</option>
  </select>
</div>
<main id="grid"></main>
<script>
const DATA = {payload};
const grid = document.getElementById('grid');
const qEl = document.getElementById('q');
const catEl = document.getElementById('cat');
function esc(s) {{ return String(s||'').replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c])); }}
function render() {{
  const q = qEl.value.trim().toLowerCase();
  const cat = catEl.value;
  grid.innerHTML = '';
  for (const [name, rels] of Object.entries(DATA.packages)) {{
    const top = rels[0];
    const m = top.manifest;
    if (cat && top.category !== cat) continue;
    const hay = [name, top.category, m.description, ...(m.tags||[]), ...(m.compat?.archs||[]), ...(m.provides?.capabilities||[])].join(' ').toLowerCase();
    if (q && !hay.includes(q)) continue;
    const rows = rels.slice(0, 6).map(r => {{
      const archs = (r.manifest.compat?.archs || []).join(',') || 'any';
      const cuda = r.manifest.compat?.cuda || 'any';
      const flags = (r.yanked ? '<span class="badge yanked">yanked</span> ' : '') + (/dev|a\\d|b\\d|rc\\d/i.test(r.version) ? '<span class="badge dev">pre</span>' : '');
      const commit = r.provenance?.commit ? r.provenance.commit.slice(0, 8) : '-';
      return `<tr><td><code>${{esc(r.version)}}</code> ${{flags}}</td><td>${{esc(archs)}}</td><td>${{esc(cuda)}}</td><td><code>${{esc(commit)}}</code></td><td>${{esc(r.publisher)}}</td></tr>`;
    }}).join('');
    const cmd = `rsinfer pkg install ${{name}}==${{top.version}} -w ./ws --registry ${{DATA.base_url}}`;
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `
      <div class="row"><span class="name">${{esc(name)}}</span><span class="badge cat">${{esc(top.category)}}</span></div>
      <div class="desc">${{esc(m.description || 'No description')}}</div>
      <div class="meta">Capabilities: ${{esc((m.provides?.capabilities||[]).join(', ') || 'none')}} &middot; Units: ${{esc((m.units||[]).join(', ') || 'none')}}</div>
      <div class="cmd">${{esc(cmd)}}</div>
      <table><thead><tr><th>Version</th><th>Archs</th><th>CUDA</th><th>Commit</th><th>Publisher</th></tr></thead><tbody>${{rows}}</tbody></table>`;
    grid.appendChild(card);
  }}
}}
qEl.addEventListener('input', render);
catEl.addEventListener('change', render);
render();
</script>
</body>
</html>"""


class _RegistryHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        store: RegistryStore,
        public_url: str = "",
        auth_token: str = "",
    ) -> None:
        self.store = store
        self.public_url = public_url.rstrip("/")
        self.auth_token = auth_token.strip()
        super().__init__(server_address, _RegistryRequestHandler)


class _RegistryRequestHandler(BaseHTTPRequestHandler):
    server: _RegistryHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        # Keep unit tests quiet unless verbose logging is enabled externally.
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, indent=2, sort_keys=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _base_url(self) -> str:
        if self.server.public_url:
            return self.server.public_url
        raw_host = (self.headers.get("Host") or "").strip()
        if raw_host and _VALID_HOST_RE.match(raw_host):
            host = raw_host
        else:
            host = f"127.0.0.1:{self.server.server_port}"
        return f"http://{host}"

    def _check_write_auth(self) -> bool:
        expected = self.server.auth_token
        if not expected:
            return True
        auth = (self.headers.get("Authorization") or "").strip()
        prefix = "Bearer "
        if not auth.startswith(prefix) or not hmac.compare_digest(auth[len(prefix) :], expected):
            self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "unauthorized: valid Bearer token required"})
            return False
        return True

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        store = self.server.store

        if path in ("/", "/index.html"):
            body = _render_web_ui(store, self._base_url()).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/v1/health":
            pkgs, rels = store.stats()
            self._send_json(HTTPStatus.OK, {"ok": True, "schema_version": 1, "packages": pkgs, "releases": rels})
            return

        if path == "/v1/index.json":
            self._send_json(HTTPStatus.OK, {"schema_version": 1, "packages": store.get_index()})
            return

        if path.startswith("/v1/packages/") and path.endswith("/index.json"):
            pkg_name = path[len("/v1/packages/") : -len("/index.json")].strip("/")
            index = store.get_index(pkg_name)
            if pkg_name not in index:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown package {pkg_name!r}"})
                return
            self._send_json(HTTPStatus.OK, {"schema_version": 1, "name": pkg_name, "releases": index[pkg_name]})
            return

        if path.startswith("/v1/artifacts/"):
            parts = path[len("/v1/artifacts/") :].split("/")
            if len(parts) != 3:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid artifact path"})
                return
            name, version, filename = parts
            found = store.artifact_path(name, version, filename)
            if found is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "artifact not found"})
                return
            file_path, sha256 = found
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/gzip")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-RSInfer-SHA256", sha256)
            self.send_header("Cache-Control", "public, max-age=31536000, immutable")
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"not found: {path}"})

    def do_POST(self) -> None:
        if not self._check_write_auth():
            return
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        store = self.server.store

        length_hdr = self.headers.get("Content-Length", "0")
        try:
            content_len = int(length_hdr)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid Content-Length"})
            return
        if content_len < 0 or content_len > _MAX_UPLOAD_BYTES:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "payload too large"})
            return
        body = self.rfile.read(content_len) if content_len > 0 else b""

        if path == "/v1/publish":
            publisher = self.headers.get("X-RSInfer-Publisher") or (query.get("publisher", ["anonymous"])[0])
            git_repo = self.headers.get("X-RSInfer-Git-Repo") or (query.get("git_repo", [""])[0])
            git_branch = self.headers.get("X-RSInfer-Git-Branch") or (query.get("git_branch", [""])[0])
            git_commit = self.headers.get("X-RSInfer-Git-Commit") or (query.get("git_commit", [""])[0])
            try:
                rec, created = store.publish(
                    body,
                    publisher=publisher,
                    git_repo=git_repo,
                    git_branch=git_branch,
                    git_commit=git_commit,
                )
            except RegistryConflictError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(exc)})
                return
            except (ValueError, tarfile.TarError, EOFError, zlib.error, OSError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            status = HTTPStatus.CREATED if created else HTTPStatus.OK
            self._send_json(status, {"ok": True, "created": created, "release": rec})
            return

        if path.startswith("/v1/packages/") and path.endswith("/yank"):
            inner = path[len("/v1/packages/") : -len("/yank")].strip("/")
            parts = inner.split("/")
            if len(parts) != 2:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "expected /v1/packages/<name>/<version>/yank"})
                return
            name, version = parts
            try:
                req = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"invalid JSON: {exc}"})
                return
            if not isinstance(req, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "yank request body must be a JSON object"})
                return
            yanked = bool(req.get("yanked", True))
            reason = str(req.get("reason", ""))
            variant_key = str(req.get("variant_key", ""))
            updated = store.yank(name, version, yanked=yanked, reason=reason, variant_key=variant_key)
            if updated == 0:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"release {name}@{version} not found"})
                return
            self._send_json(HTTPStatus.OK, {"ok": True, "name": name, "version": version, "yanked": yanked, "updated": updated})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"not found: {path}"})


class RegistryServer:
    """Lifecycle wrapper around the HTTP registry server (for CLI and in-process tests)."""

    def __init__(
        self,
        host: str,
        port: int,
        data_dir: Path,
        *,
        public_url: str = "",
        auth_token: str = "",
    ) -> None:
        self.store = RegistryStore(data_dir)
        self._httpd = _RegistryHTTPServer((host, port), self.store, public_url=public_url, auth_token=auth_token)
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_port)

    @property
    def url(self) -> str:
        host = str(self._httpd.server_address[0])
        if host in ("0.0.0.0", ""):
            host = "127.0.0.1"
        return f"http://{host}:{self.port}"

    def start_background(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the RSInfer HTTP Package Registry server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8900, help="Listen port (default: 8900)")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory for registry.sqlite and artifacts/")
    parser.add_argument("--public-url", default="", help="Advertised base URL for Web UI hints (e.g. http://127.0.0.1:8900)")
    parser.add_argument("--auth-token", default="", help="Optional Bearer token required for POST /v1/publish and /yank (or set RSINFER_REGISTRY_TOKEN)")
    args = parser.parse_args(argv)

    token = args.auth_token.strip() or os.environ.get("RSINFER_REGISTRY_TOKEN", "").strip()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not token:
        print(
            f"warning: serving unauthenticated write endpoints on {args.host}:{args.port}; "
            "pass --auth-token or set RSINFER_REGISTRY_TOKEN for non-loopback deployments",
            file=sys.stderr,
            flush=True,
        )
    srv = RegistryServer(args.host, args.port, args.data_dir, public_url=args.public_url, auth_token=token)
    print(f"RSInfer Package Registry listening on http://{args.host}:{srv.port} (data={args.data_dir.resolve()})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
