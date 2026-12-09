"""HTTP Package Registry client, local artifact cache, tarball packer, and user config."""

from __future__ import annotations

import getpass
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from . import PACKAGE_FILE
from .manifest import (
    AdaptSpec,
    CompatSpec,
    EntrySpec,
    PackageManifest,
    ProvidesSpec,
    RecommendsSpec,
    RemoteOrigin,
    RequiresSpec,
    VerifySpec,
    load_package,
    validate_package_name,
    validate_package_tree,
    validate_sha256,
)
from .versioning import parse_version

_MAX_INDEX_BYTES = 32 * 1024 * 1024        # 32 MiB max remote index.json
_MAX_ARTIFACT_BYTES = 256 * 1024 * 1024    # 256 MiB max compressed tarball
_MAX_TAR_MEMBERS = 10_000
_MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MiB max uncompressed extraction


def _read_bounded_http(resp: Any, max_bytes: int, label: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise RegistryError(f"{label} exceeds {max_bytes // (1024 * 1024)} MiB size limit")
        chunks.append(chunk)
    return b"".join(chunks)

_SKIP_DIRS = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache"})
_SKIP_SUFFIXES = frozenset({".so", ".o", ".a", ".dylib", ".dll", ".pyd", ".pyc", ".pyo"})
_SKIP_FILES = frozenset({".DS_Store"})
_VERSION_LINE_RE = re.compile(r'^(\s*version\s*=\s*)(["\'])([^"\']+)\2(.*)$')


class RegistryError(RuntimeError):
    """Raised when communicating with or materializing from a remote Package Registry fails."""


def is_http_registry(spec: str) -> bool:
    s = spec.strip().lower()
    return s.startswith("http://") or s.startswith("https://")


def default_cache_dir() -> Path:
    env = os.environ.get("RSINFER_PKG_CACHE", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return (base / "rsinfer").resolve()


def user_config_path() -> Path:
    env = os.environ.get("RSINFER_CONFIG", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return (base / "rsinfer" / "config.toml").resolve()


def read_user_config() -> dict[str, Any]:
    path = user_config_path()
    if not path.is_file():
        return {}
    try:
        return dict(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"warning: ignoring invalid user config {path}: {exc}", file=sys.stderr)
        return {}


def write_user_config(data: dict[str, Any]) -> Path:
    path = user_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# RSInfer CLI user configuration", ""]
    for key in sorted(data):
        val = data[key]
        if val is None or val == "":
            continue
        if isinstance(val, bool):
            lines.append(f"{key} = {'true' if val else 'false'}")
        elif isinstance(val, list):
            items = ", ".join(json.dumps(str(x)) for x in val)
            lines.append(f"{key} = [{items}]")
        else:
            lines.append(f"{key} = {json.dumps(str(val))}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def configured_registries() -> list[str]:
    """Return configured registries in priority order: ``RSINFER_REGISTRY`` env > user config."""
    out: list[str] = []
    env_raw = os.environ.get("RSINFER_REGISTRY", "").strip()
    if env_raw:
        for item in re.split(r"[\s,]+", env_raw):
            if item.strip() and item.strip() not in out:
                out.append(item.strip())
    cfg = read_user_config()
    reg_cfg = cfg.get("registries") or cfg.get("registry") or cfg.get("default_registry") or ""
    if isinstance(reg_cfg, str) and reg_cfg.strip():
        if reg_cfg.strip() not in out:
            out.append(reg_cfg.strip())
    elif isinstance(reg_cfg, list):
        for item in reg_cfg:
            s = str(item).strip()
            if s and s not in out:
                out.append(s)
    return out


def default_publish_registry(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip().rstrip("/")
    regs = [r for r in configured_registries() if is_http_registry(r)]
    if regs:
        return regs[0].rstrip("/")
    raise RegistryError(
        "no HTTP package registry configured; pass --registry http://<host>:<port>, "
        "set RSINFER_REGISTRY, or run `rsinfer pkg config set-registry http://<host>:<port>`"
    )


def _rewrite_package_version_toml(text: str, new_version: str) -> str:
    """Replace ``version = "..."`` inside the ``[package]`` section of ``package.toml``."""
    parse_version(new_version)
    in_pkg = False
    replaced = False
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_pkg = stripped == "[package]"
        elif in_pkg and not replaced:
            m = _VERSION_LINE_RE.match(line.rstrip("\r\n"))
            if m:
                eol = "\n" if line.endswith("\n") else ""
                out_lines.append(f'{m.group(1)}"{new_version}"{m.group(4)}{eol}')
                replaced = True
                continue
        out_lines.append(line)
    if not replaced:
        raise ValueError("could not find [package] version field in package.toml")
    return "".join(out_lines)


def pack_package(pkg_dir: Path, *, version_override: str = "") -> tuple[bytes, str, PackageManifest]:
    """Pack a package directory into a clean, deterministic ``.tar.gz`` tarball.

    Excludes ``__pycache__``, ``.pyc``, compiled binaries (``.so``), ``.DS_Store``, and ``.git``.
    When ``version_override`` is provided, rewrites ``version`` inside the archived ``package.toml``
    without mutating the source directory on disk.
    """
    src = pkg_dir.resolve()
    if src.is_file() and src.name == PACKAGE_FILE:
        src = src.parent
    manifest_file = src / PACKAGE_FILE
    if not manifest_file.is_file():
        raise ValueError(f"not a package directory (missing {PACKAGE_FILE}): {src}")

    pkg = load_package(src)
    validate_package_tree(src, pkg.entry.units_root, pkg_name=pkg.name)
    effective_manifest_bytes: bytes | None = None
    if version_override.strip():
        patched = _rewrite_package_version_toml(manifest_file.read_text(encoding="utf-8"), version_override.strip())
        effective_manifest_bytes = patched.encode("utf-8")
        pkg = replace(pkg, version=version_override.strip())
    parse_version(pkg.version)

    buf = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tf,
    ):
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
            for fname in sorted(filenames):
                if fname in _SKIP_FILES or fname.startswith("._"):
                    continue
                if Path(fname).suffix.lower() in _SKIP_SUFFIXES:
                    continue
                fpath = Path(dirpath) / fname
                if fpath.is_symlink():
                    raise ValueError(f"package {pkg.name!r} contains forbidden symlink {fpath.relative_to(src).as_posix()!r}")
                files.append(fpath)
        for fpath in sorted(files):
            rel = fpath.relative_to(src).as_posix()
            data = effective_manifest_bytes if (rel == PACKAGE_FILE and effective_manifest_bytes is not None) else fpath.read_bytes()
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = 0o755 if os.access(fpath, os.X_OK) else 0o644
            tf.addfile(info, io.BytesIO(data))

    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest(), pkg


def _detect_git_provenance(path: Path) -> tuple[str, str, str]:
    """Best-effort ``(repo_url, branch, commit_sha)`` for ``path``."""
    cwd = path if path.is_dir() else path.parent

    def _git(*args: str) -> str:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            return proc.stdout.strip() if proc.returncode == 0 else ""
        except OSError:
            return ""

    return (
        _git("config", "--get", "remote.origin.url"),
        _git("rev-parse", "--abbrev-ref", "HEAD"),
        _git("rev-parse", "HEAD"),
    )


def _detect_publisher(explicit: str = "") -> str:
    if explicit.strip():
        return explicit.strip()
    cfg = read_user_config()
    if isinstance(cfg.get("publisher"), str) and cfg["publisher"].strip():
        return str(cfg["publisher"]).strip()
    try:
        proc = subprocess.run(["git", "config", "--get", "user.name"], capture_output=True, text=True, timeout=2.0, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    try:
        return getpass.getuser()
    except Exception:
        return "anonymous"


def manifest_from_index_record(rec: dict[str, Any], registry_url: str, *, cache_dir: Path | None = None) -> PackageManifest:
    """Construct a lazy :class:`PackageManifest` from a registry ``/v1/index.json`` release entry."""
    base = registry_url.rstrip("/")
    m = rec.get("manifest") or {}
    compat_raw = m.get("compat") or {}
    provides_raw = m.get("provides") or {}
    requires_raw = m.get("requires") or {}
    recommends_raw = m.get("recommends") or {}
    entry_raw = m.get("entry") or {}
    verify_raw = m.get("verify") or {}
    adapt_raw = m.get("adapt") or {}
    prov = rec.get("provenance") or {}

    name = validate_package_name(str(rec.get("name") or m.get("name") or ""))
    version = str(rec.get("version") or m.get("version") or "").strip()
    parse_version(version)
    sha256 = validate_sha256(str(rec.get("sha256") or ""))
    art_path = str(rec.get("artifact_path") or "").strip()
    if "://" in art_path and not is_http_registry(art_path):
        raise ValueError(f"index record for {name}@{version} has disallowed artifact URL scheme: {art_path!r}")
    if is_http_registry(art_path):
        art_url = art_path
    elif art_path.startswith("/"):
        art_url = f"{base}{art_path}"
    elif art_path:
        art_url = f"{base}/{art_path}"
    else:
        raise ValueError(f"index record for {name}@{version} missing artifact_path")
    if not is_http_registry(art_url):
        raise ValueError(f"index record for {name}@{version} has disallowed artifact URL scheme: {art_url!r}")

    cdir = cache_dir if cache_dir is not None else default_cache_dir()
    cache_pkg_root = (cdir / "pkg").resolve()
    virtual_root = (cache_pkg_root / name / version / sha256[:12]).resolve()
    if not virtual_root.is_relative_to(cache_pkg_root):
        raise ValueError(f"index record for {name}@{version} resolves outside cache root")

    raw_roles = m.get("unit_service_roles") or ()
    service_roles: list[tuple[str, str, str]] = []
    for item in raw_roles:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            service_roles.append((str(item[0]), str(item[1]), str(item[2])))

    remote = RemoteOrigin(
        registry_url=base,
        artifact_url=art_url,
        sha256=sha256,
        variant_key=str(rec.get("variant_key") or ""),
        publisher=str(rec.get("publisher") or ""),
        published_at=str(rec.get("published_at") or ""),
        git_repo=str(prov.get("repo") or ""),
        git_branch=str(prov.get("branch") or ""),
        git_commit=str(prov.get("commit") or ""),
        yanked=bool(rec.get("yanked", False)),
        yank_reason=str(rec.get("yank_reason") or ""),
    )
    return PackageManifest(
        name=name,
        version=version,
        category=str(m.get("category") or rec.get("category") or ""),
        description=str(m.get("description") or ""),
        root=virtual_root,
        tags=tuple(str(x) for x in (m.get("tags") or ())),
        compat=CompatSpec(
            rsinfer=str(compat_raw.get("rsinfer", ">=0.1.0,<1.0.0")),
            python=str(compat_raw.get("python", ">=3.12")),
            devices=tuple(str(x) for x in (compat_raw.get("devices") or ("cpu", "cuda"))),
            archs=tuple(str(x) for x in (compat_raw.get("archs") or ())),
            cuda=str(compat_raw.get("cuda", "")),
            python_packages=tuple(str(x) for x in (compat_raw.get("python_packages") or ())),
        ),
        provides=ProvidesSpec(
            services=tuple(str(x) for x in (provides_raw.get("services") or ())),
            capabilities=tuple(str(x) for x in (provides_raw.get("capabilities") or ())),
            models=tuple(str(x) for x in (provides_raw.get("models") or ())),
        ),
        requires=RequiresSpec(
            packages=tuple(str(x) for x in (requires_raw.get("packages") or ())),
            capabilities=tuple(str(x) for x in (requires_raw.get("capabilities") or ())),
        ),
        recommends=RecommendsSpec(
            packages=tuple(str(x) for x in (recommends_raw.get("packages") or ())),
        ),
        entry=EntrySpec(
            units_root=str(entry_raw.get("units_root", "units")),
            recipe=str(entry_raw.get("recipe", "")),
        ),
        verify=VerifySpec(
            pytest=tuple(str(x) for x in (verify_raw.get("pytest") or ())),
        ),
        adapt=AdaptSpec(
            design=str(adapt_raw.get("design", "")),
            notes=str(adapt_raw.get("notes", "")),
        ),
        remote=remote,
        _cached_units=tuple(str(x) for x in (m.get("units") or ())),
        _cached_service_roles=tuple(service_roles),
        _cached_digest=str(rec.get("content_digest") or ""),
    )


def fetch_remote_variants(
    registry_url: str,
    *,
    cache_dir: Path | None = None,
    offline: bool = False,
    timeout_s: float = 10.0,
) -> dict[str, tuple[PackageManifest, ...]]:
    """Fetch ``/v1/index.json`` from an HTTP registry and return lazy :class:`PackageManifest` variants."""
    base = registry_url.rstrip("/")
    cdir = cache_dir if cache_dir is not None else default_cache_dir()
    idx_cache_dir = cdir / "index"
    idx_cache_file = idx_cache_dir / f"{hashlib.sha256(base.encode('utf-8')).hexdigest()[:16]}.json"

    data: dict[str, Any] | None = None
    if offline:
        if not idx_cache_file.is_file():
            raise RegistryError(f"offline mode requested but no cached index found for {base}")
        data = json.loads(idx_cache_file.read_text(encoding="utf-8"))
    else:
        url = f"{base}/v1/index.json"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = _read_bounded_http(resp, _MAX_INDEX_BYTES, f"index {url}")
            data = json.loads(raw.decode("utf-8"))
            idx_cache_dir.mkdir(parents=True, exist_ok=True)
            idx_cache_file.write_bytes(raw)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise RegistryError(f"failed to fetch package index from {url}: {exc}") from exc

    assert data is not None
    pkgs_raw = data.get("packages") or {}
    out: dict[str, tuple[PackageManifest, ...]] = {}
    for name, releases in pkgs_raw.items():
        if not isinstance(releases, list):
            continue
        variants: list[PackageManifest] = []
        for rec in releases:
            if not isinstance(rec, dict):
                continue
            try:
                variants.append(manifest_from_index_record(rec, base, cache_dir=cdir))
            except ValueError as exc:
                print(f"warning: skipping invalid remote index record from {base}: {exc}", file=sys.stderr)
        if variants:
            out[str(name)] = tuple(variants)
    return out


def _safe_extract_into(tarball_bytes: bytes, dest: Path) -> None:
    dest_resolved = dest.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(tarball_bytes), mode="r:gz") as tf:
            members = tf.getmembers()
            if len(members) > _MAX_TAR_MEMBERS:
                raise RegistryError(f"remote package tarball exceeds {_MAX_TAR_MEMBERS} file limit")
            for member in members:
                raw_name = member.name
                if raw_name.startswith("/") or "\\" in raw_name or ".." in Path(raw_name).parts:
                    raise RegistryError(f"unsafe tarball path {raw_name!r}")
                if member.issym() or member.islnk():
                    raise RegistryError(f"refusing symlink in remote package tarball: {raw_name!r}")
                target = (dest_resolved / raw_name).resolve()
                if not target.is_relative_to(dest_resolved):
                    raise RegistryError(f"tarball path escapes target dir: {raw_name!r}")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is not None:
                        with open(target, "wb") as dst_fh:
                            while True:
                                chunk = src.read(65536)
                                if not chunk:
                                    break
                                total_bytes += len(chunk)
                                if total_bytes > _MAX_UNCOMPRESSED_BYTES:
                                    raise RegistryError(
                                        f"remote package tarball exceeds {_MAX_UNCOMPRESSED_BYTES // (1024 * 1024)} MiB uncompressed limit"
                                    )
                                dst_fh.write(chunk)
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise RegistryError(f"corrupt remote package tarball: {exc}") from exc


def _set_files_readonly(root: Path) -> None:
    """Mark extracted cache files read-only so symlink-mode edits cannot silently poison shared cache."""
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            try:
                mode = fpath.stat().st_mode
                fpath.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            except OSError:
                pass


def materialize_package(
    pkg: PackageManifest,
    *,
    cache_dir: Path | None = None,
    offline: bool = False,
    timeout_s: float = 30.0,
) -> PackageManifest:
    """Download, verify SHA-256, cache, and load a remote :class:`PackageManifest` on disk."""
    if pkg.remote is None:
        return pkg
    try:
        safe_name = validate_package_name(pkg.name)
        parse_version(pkg.version)
        sha = validate_sha256(pkg.remote.sha256)
    except ValueError as exc:
        raise RegistryError(f"invalid remote package metadata for {pkg.name!r}@{pkg.version!r}: {exc}") from exc
    if not is_http_registry(pkg.remote.artifact_url):
        raise RegistryError(
            f"refusing non-HTTP(S) artifact URL for {safe_name}@{pkg.version}: {pkg.remote.artifact_url!r}"
        )

    cdir = cache_dir if cache_dir is not None else default_cache_dir()
    cache_pkg_root = (cdir / "pkg").resolve()
    target_dir = (cache_pkg_root / safe_name / pkg.version / sha[:12]).resolve()
    if not target_dir.is_relative_to(cache_pkg_root):
        raise RegistryError(f"cache path for {safe_name}@{pkg.version} escapes cache root {cache_pkg_root}")

    if (target_dir / PACKAGE_FILE).is_file():
        loaded = load_package(target_dir)
        if loaded.name != safe_name or loaded.version != pkg.version:
            raise RegistryError(
                f"cached package identity mismatch at {target_dir}: expected {safe_name}@{pkg.version}, "
                f"found {loaded.name}@{loaded.version}"
            )
        return replace(loaded, remote=pkg.remote)

    if offline:
        raise RegistryError(
            f"offline mode requested but {safe_name}@{pkg.version} ({sha[:12]}) is not cached at {target_dir}"
        )

    req = urllib.request.Request(pkg.remote.artifact_url)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = _read_bounded_http(resp, _MAX_ARTIFACT_BYTES, f"artifact {pkg.remote.artifact_url}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RegistryError(f"failed to download {pkg.remote.artifact_url}: {exc}") from exc

    got_sha = hashlib.sha256(raw).hexdigest()
    if got_sha != sha:
        raise RegistryError(
            f"SHA-256 mismatch for {safe_name}@{pkg.version}: expected {sha}, got {got_sha}"
        )

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".dl-{safe_name}-", dir=str(target_dir.parent)))
    try:
        _safe_extract_into(raw, tmp_dir)
        extracted_root = tmp_dir
        if not (extracted_root / PACKAGE_FILE).is_file():
            subdirs = [p for p in tmp_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
            if len(subdirs) == 1 and (subdirs[0] / PACKAGE_FILE).is_file():
                extracted_root = subdirs[0]
            else:
                raise RegistryError(f"downloaded tarball for {safe_name}@{pkg.version} missing {PACKAGE_FILE}")
        if extracted_root != tmp_dir:
            final_tmp = Path(tempfile.mkdtemp(prefix=f".dl-norm-{safe_name}-", dir=str(target_dir.parent)))
            shutil.rmtree(final_tmp)
            extracted_root.rename(final_tmp)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir = final_tmp
        loaded_tmp = load_package(tmp_dir)
        if loaded_tmp.name != safe_name or loaded_tmp.version != pkg.version:
            raise RegistryError(
                f"downloaded package identity mismatch: index advertised {safe_name}@{pkg.version}, "
                f"but tarball contains {loaded_tmp.name}@{loaded_tmp.version}"
            )
        validate_package_tree(tmp_dir, loaded_tmp.entry.units_root, pkg_name=loaded_tmp.name)
        _set_files_readonly(tmp_dir)
        try:
            tmp_dir.rename(target_dir)
        except OSError:
            # Concurrent cache populate won the race.
            shutil.rmtree(tmp_dir, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    loaded = load_package(target_dir)
    if loaded.name != safe_name or loaded.version != pkg.version:
        raise RegistryError(
            f"materialized package identity mismatch: expected {safe_name}@{pkg.version}, "
            f"got {loaded.name}@{loaded.version}"
        )
    return replace(loaded, remote=pkg.remote)


def materialize_artifact_url(
    name: str,
    version: str,
    artifact_url: str,
    sha256: str,
    *,
    registry_url: str = "",
    provenance_commit: str = "",
    cache_dir: Path | None = None,
    offline: bool = False,
    timeout_s: float = 30.0,
) -> PackageManifest:
    """Download and materialize a locked package directly from its recorded ``artifact_url``."""
    stub = PackageManifest(
        name=name,
        version=version,
        category="feature",
        description="",
        root=Path("/nonexistent"),
        remote=RemoteOrigin(
            registry_url=registry_url,
            artifact_url=artifact_url,
            sha256=sha256,
            git_commit=provenance_commit,
        ),
    )
    return materialize_package(stub, cache_dir=cache_dir, offline=offline, timeout_s=timeout_s)


def publish_package(
    pkg_dir: Path,
    registry_url: str,
    *,
    version_override: str = "",
    publisher: str = "",
    git_repo: str = "",
    git_branch: str = "",
    git_commit: str = "",
    auth_token: str = "",
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Pack and publish ``pkg_dir`` to ``registry_url``."""
    tarball_bytes, _, pkg = pack_package(pkg_dir, version_override=version_override)
    det_repo, det_branch, det_commit = _detect_git_provenance(pkg_dir)
    eff_publisher = _detect_publisher(publisher)
    eff_repo = git_repo or det_repo
    eff_branch = git_branch or det_branch
    eff_commit = git_commit or det_commit

    base = registry_url.rstrip("/")
    params = urlencode(
        {
            "publisher": eff_publisher,
            "git_repo": eff_repo,
            "git_branch": eff_branch,
            "git_commit": eff_commit,
        }
    )
    url = f"{base}/v1/publish?{params}"
    headers: dict[str, str] = {"Content-Type": "application/gzip"}
    token = auth_token.strip() or os.environ.get("RSINFER_REGISTRY_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for h_key, h_val in (
        ("X-RSInfer-Publisher", eff_publisher),
        ("X-RSInfer-Git-Repo", eff_repo),
        ("X-RSInfer-Git-Branch", eff_branch),
        ("X-RSInfer-Git-Commit", eff_commit),
    ):
        if h_val and h_val.isascii():
            headers[h_key] = h_val
    req = urllib.request.Request(
        url,
        data=tarball_bytes,
        method="POST",
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            err_msg = str(json.loads(body).get("error", body))
        except json.JSONDecodeError:
            err_msg = body
        raise RegistryError(f"publish {pkg.name}@{pkg.version} failed (HTTP {exc.code}): {err_msg}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RegistryError(f"failed to reach registry {base}: {exc}") from exc


def yank_package(
    name: str,
    version: str,
    registry_url: str,
    *,
    yanked: bool = True,
    reason: str = "",
    variant_key: str = "",
    auth_token: str = "",
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Yank or unyank ``name@version`` on ``registry_url``."""
    base = registry_url.rstrip("/")
    url = f"{base}/v1/packages/{quote(name, safe='')}/{quote(version, safe='')}/yank"
    payload = json.dumps({"yanked": yanked, "reason": reason, "variant_key": variant_key}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    token = auth_token.strip() or os.environ.get("RSINFER_REGISTRY_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            err_msg = str(json.loads(body).get("error", body))
        except json.JSONDecodeError:
            err_msg = body
        raise RegistryError(f"yank {name}@{version} failed (HTTP {exc.code}): {err_msg}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RegistryError(f"failed to reach registry {base}: {exc}") from exc
