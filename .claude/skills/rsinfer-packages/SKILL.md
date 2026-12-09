---
name: rsinfer-packages
description: Use when developing, installing, verifying, exporting, adapting, or publishing modular RSInfer packages (models, kernels, states, layers, policies, features) against a bare-core RSInfer engine or static/HTTP package registry.
---

# RSInfer Package System

RSInfer keeps the core engine (`engine/`) domain-agnostic and ships models, hardware kernels, states, layers, scheduling policies, and optional features (such as `hicache`) as modular packages.

## Quick Start: Bare Core + Package Install

Use `./deploy/bin/rsinfer` (which respects `RSINFER_PYTHON`, active `$VIRTUAL_ENV`/`$CONDA_PREFIX`, repo `.venv`, or `uv`) or `python deploy/rsinfer.py`:

```sh
# 1. Configure a package registry (static GitHub Pages URL, HTTP server, or local directory)
./deploy/bin/rsinfer pkg config set-registry https://open-agent-infra.github.io/rsinfer-packages

# Optional: layer a private/team registry ahead of the public registry
./deploy/bin/rsinfer pkg config set-registry http://127.0.0.1:8900
./deploy/bin/rsinfer pkg config add-registry https://open-agent-infra.github.io/rsinfer-packages

# 2. Discover packages and inspect versions/dependencies
./deploy/bin/rsinfer pkg search qwen
./deploy/bin/rsinfer pkg list
./deploy/bin/rsinfer pkg info qwen38
./deploy/bin/rsinfer pkg info qwen38==0.1.0

# 3. Install a model and optional features into a workspace
#    Use --mode copy when you plan to edit unit code in place (RSI workflow).
#    Default --mode symlink points at read-only cached package files.
./deploy/bin/rsinfer pkg install qwen38 hicache -w ./ws --mode copy

# CPU-only / reference-only install (skip recommended GPU kernel packages):
./deploy/bin/rsinfer pkg install qwen38 -w ./ws-cpu --no-recommends

# Multi-model workspace (explicit opt-in when installing >1 model@1 package):
./deploy/bin/rsinfer pkg install qwen38 ds1017 -w ./ws-multi --allow-multiple-models

# Incremental layering from an existing workspace:
./deploy/bin/rsinfer pkg install hicache -w ./ws-plus --base-workspace ./ws

# 4. Run Gate 0-3 verification (streams per-gate progress; --json outputs pure JSON)
#    Note: --pyright requires pyright[nodejs] or node on PATH.
./deploy/bin/rsinfer pkg verify -w ./ws --pyright --pytest

# 5. Serve from the assembled workspace (prints readable startup progress on stderr while keeping raw logs in <run>/engine.log)
#    Ensure the active Python / RSINFER_PYTHON matches the kernel runtimes locked in rsinfer.lock.toml (e.g. deep_gemm/flash_mla for kernels-deepinfer).
./deploy/bin/rsinfer serve /path/to/checkpoint --workspace ./ws --port 8000
./deploy/bin/rsinfer checkpoint --workspace ./ws --config /path/to/checkpoint --out ./rand-ckpt
```

## Live RSI Edit -> Export -> Publish Workflow

When evolving a package on a live engine:

1. **Install in writable copy mode:**
   ```sh
   ./deploy/bin/rsinfer pkg install qwen38 -w ./ws --mode copy
   ```
2. **Start serving and iterate live on `./ws/engine/...`:**
   ```sh
   ./deploy/bin/rsinfer serve /path/to/model --workspace ./ws --detach
   # Edit files under ./ws/engine/<unit>/...
   ./deploy/bin/rsinfer control check --source ./ws
   ./deploy/bin/rsinfer control apply --source ./ws --dry-run
   ./deploy/bin/rsinfer control apply --source ./ws --intent "optimize unit"
   ```
3. **Inspect local modifications and export a clean package source directory:**
   ```sh
   ./deploy/bin/rsinfer pkg status -w ./ws
   ./deploy/bin/rsinfer pkg list -w ./ws       # shows [modified] next to edited packages
   ./deploy/bin/rsinfer pkg export qwen38 -w ./ws -o ./out/qwen38 --version 0.2.0
   ```
   > **Important:** Always export edits with `pkg export` (or author in a standalone package directory) before running `pkg publish`. Never publish `<workspace>/.rsinfer/packages/<name>/` directly — that directory stores the frozen install-time snapshot, not your live edits in `<workspace>/engine/`.
4. **Verify and publish:**
   ```sh
   ./deploy/bin/rsinfer pkg install ./out/qwen38 -w ./ws-verify
   ./deploy/bin/rsinfer pkg verify -w ./ws-verify --pyright --pytest
   ./deploy/bin/rsinfer pkg publish ./out/qwen38 --registry http://127.0.0.1:8900 --version 0.2.0
   ```

## Managing Workspaces (`remove`, `sync`, `adapt`)

- **Remove packages and prune unused transitive dependencies:**
  ```sh
  ./deploy/bin/rsinfer pkg remove hicache -w ./ws
  ```
  Refuses to remove packages that are still required by other installed packages (or not installed).
- **Re-sync a workspace from its `rsinfer.lock.toml`:**
  ```sh
  ./deploy/bin/rsinfer pkg sync -w ./ws                  # preserves local --mode copy edits
  ./deploy/bin/rsinfer pkg sync -w ./ws --force-overwrite # discards local edits and restores exact locked files
  ```
- **Adapt a package to a new hardware/environment target:**
  ```sh
  ./deploy/bin/rsinfer pkg adapt kernels-triton --device cuda --arch sm90 --out ./adapted-triton
  ```

## Registry Layering & Resolution Rules

- Registries are searched in configured order (`set-registry`, `add-registry`, `remove-registry`, `config show`).
- When resolving a version constraint (e.g. `qwen38` or `qwen38>=0.1.0`), the resolver collects candidate releases across all configured registries and selects the highest compatible non-yanked version; for an identical `(name, version)` present in multiple registries, the **first configured registry wins**.
- **Yanked releases** are skipped for unpinned / range specs, but remain installable by exact pin (`pkg install foo==0.2.1`, with a warning) so existing lockfiles remain reproducible.
- Use `--offline` to resolve strictly from local directories and the local download cache without network access.

## Package Layout & Core Boundary

Every package is a self-contained directory containing:

```text
<package-dir>/
├── package.toml          # Metadata, compat, provides, requires, recommends, verify
├── units/                # Overlay merged into <workspace>/engine/
│   └── <namespace>/<unit>/{__init__.py,unit.toml,unit.py}
├── recipe.py             # Optional (model packages): CLI flags & topology recipe
└── tests/                # Optional: self-contained Gate-3 pytest suites
```

Packages **cannot** overwrite framework core paths (`engine/core/`, `engine/unit/`, `engine/framework.toml`) or escape the workspace via `..` / absolute paths — both `package.toml` loading and workspace installation strictly reject them.

## Hosting a Static Registry (GitHub Pages + Releases)

`RegistryClient` only needs static HTTP reads (`GET /v1/index.json` and `GET <artifact_url>`). Generate or incrementally merge a static registry:

```sh
./deploy/bin/rsinfer pkg build-static /path/to/rsinfer-packages/packages \
  --out ./_site \
  --public-url https://open-agent-infra.github.io/rsinfer-packages

# Incrementally merge new releases with an existing index.json (copies existing relative artifacts & enforces digest immutability):
./deploy/bin/rsinfer pkg build-static ./new-packages \
  --out ./_site_v2 \
  --public-url https://open-agent-infra.github.io/rsinfer-packages \
  --merge-index ./_site/v1/index.json

# Or point artifact URLs at GitHub Releases assets:
./deploy/bin/rsinfer pkg build-static /path/to/rsinfer-packages/packages \
  --out ./_site \
  --public-url https://open-agent-infra.github.io/rsinfer-packages \
  --artifact-base-url https://github.com/open-agent-infra/rsinfer-packages/releases/download/v0.1.0
```

## Running a Mutable HTTP Registry Server

```sh
./deploy/bin/rsinfer pkg serve-registry --host 127.0.0.1 --port 8900 --data-dir ./registry-data
# For non-loopback hosts, require Bearer auth on write endpoints:
# ./deploy/bin/rsinfer pkg serve-registry --host 0.0.0.0 --port 8900 --data-dir ./registry-data --auth-token "$RSINFER_REGISTRY_TOKEN"
./deploy/bin/rsinfer pkg config set-publisher alice
./deploy/bin/rsinfer pkg publish ./my-package --registry http://127.0.0.1:8900 --version 0.2.0.dev1
./deploy/bin/rsinfer pkg yank my-package 0.2.0.dev1 --registry http://127.0.0.1:8900 --reason "superseded"
./deploy/bin/rsinfer pkg yank my-package 0.2.0.dev1 --registry http://127.0.0.1:8900 --undo
```

## Environment Variables

| Variable | Effect |
|---|---|
| `RSINFER_CONFIG` | Path to user config file (default `~/.config/rsinfer/config.toml`) |
| `RSINFER_PKG_CACHE` | Directory for cached registry indices and extracted packages (default `~/.cache/rsinfer`, storing `index/` and `pkg/` inside) |
| `RSINFER_REGISTRY` | Extra registry URL or local path prepended ahead of configured registries |
| `RSINFER_REGISTRY_TOKEN` | Optional Bearer token sent to authenticated HTTP registries on `publish` / `yank` (and enforced by `serve-registry`) |
| `RSINFER_PYTHON` | Explicit Python 3.12+ interpreter used by `./deploy/bin/rsinfer` |
