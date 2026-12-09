---
name: rsinfer-packages
description: Use when developing, installing, removing, verifying, exporting, adapting, or publishing modular RSInfer packages (models, kernels, states, layers, policies, features) against a bare-core RSInfer engine or static/HTTP package registry — including transactional installs with 3-way local edit preservation, hot-reloading newly installed packages on a live engine, Tier-2 hardware adaptation (`pkg adapt`), Gate 0-3 verification, and non-intrusive core extension contracts.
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

### Hot-Installing New Packages Mid-RSI (Transactional & Edit-Safe)

Installing a new kernel, policy, or feature package into an active `--mode copy` RSI workspace is safe and preserves your in-progress edits:

```sh
./deploy/bin/rsinfer pkg install ./better-attention-pkg -w ./ws
./deploy/bin/rsinfer control apply --source ./ws --dry-run
./deploy/bin/rsinfer control apply --source ./ws --intent "hot-install new attention kernel"
```

- **Transactional staging:** New assemblies are built in an isolated staging directory and validated through Gate 0 + Gate 1 before swapping into place; any manifest, import, service-conflict, or local-conflict error rolls back atomically leaving `<workspace>` and `rsinfer.lock.toml` untouched.
- **3-way local edit preservation:** Using `.rsinfer/managed-files.json` SHA-256 baselines, edits you made to other packages and untracked files are preserved automatically; `LocalConflictError` is raised only when both you and the incoming package modified the exact same file (override explicitly with `--force-overwrite`).
- **Concurrency lock:** `pkg install`, `pkg remove`, and `control apply` share an inter-process `workspace_lock` to prevent concurrent workspace corruption.
- **Zero-restart activation:** New kernel packages register into `kernels.catalog@1`, explicit policy packages replace implicitly pulled default policies cleanly at the reload safepoint, and newly installed optional services trigger dependent reloads automatically via `core.deps`.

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
- **Target Profile inheritance & dynamic runtime probing:**
  - The initial `pkg init` / `pkg install` probes the host (or uses explicit `--device` / `--arch` / `--cuda` / `--with-runtime` / `--no-probe-runtimes`) and records `TargetProfile` in `rsinfer.lock.toml`.
  - Subsequent workspace operations inherit locked profile fields by default (e.g. passing `--arch sm90` retains the locked `cuda` and `runtimes`); pass `--reprobe` to re-detect the current host.
  - Package-declared `[compat].python_packages` are probed dynamically against the active interpreter when targeting the local host.

### Tier-2 Cross-Hardware Adaptation (`pkg adapt`)

When no pre-built variant matches the target GPU/runtime, `pkg install` (and `--json` output `near_matches[].adapt_cmd`) emits a ready-to-run adaptation command preserving the exact candidate package, `--workspace`, companion packages (`--with`), `--registry`, and profile flags:

```sh
./deploy/bin/rsinfer pkg adapt kernels-triton --device cuda --arch sm90 --out ./adapted-triton
```

The generated scaffold directory contains:
- `<pkg>/`: editable copy of the source package;
- `adapt_plan.json`: `source_package`, `target_profile`, `compatibility_diff`, `verify_companions`, and executable `verify_commands`;
- `ADAPT_PROMPT.md`: structured porting brief including `DESIGN.md` context.

Edit **only inside `<out>/<pkg>/`** (updating code and `[compat]` in `package.toml`), run `verify_commands` from `adapt_plan.json` (which assembles a verification workspace with all original companions + the adapted package and runs Gate 0–3), then install `<out>/<pkg>` back into your production workspace and hot-apply.

## Registry Layering & Resolution Rules

- **Source priority:**
  1. Direct local package paths (`pkg install ./my-pkg`) — exclusively pinned for that package name; an incompatible local package fails loudly instead of silently falling back to a registry copy.
  2. Explicit `--registry <dir-or-url>` flags in order (unreachable explicit registries fail loudly).
  3. Already-locked packages in the workspace.
  4. `RSINFER_REGISTRY` environment variable, then configured registries (`set-registry` / `add-registry` in order), then `RSINFER_PKG_PATH`.
- When resolving a version constraint (e.g. `qwen38` or `qwen38>=0.1.0`), the resolver collects candidate releases across all configured registries and selects the highest compatible non-yanked version; for an identical `(name, version)` present in multiple registries, the **first configured registry wins**.
- **Yanked releases** are skipped for unpinned / range specs, but remain installable by exact pin (`pkg install foo==0.2.1`, with a warning) so existing lockfiles remain reproducible.
- Use `--offline` to resolve strictly from local directories and the local download cache without network access.

## Package Layout, Authoring & Core Extension Contracts

Every package is a self-contained directory containing:

```text
<package-dir>/
├── package.toml          # Metadata, compat, provides, requires, recommends, verify
├── DESIGN.md             # Optional: design context fed to pkg adapt
├── units/                # Overlay merged into <workspace>/engine/
│   └── <namespace>/<unit>/{__init__.py,unit.toml,unit.py}
├── recipe.py             # Optional (model packages): CLI flags & topology recipe
└── tests/                # Optional: self-contained Gate-3 pytest suites
```

Annotated `package.toml` example:

```toml
[package]
name = "my-custom-kernel"
version = "0.1.0"
category = "kernel"                    # model | state | layer | policy | kernel | feature
description = "Optimized attention kernel for SM100."
tags = ["attention", "sm100"]

[compat]
rsinfer = ">=0.1.0,<1.0.0"
python = ">=3.12"
devices = ["cuda"]                     # ["cpu", "cuda"] or ["cuda"]
archs = ["sm100"]                      # empty = any GPU arch; e.g. ["sm90", "sm100"]
cuda = ">=12.8"                        # optional CUDA version constraint
python_packages = ["triton"]           # required Python runtime packages (probed dynamically)

[provides]
services = []                          # unit.toml service names (checked for exclusive conflicts)
capabilities = ["op.pack.my_attn@1"]   # virtual capabilities for capability-based resolution
models = []                            # model packages only: HF config architectures

[requires]
packages = ["kernels-reference"]       # hard dependencies (name, name==ver, or PEP 440 range)
capabilities = []                      # virtual capabilities resolved to any compatible provider

[recommends]
packages = []                          # optional accelerators skipped with reasons if incompatible

[entry]
units_root = "units"
recipe = ""                            # model packages only: e.g. "recipe.py"

[verify]
pytest = ["tests/test_my_attn.py"]     # Gate-3 isolated test paths (must exist)

[adapt]
design = "DESIGN.md"
notes = "Porting hints for new GPU architectures."
```

### Non-Intrusive Core Extension Points

Packages **cannot** overwrite framework core paths (`engine/core/`, `engine/unit/`, `engine/framework.toml`) or escape the workspace via `..` / absolute paths — both `package.toml` loading and workspace installation strictly reject them. Never put model-specific branches, reverse `importlib.import_module("kernels...")`, or GPU DSL imports into bare-core `engine/`. Instead, plug in through `engine/core/contracts/`:

- **Kernels (`kernel`)**: Register `Implementation(Solution(...), fn)` into `kernels.catalog@1`; layers resolve definitions via `catalog.select(...)` / `layers.solutions.Kernels`. Put shared GPU helpers in a lower-level kernel package declared under `[requires].packages` to avoid circular dependencies.
- **Policies (`policy`)**: Provide `policy.order@1` / `policy.compose@1` / `policy.rebalance@1`; explicit installs replace implicitly pulled default policies automatically.
- **States (`state`)**: Implement `core.contracts.storage.StateStore` and size pools through `state.holder@1` (`StateHolder.size` supports optional `extra_item_bytes` and `fixed_items`).
- **Features (`feature`)**: Attach via optional services — e.g. `state.host_cache@1` (`StoreAttachment` / `HostCache`) and `ledger.tier@1` (`LedgerTierFactory`).
- **Models (`model`)**: Provide `model@1` + `recipe.py` (keep model-specific layers that import model configs inside the same `model` package to avoid circular package dependencies). Use explicit contracts for advanced capabilities:
  - Declarative prefix-cache checkpoints via `StateDecl.{checkpoint_mode, checkpoint_align, slots_per_request}` (pure paged KV models work out of the box with `RadixLedger`);
  - Backend capabilities via `CommitBackend` (`commit`), `FetchBackend` (`fetch`), and optional `model.draft_backends`;
  - Custom speculative decoding / fused draft CUDA graphs via `model.spec_plugin` (`SpecPlugin`);
  - Optional lifecycle and loader hooks via `IdleCaptureModel`, `StepCallbackModel`, `ModelTransferDescriptor`, and `SelectiveWeightLoader`.

## Gate 0–3 Verification & `[verify].pytest` Rules

`./deploy/bin/rsinfer pkg verify -w ./ws [--pyright] [--pytest]` validates the **candidate `<ws>/engine/`** across four gates:

- **Gate 0 (`gate0.layout`)**: Verifies `engine/framework.toml` and every locked package layout in `rsinfer.lock.toml`.
- **Gate 1 (`gate1.check_tree`)**: Runs `core.manifest.checks.check_tree` across all unit manifests, cross-unit import rules, config reads/writes, and per-role exclusive service collisions.
- **Gate 2 (`gate2.pyright`, `--pyright`)**: Runs strict pyright pinned exclusively to the candidate `<ws>/engine/`.
- **Gate 3 (`gate3.pytest`, `--pytest`)**: Executes all `[verify].pytest` test suites in isolation with `RSINFER_VERIFY_ENGINE=<ws>/engine` and `PYTHONPATH=<ws>/engine:...` (missing paths fail Gate 3). Tests should locate the assembled tree via `tests.units.support.engine_tree.assembled_engine()`.

**Golden rule for `[verify].pytest`:** Every package's verify tests must depend **only** on that package itself and packages declared in its `[requires]`. For example, CPU-compatible packages (`devices = ["cpu", "cuda"]` such as `kernels-reference` or `layers-common`) must not import CUDA-only packages in their verify tests, so standalone CPU verification always succeeds.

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
