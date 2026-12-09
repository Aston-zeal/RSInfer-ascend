---
name: rsinfer-packages
description: Use when developing, installing, verifying, or publishing modular RSInfer packages (models, kernels, states, layers, policies, features) against a bare-core RSInfer engine or static/HTTP package registry.
---

# RSInfer Package System

RSInfer keeps the core engine (`engine/`) domain-agnostic and ships models, kernels, states, layers, scheduling policies, and features (such as `hicache` and `pd-disagg`) as modular packages.

## Quick Start: Bare Core + Package Install

```sh
# 1. Configure a package registry (static GitHub Pages URL, HTTP server, or local directory)
deploy/bin/rsinfer pkg config set-registry https://open-agent-infra.github.io/rsinfer-packages

# Optional: layer a private/team registry ahead of the public registry
deploy/bin/rsinfer pkg config set-registry http://127.0.0.1:8900
deploy/bin/rsinfer pkg config add-registry https://open-agent-infra.github.io/rsinfer-packages

# 2. Search available packages
deploy/bin/rsinfer pkg search qwen
deploy/bin/rsinfer pkg list

# 3. Install a model and optional features into a workspace
deploy/bin/rsinfer pkg install qwen38 hicache pd-disagg -w ./ws

# Multi-model workspace (opt-in when installing more than one model@1 package)
deploy/bin/rsinfer pkg install qwen38 ds1017 -w ./ws --allow-multiple-models

# 4. Run Gate 0-3 verification (layout, static check_tree, optional pyright & pytest)
deploy/bin/rsinfer pkg verify -w ./ws --pyright --pytest

# 5. Serve from the assembled workspace
deploy/bin/rsinfer serve --source ./ws --model /path/to/checkpoint --port 8000
```

## Package Layout

Every package is a self-contained directory containing:

```text
<package-dir>/
├── package.toml          # Metadata, compat, provides, requires, recommends, verify
├── units/                # Overlay merged into <workspace>/engine/
│   └── <namespace>/<unit>/{__init__.py,unit.toml,unit.py}
├── recipe.py             # Optional (model packages): CLI flags & topology recipe
└── tests/                # Optional: self-contained Gate-3 pytest suites
```

## Hosting a Static Registry (GitHub Pages + Releases)

`RegistryClient` only needs static HTTP reads (`GET /v1/index.json` and `GET <artifact_url>`). Generate a static registry from any packages directory:

```sh
deploy/bin/rsinfer pkg build-static /path/to/rsinfer-packages/packages \
  --out ./_site \
  --public-url https://open-agent-infra.github.io/rsinfer-packages

# Or point artifact URLs at GitHub Releases assets:
deploy/bin/rsinfer pkg build-static /path/to/rsinfer-packages/packages \
  --out ./_site \
  --public-url https://open-agent-infra.github.io/rsinfer-packages \
  --artifact-base-url https://github.com/open-agent-infra/rsinfer-packages/releases/download/v0.1.0
```

## Running a Mutable HTTP Registry Server

```sh
deploy/bin/rsinfer pkg serve-registry --host 0.0.0.0 --port 8900 --data-dir ./registry-data
deploy/bin/rsinfer pkg publish ./my-package --registry http://127.0.0.1:8900 --version 0.2.0.dev1
deploy/bin/rsinfer pkg yank my-package 0.2.0.dev1 --registry http://127.0.0.1:8900 --reason "superseded"
```
