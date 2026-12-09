# RSInfer Quickstart, Packages, and Live Updates

[English](quickstart.md) | [简体中文](quickstart_zh.md)

This guide walks through installing modular model/feature packages against a bare-core RSInfer checkout, starting an OpenAI-compatible serving engine, applying live configuration and unit-code changes without restarting, and exporting your RSI edits back into a versioned package. For full CLI details, see [deploy/README.md](../deploy/README.md) and [.claude/skills/rsinfer-packages/SKILL.md](../.claude/skills/rsinfer-packages/SKILL.md).

## 1. Set up the environment and registry

Activate a Python 3.12+ environment (or run `uv sync --python 3.12 --extra cpu` / `--extra gpu`) and point RSInfer at a package registry:

```bash
source /path/to/venv/bin/activate

# Configure the public static registry (or your own HTTP/local registry)
./deploy/bin/rsinfer pkg config set-registry https://open-agent-infra.github.io/rsinfer-packages

# Browse available model, kernel, state, layer, and feature packages
./deploy/bin/rsinfer pkg search
./deploy/bin/rsinfer pkg info qwen38
```

`./deploy/bin/rsinfer` automatically uses `RSINFER_PYTHON`, active `$VIRTUAL_ENV`/`$CONDA_PREFIX`, repo `.venv`, or `uv` (or invoke `python deploy/rsinfer.py` directly).

## 2. Install packages into a workspace and verify

Install a model package (and optional features such as `hicache`) into a workspace directory. Pass `--mode copy` if you plan to edit unit code in place for RSI; omit it for fast read-only symlinks.

```bash
# Single-GPU Qwen3.8 + HiCache (recommended GPU kernels installed automatically)
./deploy/bin/rsinfer pkg install qwen38 hicache -w ./ws-qwen --mode copy

# Or CPU-only / reference-only (skip recommended GPU kernel packages):
# ./deploy/bin/rsinfer pkg install qwen38 -w ./ws-qwen-cpu --no-recommends --mode copy

# Or 4xSM100 DeepSeek-V4.1-Flash (DS1017):
# ./deploy/bin/rsinfer pkg install ds1017 -w ./ws-ds --mode copy

# Run Gate 0-2 checks (layout, static unit manifest/import checks, pyright)
./deploy/bin/rsinfer pkg verify -w ./ws-qwen --pyright
```

## 3. Start serving and send requests

```bash
# Start in the background on GPU 0 (defaults: port 8000, run directory run/rsinfer)
./deploy/bin/rsinfer serve /path/to/Qwen3.8-27B \
  --workspace ./ws-qwen \
  --cuda-graph auto \
  --hicache-size 2 \
  --detach

# Or for 4xSM100 DS1017 (DP4/EP4):
# ./deploy/bin/rsinfer serve /path/to/DeepSeek-V4.1-Flash-1017 \
#   --workspace ./ws-ds --gpus 0,1,2,3 --cuda-graph auto --detach

# Show processes, HTTP and control endpoints, system identity, and /health
./deploy/bin/rsinfer status

# Stream a chat or completion request
./deploy/bin/rsinfer chat "Explain live updates in an inference engine in three sentences." --max-tokens 128
./deploy/bin/rsinfer complete "The capital of France is" --max-tokens 32
```

You can also use the OpenAI-compatible HTTP API (`/v1/models`, `/v1/chat/completions`, `/v1/completions`):

```bash
curl -s http://127.0.0.1:8000/v1/models

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"17 * 23 = ?"}],"max_tokens":32,"temperature":0}'
```

To generate a small synthetic checkpoint for CPU or unit testing without real weights:

```bash
./deploy/bin/rsinfer checkpoint --workspace ./ws-qwen --config /path/to/config-dir --layers 2 --out ./rand-ckpt --device cpu
```

## 4. Update the running engine live (`control apply`)

RSInfer manages code and state as units. When you edit config or code inside `./ws-qwen/engine/`, the control plane derives the minimal safe reload set and keeps GPU weights and KV caches resident.

### 4.1 Inspect topology and change history

```bash
./deploy/bin/rsinfer control status
./deploy/bin/rsinfer control logs
./deploy/bin/rsinfer control introspect | less
```

### 4.2 Toggle a live configuration key

```bash
./deploy/bin/rsinfer control apply --config '{"sched.overlap": false}' --dry-run
./deploy/bin/rsinfer control apply --config '{"sched.overlap": false}' --intent "disable overlap"
./deploy/bin/rsinfer control apply --config '{"sched.overlap": true}' --intent "restore overlap"
```

### 4.3 Live-reload scheduler policy code and inspect logs

The FCFS scheduling policy (`./ws-qwen/engine/policies/fcfs/unit.py`) runs in `sched-0`. Reloading it takes ~1–2 seconds without touching worker weights or CUDA graphs.

**1. Add a stderr log line to `Fcfs.order` in `./ws-qwen`:**

```bash
python - <<'PY'
from pathlib import Path
p = Path("ws-qwen/engine/policies/fcfs/unit.py")
s = p.read_text()
s = s.replace(
    "class Fcfs:\n    def order(self, waiting: Sequence[Candidate]) -> list[int]:\n",
    "import sys\n\n\nclass Fcfs:\n    def order(self, waiting: Sequence[Candidate]) -> list[int]:\n"
    "        if waiting:\n"
    "            print(f'[hot-reload-demo] ordering {len(waiting)} req(s)', file=sys.stderr, flush=True)\n",
)
p.write_text(s)
PY
```

**2. Check, preview the plan, and apply:**

```bash
./deploy/bin/rsinfer control check --source ./ws-qwen
./deploy/bin/rsinfer control apply --source ./ws-qwen --dry-run
./deploy/bin/rsinfer control apply --source ./ws-qwen --intent "demo fcfs hot reload"
```

**3. Send a request and verify the scheduler log:**

Per-process logs live at `<run>/host-a/snapshots/.run/<role>-<index>-<seq>/log`:

```bash
./deploy/bin/rsinfer chat "Hello!" --max-tokens 16
grep "hot-reload-demo" run/rsinfer/host-a/snapshots/.run/sched-0-*/log | tail -n 5
```

**4. Inspect modified packages, export a new package, or revert cleanly:**

```bash
# Inspect which installed package(s) were edited inside ./ws-qwen
./deploy/bin/rsinfer pkg status -w ./ws-qwen

# Export your modified package as a standalone versioned package ready for `pkg publish`
./deploy/bin/rsinfer pkg export policy-fcfs -w ./ws-qwen -o ./dist/policy-fcfs-v2 --version 0.2.0

# Or discard local workspace edits back to the locked package versions and live-apply:
./deploy/bin/rsinfer pkg sync -w ./ws-qwen --force-overwrite
./deploy/bin/rsinfer control apply --source ./ws-qwen --intent "revert demo"
```

### 4.4 In-flight requests and the framework boundary

- With requests in flight, `apply` declines non-live edits by default. Pass `--wait-empty [SECONDS]` to drain gracefully, or `--force` to abort active requests immediately.
- Edits to framework-core modules listed in [engine/framework.toml](../engine/framework.toml) return `escalate.restart_engine` and require a restart; all serving units (scheduler, policies, frontend, models, layers, kernels, state units) hot-reload without restarting.

## 5. Sleep, wake, or stop the engine

```bash
# Release GPU memory while keeping the control plane alive
./deploy/bin/rsinfer sleep --wait-empty

# Reload weights, rebuild state pools/graphs, and resume serving
./deploy/bin/rsinfer wake

# Stop all engine processes
./deploy/bin/rsinfer stop
```
