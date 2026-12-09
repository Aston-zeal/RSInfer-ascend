# RSInfer 新模型包四层单元骨架模板

起手新建模型包 `<m>` 时，直接对照以下最小包结构与清单骨架（参考 `open-agent-infra/rsinfer-packages` 中的 `qwen38` 与 `ds1017` 约定），再按目标模型结构逐步填入逻辑。

```text
<model-pkg>/
├── package.toml
├── recipe.py
├── DESIGN.md                        # 可选：供 pkg adapt 跨架构适配参考
├── units/
│   ├── models/
│   │   ├── <m>_config.py            # 单元外共享库：HF config 解析与 StateDecl 构造
│   │   └── <m>/
│   │       ├── __init__.py
│   │       ├── unit.toml
│   │       └── unit.py
│   └── layers/                      # 仅需专属复合层时提供；标准架构直接复用 layers-std
│       └── <m>/
│           ├── __init__.py
│           ├── unit.toml
│           └── unit.py
└── tests/
    └── test_<m>.py                  # 包内自包含 Gate 3 CPU 单元测试
```

---

## 1. 模型包清单：`<model-pkg>/package.toml`

```toml
[package]
name = "<m>"
version = "0.1.0"
category = "model"
description = "<Model Family> model package for RSInfer."
tags = ["<m>", "llm"]

[compat]
rsinfer = ">=0.1.0,<1.0.0"
python = ">=3.12"
devices = ["cpu", "cuda"]

[provides]
services = ["model@1", "layers.<m>@1"]
capabilities = ["model.<m>@1"]
models = ["<HFArchitectureClass>"]

[requires]
packages = ["layers-common", "state-kv-paged", "kernels-reference", "kernels-<m>"]
capabilities = ["policy.order@1", "policy.compose@1"]

[recommends]
packages = ["kernels-triton", "kernels-flashinfer", "kernels-cuda", "kernels-<m>-sglang"]

[entry]
units_root = "units"
recipe = "recipe.py"

[verify]
pytest = ["tests/test_<m>.py"]
```

---

## 2. 模型装配单元：`units/models/<m>/unit.toml`

```toml
[unit]
id = "models.<m>"
kind = "logic"
process = ["worker"]
entry = "models.<m>.unit:Unit"

[provides]
services = ["model@1"]

[requires]
# Reuse existing state and shared layers whenever possible
services = [
  "state.weights@1",
  "state.holder@1",
  "state.kv.paged@1",
  # Optional: "state.gdn.slots@1", "state.swa.slots@1", "comm.group@1"
  "layers.embedding@1",
  "layers.<m>@1",
]

[reads]
config = [
  "model.path",
  "model.hf_config",
  "model.dtype",
  "state.kv.page_size",
  "weights.path",
  "<m>.backend",
]
```

> 配置与状态声明放在单元目录外的普通库 `units/models/<m>_config.py`（含 `ModelConfig.from_hf()` 与 `states(cfg, page_size)`），供 `models.<m>`、`layers.<m>` 和 `recipe.py` 共用，避免 `manifest.cross_unit_import`。若模型含自定义 slot 状态，在 `StateDecl` 中显式设置 `checkpoint_mode`（`"track"` / `"snapshot"`）、`checkpoint_align` 和 `slots_per_request`。

---

## 3. 批处理层单元：`units/layers/<m>/unit.toml`

```toml
[unit]
id = "layers.<m>"
kind = "logic"
process = ["worker"]
entry = "layers.<m>.unit:Unit"

[provides]
services = ["layers.<m>@1"]

[requires]
services = [
  "kernels.catalog@1",
  "state.kv.paged@1",
  # Optional: "state.gdn.slots@1", "state.swa.slots@1", "comm.group@1"
]

[capabilities]
accept_config = true

[config]
"<m>.backend" = { type = "str", default = "auto", binding = "startup", doc = "Layer kernel backend: auto, reference, sglang (or vllm)." }
"<m>.prefill_backend" = { type = "str", default = "", binding = "startup", doc = "Prefill/mixed backend; empty inherits <m>.backend." }
"<m>.decode_backend" = { type = "str", default = "", binding = "startup", doc = "Decode backend; empty inherits <m>.backend." }

[reads]
config = [
  "model.path",
  "model.hf_config",
  "batch.max_context_len",
  "alloc.radix_cache",
]
```

**`units/layers/<m>/unit.py` 关键模式（使用 `layers-common` 提供的 `layers.solutions.Kernels`）**：

```python
from layers.solutions import Kernels

# In backend __init__:
self.kernels = Kernels(catalog, config, prefix="<m>")

# In backend resolve(states) (called by core.plan at startup / reload):
def resolve(self, states) -> dict[str, dict[str, str]]:
    calls = {
        "prefill": {
            "<m>.attn_prefill@1": {"heads": self.cfg.num_attention_heads},
            "<m>.moe@1": {"experts": self.cfg.n_routed_experts},
        },
        "decode": {
            "<m>.attn_decode@1": {"heads": self.cfg.num_attention_heads},
            "<m>.moe@1": {"experts": self.cfg.n_routed_experts},
        },
    }
    return self.kernels.resolve(calls, shared=frozenset())
```

> 关键要求：`prepare()` 必须一次性为整批请求构造 batched 元数据，并处理 **0 行输出中间 prefill 分块**；decode 路径尽量零 host sync、使用固定容量静态 buffer 以便 `core.plan` 捕获 CUDA Graph。如需投机验证后提交循环状态，实现 `core.contracts.plan.CommitBackend`（`commit(steps, track_steps)`）；如需图外预取，实现 `FetchBackend`（`fetch(input_ids, positions)`）。

---

## 4. Kernel 定义与纯 PyTorch 参照包：`kernels-<m>`

`units/kernels/<m>/unit.toml`：

```toml
[unit]
id = "kernels.<m>"
kind = "logic"
process = ["worker"]
entry = "kernels.<m>.unit:Unit"

[requires]
services = ["kernels.catalog@1"]
```

- 在 `units/kernels/<m>/unit.py` 中注册本模型新增的 `Definition`、`Tolerance`（明确区分 `EXACT` / `TIGHT` / `LOOSE` / `CHAINED`）和纯 PyTorch 参照实现（CPU/GPU 均可运行）。
- 量化/反量化、scale 打包、缓存格式编解码放在共享库 `units/kernels/<m>_formats.py`。

---

## 5. 上游生产 Kernel 包

### 5a. Python / Triton / FlashInfer / DeepGEMM 后端包：`kernels-<m>-sglang`（或 `-vllm`）

`units/kernels/<m>_sglang/unit.toml`：

```toml
[unit]
id = "kernels.<m>_sglang"
kind = "logic"
process = ["worker"]
entry = "kernels.<m>_sglang.unit:Unit"

[requires]
services = ["kernels.catalog@1"]
```

- 在包的 `package.toml` `[compat]` 中准确声明 `devices = ["cuda"]`、`archs`、`cuda` 与 `python_packages`；
- 仅在有 CUDA 设备时注册 solution；显存 workspace / autotune 句柄通过 `ctx.effect(cleanup)` 登记清理；
- 禁止 `import sglang` / `import vllm`；文件头注明上游来源 commit，并在目录放置 `LICENSE.sglang` / `LICENSE.vllm`。

### 5b. 确需编译的 C++/CUDA 后端包：`kernels-<m>-cuda`

`units/kernels/<m>_cuda/unit.toml`：

```toml
[unit]
id = "kernels.<m>_cuda"
kind = "logic"
process = ["worker"]
entry = "kernels.<m>_cuda.unit:Unit"
# Compiled ahead of reload in an isolated build process while the engine serves
build = "kernels.<m>_cuda.ops:build"

[requires]
services = ["kernels.catalog@1"]
```

- 仅搬运当前模型实际命中的最小必要源码，剔除其他模型与未调用分支；参考 `rsinfer-packages` 中的 `kernels-cuda`（`kv_store_cu.py`）。

---

## 6. 部署配方：`<model-pkg>/recipe.py`

```python
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

NAME = "<m>"
SERVED_NAME = "<Served-Model-Name>"
PAGE_SIZE = 64  # match upstream default page size
ARCHITECTURES = frozenset({"<HFArchitectureClass>"})
MODEL_TYPES = frozenset({"<hf_model_type>"})

# List ONLY worker units exclusive to this model family.
# Do NOT list shared units (e.g., layers.embedding, state.kv_paged, state.gdn_slots, kernels.triton).
WORKER_ONLY = frozenset({
    "models.<m>",
    "layers.<m>",
    "kernels.<m>",
    "kernels.<m>_sglang",
    "kernels.<m>_cuda",
})


def matches(cfg: dict[str, Any]) -> bool:
    return bool(ARCHITECTURES & set(cfg.get("architectures") or [])) or cfg.get("model_type") in MODEL_TYPES


def add_arguments(group: argparse._ArgumentGroup) -> None:
    group.add_argument("--<m>-backend", default="auto", help="<m>.backend (auto, reference, sglang)")


def config(args: argparse.Namespace, cfg: dict[str, Any], model: Path) -> dict[str, Any]:
    import msgspec
    from models.<m>_config import ModelConfig, states

    model_cfg = ModelConfig.from_hf(cfg)
    decls = states(model_cfg, args.page_size)
    return {
        "alloc.states": msgspec.json.decode(msgspec.json.encode(decls)),
        "model.dtype": "bf16",
        "<m>.backend": getattr(args, "<m>_backend", "auto"),
        **({"model.hf_config": cfg} if args.layers else {"model.path": str(model)}),
    }
```

> `deploy/rsinfer.py` 会自动从已安装工作区的 `<ws>/.rsinfer/packages/<pkg>/recipe.py` 发现该配方，**无需修改裸核的 `deploy/rsinfer.py`**。完成后执行：
> ```sh
> ./deploy/bin/rsinfer pkg install ./<model-pkg> -w /tmp/ws-verify --mode copy
> ./deploy/bin/rsinfer pkg verify -w /tmp/ws-verify --pyright --pytest
> ```
