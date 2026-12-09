# RSInfer 四层单元架构规范（模型移植必读）

RSInfer 的核心价值在于**热更新与可演进性**：后续 RSI 优化需要能够单独热换某一个 kernel、调整某一种层的排布、或者只重载 `layers.<m>` 而不重新加载上百 GB 的模型权重。如果移植时把所有逻辑揉进一个单体单元，RSInfer 的核心优势会直接失效。

在 RSInfer 的 `core + packages` 架构下，所有具体模型、层、状态池与算子均以**独立包**形式开发与发布（参考官方公开包仓库 `open-agent-infra/rsinfer-packages`），通过 `rsinfer pkg install` 装配到 `<workspace>/engine/` 中运行。

---

## 一、四层职责切分（对照官方包范本）

官方包仓库里已有两个完整的真实范本可供直接参考：
- **标准共享层范本 — `qwen38`**：`packages/models/qwen38/` + 共享层包 `layers-common` / `layers-std` + 共享状态包 `state-kv-paged` / `state-gdn-slots` + 通用算子包 `kernels-{reference,triton,flashinfer,cuda,torch-graph}`。
- **专属复合架构范本 — `ds1017`**：`packages/models/ds1017/`（内含 `models.ds1017` 与 `layers.ds1017` 单元以及 `recipe.py`）+ `kernels-ds1017` + `kernels-tilelang` / `kernels-deepinfer` + `state-swa-slots` / `state-expert-placement`。

移植新模型 `<m>` 时，按以下四层清晰划分（各包内的 `units/` 会在装配后叠加进 `<workspace>/engine/`）：

| 层次 | 包内路径与单元 ID | 应该放什么 | 绝对不要放什么 |
|---|---|---|---|
| **1. 模型装配层** | `models/<m>/units/models/<m>/` (`models.<m>`) + `units/models/<m>_config.py` + `recipe.py` | 仅做“声明与装配”：<br>• 解析 HF `config.json` 与每层状态声明（`states()`，包含可选的 `StateDecl.{checkpoint_mode, checkpoint_align, slots_per_request}`）<br>• 向 `state.weights@1` 声明参数与量化 layout 标记（支持 `load_weights` / `refit`）<br>• 声明 `model.backends`、`model.stores`、`Assembly`<br>• 复用 `layers.embedding@1` 做词表嵌入与 LM head<br>• 前向只做高层循环，把子层计算委托给共享层或 `layers.<m>@1` | • **禁止**放 `upstream/` 算子源码或 C++/CUDA 编译逻辑<br>• **禁止**直接 import Triton / FlashInfer / DeepGEMM / vendored 算子<br>• **禁止**在 `forward` 里写逐请求 Python `for` 循环拆 batch |
| **2. 批处理层与 Backend** | 复用 `layers-std` 或模型包内 `units/layers/<m>/` (`layers.<m>`) | 组织一次**批处理**子层计算：<br>• `prepare()` 一次性构造 batched 元数据（页表、槽位、分块偏移、前缀快照位置等），且兼容 **0 行输出中间分块**与 CUDA Graph 固定 buffer<br>• 通过 `layers.solutions.Kernels`（由 `layers-common` 提供）按 `<m>.backend` / `<m>.prefill_backend` / `<m>.decode_backend` 解析全部 definition<br>• 在 `core.plan` 启动时汇报真实的 `resolve()` 映射表 | • **禁止**硬编码具体某一个 GPU kernel 绕过 `kernels.catalog@1`<br>• **禁止**在 CUDA Graph 捕获路径中做动态 tensor 分配或 host-device 同步（如 `.item()` / `.tolist()`） |
| **3. Kernel 定义与纯 PyTorch 参照** | `kernels/<m>/units/kernels/<m>/` (`kernels.<m>`) + `units/kernels/<m>_formats.py` | 定义“算什么”和“算对的标准”：<br>• 向 `kernels.catalog@1` 注册模型新增的 `<m>.*@1` `Definition`、`Tolerance` 和纯 PyTorch 参照 `Implementation`（参照尽量 batch 无关、CPU/GPU 均可跑）<br>• 共享库 `<m>_formats.py` 放量化/反量化、scale 打包、缓存记录编解码等纯格式函数（供 model、reference、tests 共用，避免跨单元 import） | • **禁止**要求 CUDA 才能加载（CPU CI / Gate 3 单测要跑通）<br>• **禁止**把上游专用 GPU 依赖（FlashInfer / DeepGEMM / nvcc）写进参照单元 |
| **4. 生产 Kernel 后端** | `kernels/<m>-sglang/units/kernels/<m>_sglang/`（或 `_vllm`）、`kernels/<m>-cuda/units/kernels/<m>_cuda/` | 承载可独立替换/热更新的 GPU 算子：<br>• 把搬运来的 Triton / FlashInfer / DeepGEMM / CuTe / CUDA 实现注册为同一 `<m>.*@1` definition 下对应 backend 的 `Solution`（可进图者满足 `CAPTURE` 能力）<br>• 在 `package.toml` `[compat]` 精确声明 `devices`、`archs`、`cuda`、`python_packages`<br>• 显存 workspace / 持久化缓存通过 `ctx.effect` 登记释放钩子<br>• 需要编译的 C++/CUDA 源码单列单元并在 `unit.toml` 配置 `build = "..."` | • **禁止** `import sglang` / `import vllm`<br>• **禁止**重复搬运 `kernels-triton` / `kernels-flashinfer` / `kernels-cuda` 已经提供的同类算子 |

> **如何判断新模型走“共享层（`qwen38` 风格）”还是“专属层（`ds1017` 风格）”？**
> - 若新模型是标准 Dense/MoE + 常规 GQA/GDN，优先直接依赖并复用 `layers-std` 的 `layers.attn`、`layers.gdn`、`layers.norm`、`layers.rope`、`layers.linear`、`layers.activation` 以及 `layers-common` 的 `layers.embedding`、`layers.sampler`。
> - 若新模型带特有的复合子层语义（如稀疏 MLA + Indexer/KPool、特殊残差连接或混合量化路由），在模型包内建立专属 `layers.<m>`，并在内部尽量复用已有共享包（例如 `layers-common`、`state-kv-paged`、`state-gdn-slots`、`kernels-triton`）。

---

## 二、反模式 vs 正模式（真实工程对照）

对照混合架构 MoE 模型移植中的典型教训（详见 [06-case-study-hybrid-moe-postmortem.md](06-case-study-hybrid-moe-postmortem.md)）：

| 维度 | 反模式（单体巨石实现） | 正模式（四层正交拆分） |
|---|---|---|
| `models.<m>` 规模 | 数十个文件、上万行代码（把 `upstream/` 和未裁剪 C++/CUDA `native_sources/` 全塞进模型目录） | 薄装配 ~200 行 + 独立配置库 |
| `core.plan:` 启动日志 | `"prefill": {"<m>.eager": ...}`（黑盒单点，看不到真实算子） | 完整列出每个 definition 各自解析出的 `sglang.*` / `triton.*` / `cuda.*` solution 及是否支持 `graph` |
| 批处理与 CUDA Graph | `Model.forward` 里按请求 Python `for` 循环，完全无法录图 | `layers.<m>.prepare()` 一次性构批，Decode 顺利捕获 CUDA Graph |
| 热换单个算子 | 改一行算子必须重载整坨巨石模型，且无法在 `backend=reference` / 生产后端 / 实验后端间切换 | 只重载对应 `kernels.*` 单元；`core.plan` 自动感知 `catalog.version` 变化并重解析/重录图 |
| 复用已有资产 | `layers-common`、`kernels-triton`、`core.kernels` 装了却完全空置 | 直接复用 `layers.embedding`、`state.kv_paged`、`state.gdn_slots`、`kernels.triton` |

---

## 三、跨单元边界与裸核扩展契约速查

1. **避免 `manifest.cross_unit_import`**：
   - 两个单元不能直接互相 `import` 对方单元目录下的模块；
   - 单元间共享的数据结构/格式/配置解析函数放在单元目录之外的普通库模块（如 `units/models/<m>_config.py`、`units/kernels/<m>_formats.py`），跨进程交接的契约才放裸核 `engine/core/contracts/`（遵守 `AGENTS.md` 对 `contracts/` 的收缩约定）。
   - 如果 `layers.<m>` 直接依赖 `models.<m>_config`，应把 `models.<m>` 与 `layers.<m>` 放在同一个模型包内，避免包间循环依赖。
2. **裸核 `engine/` 的显式扩展契约（禁止把模型特判写进 `engine/`）**：
   - `core.plan`、`executors.pytorch`、`core.state.alloc`、`frontend.http` 绝不写死任何具体模型或层服务名，也禁止在 `engine/` 内写 `importlib.import_module("kernels...")` 或 GPU DSL 依赖；
   - **标准模型发现**：核心从 `model@1` 读取 `model.assembly`、`model.backends`、`model.stores`；
   - **前缀缓存与状态池声明**（`core.contracts.state.StateDecl`、`core.contracts.storage.StateHolder`）：
     - 纯 paged KV 模型直接声明 `lifetime="request"` 即可开箱使用 `RadixLedger` 与 `HierarchicalLedger`；
     - 自定义 slot 状态种类在 `StateDecl` 中显式声明 `checkpoint_mode`（`"track"` / `"snapshot"`）、`checkpoint_align` 和 `slots_per_request`；
     - 需要额外按项计费或固定槽位池时，调用 `StateHolder.size(..., extra_item_bytes=..., fixed_items=...)`；
   - **Backend 能力协议**（`core.contracts.plan`）：
     - 投机验证后提交循环状态：层 backend 实现 `CommitBackend`（`commit(steps, track_steps)`），`core.plan` 自动识别，无需硬编码层名；
     - 图外预取（如跨 rank 查表）：层 backend 实现 `FetchBackend`（`fetch(input_ids, positions)`）；
     - 显式指定草稿模型使用的 backend 子集：在 `model@1` 上提供 `draft_backends`；
   - **自定义投机解码 / 融合 CUDA Graph**：在 `model@1` 上暴露 `spec_plugin` 实现 `core.contracts.plan.SpecPlugin`（`SpecCapabilities` + `validate_spec_config` + `prepare_graphs`/`capture_bucket`/`close_graphs` + `settle`/`prefill`/`step_decode(SpecDecodeContext)`）；
   - **可选模型生命周期与权重钩子**（`core.contracts.model`）：`IdleCaptureModel`（多 rank 空步参与 `idle()` / `prepare_idle()` / `capture_idle()`）、`StepCallbackModel`（`stepped()`）、`SelectiveWeightLoader`（`wants_weight` / `weight_rows`）、`ModelTransferDescriptor`（`draft_weight_prefixes` / `optional_state_layers`）。
3. **配方注册（模型包内 `recipe.py`）**：
   - 一个 worker 只装一族 `model@1`（多模型同工作区需显式 `--allow-multiple-models`）；
   - `WORKER_ONLY` 必须准确列出本模型家族独有的 worker 单元（供 `deploy/rsinfer.py serve` 和 `control apply --source` 自动裁剪其他模型家族的单元，同时保留共用单元如 `state.kv_paged`、`state.gdn_slots`、`kernels.triton`）；
   - 若权重含 FP8 / FP4 字节，`--dummy` 填浮点会全零，需像 `ds1017/recipe.py` 一样提供随机 checkpoint 生成函数供 `rsinfer checkpoint` 产出符合真实格式的测试权重。
4. **生命周期与 `ctx.effect`**：
   - 任何在 kernel 单元或模型单元里创建的持久化 GPU workspace、全局缓存、已编译句柄或外部状态，必须在加载时用 `ctx.effect(cleanup_fn)` 登记撤销逻辑，确保热重载与 rollback 零显存泄漏。
