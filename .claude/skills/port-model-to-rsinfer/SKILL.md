---
name: port-model-to-rsinfer
description: Port a new LLM architecture (e.g., Llama, Qwen, DeepSeek, or hybrid SSM/MoE models) from SGLang or vLLM onto RSInfer as modular packages with clean four-layer unit boundaries, numerical parity, and baseline-matching Prefill/Decode performance so subsequent RSI optimization starts from a solid foundation. Use whenever adding a new model package, refactoring a monolithic port, debugging numerical drift against SGLang/vLLM, or closing the performance gap to baseline.
---

# 新模型迁移到 RSInfer：从 SGLang / vLLM 到追平基线

本 Skill 用于指导 Agent 将一个**已有 SGLang 或 vLLM 支持的新模型**（如 Llama、Qwen、DeepSeek 或任意混合线性注意力 / MoE 架构）以独立模块化包的形式优雅地迁移到 RSInfer，完成 **四层单元拆分 → 独立上游算子接入 → 真实权重精度对齐 → 追平基线性能 → 交接进入 RSI 优化** 的全流程。

> **为什么强调“先牢固追平基线”**：追平 SGLang / vLLM 基线是后续所有 RSI（自动/热改）优化的地基。如果在移植阶段走捷径（自造低效算子、或把上游源码整包塞进 `models/` 破坏单元边界），后期既无法在框架内热换单个 kernel，也会让性能对比失去公平起点，甚至在长上下文、批处理或 CUDA Graph 阶段全面翻车。

先读 [AGENTS.md](../../../AGENTS.md)、[RSInfer 目录地图与热改开发](../rsinfer/SKILL.md) 与 [RSInfer 包管理与模块化工作区指南](../rsinfer-packages/SKILL.md)，再按本 Skill 的 6 个阶段推进。

---

## 五条不可违反的铁律

1. **不自造生产算子**：上游 SGLang / vLLM 已有验证过的 GPU 算子实现时，优先复用已有包与单元，其次搬运上游实现；纯 PyTorch 参照只放在 `kernels.<m>` 中做 CPU 单测与对拍基准，**绝不把“为了先跑通而手写的草稿”留在生产路径**。
2. **严守四层单元边界**：必须沿用官方包仓库（`open-agent-infra/rsinfer-packages`）现有范本（`qwen38` / `ds1017`）的 `models.<m>` → `layers.<m>` → `kernels.catalog@1` → `kernels.<m>_*` 结构。**绝不允许**把上游源码整包丢进 `models/<m>/upstream/` 让 `Model.forward` 直接调用，也禁止逐请求 Python `for` 循环绕过批处理与 `core.plan`。
3. **零上游运行时依赖 & 裁剪死代码**：RSInfer 运行时代码**严禁 `import sglang` 或 `import vllm`**（只依赖 PyTorch、Triton、FlashInfer、DeepGEMM 等底层库）。搬运源码时只拿该模型实际命中的路径和最小依赖，并注明上游 commit 与 `LICENSE`，严禁无裁剪整包搬运万行死代码。
4. **先追平基线，再做超越优化**：在真实语料上稳定追平 SGLang / vLLM 基线（通常达到基线 97%–100%+）之前，**不要提前引入自定义新优化**。先把“接漏、接偏、未启用上游同等机制”的差距清零，再另开分支做 RSI 优化。
5. **严守裸核 `engine/` 边界 & 在 Linux 验证**：新模型与新算子一律作为独立包开发（包含 `package.toml`、`recipe.py`、`units/`、`tests/`，经 `rsinfer pkg install` 装配到 `<workspace>/engine/`），**绝不允许在裸核 `engine/` 中硬编码任何具体模型名、专属投机解码 Graph、`importlib.import_module("kernels...")` 或跨单元私有属性探针**。需要接入自定义投机算法、状态检查点策略或生命周期钩子时，一律走 `engine/core/contracts/` 的显式协议（`SpecPlugin`、`CommitBackend`、`FetchBackend`、`StateDecl.{checkpoint_mode, checkpoint_align, slots_per_request}`、`IdleCaptureModel`、`StepCallbackModel`、`SelectiveWeightLoader` 等），尽量不碰 `engine/framework.toml` 列出的框架本体；全量 `uv run pyright`、`uv run pytest` 与 `rsinfer pkg verify --pyright --pytest` 必须在 Linux 上执行（不要在 macOS 上跑全量框架/IPC 测试）。

---

## 知识库与工具使用（所有阶段强制）

所有模型移植与后续性能优化都遵守 [AGENTS.md](../../../AGENTS.md) 的「模型优化的知识与证据闭环」。本 Skill 的阶段门禁之外，还必须执行：

- **Stage 0**：检索 `doc/evaluations/ascend_knowledge.py --search <术语>`，并盘点 CANNBot、msAgent、AKA、profiler、编译器和上游源码的实际路径/版本。无命中、缺失或未核实均如实记录，不得据此编造策略或工具。
- **Stage 0–2**：组件映射和候选契约同时记录知识卡片、固定来源、当前实际 baseline 与可复用 seed；上游参考实现只用于形成正确且公平的起点，不能用预期收益替代验收。
- **Stage 3–4**：分别保存独立算子、最小层集、单 rank、多 rank、整模与业务服务证据。profiling 与正式计时分窗，候选与当前最佳基线交替复测，并记录实际 solution、图/回退状态及投机解码有效产出。
- **Stage 5**：交接结果必须包含 `knowledge`、`tools`、`inputs`、`baseline`、`candidate`、`decision`、`unverified`，以及负收益和失败原因。增量收益是否保留与最终 SLO 是否达标分开判断；满足精度门槛的可复现增量收益可以保留并继续叠加。

---

## 六阶段标准工作流与强制门禁（Gates）

每个阶段必须满足对应的 **门禁（Gate）** 后才能进入下一阶段。

### Stage 0：摸底与基线环境锁定
- **锁定参照环境**：以目标 GPU 机器上**实际运行基线的 SGLang / vLLM 源码与 Python 环境**为准（记录 git commit、PyTorch / CUDA / FlashInfer / Triton / DeepGEMM 版本）。RSInfer 必须使用**一致的运行库版本**，避免因运行库不同白耗数小时查精度。
- **盘点模型特征与线上形态**：读懂目标模型的 `config.json` 与权重格式（Attention / Linear-Attn / MLA / MoE / 量化格式如 FP8 / FP4 / 特殊残差）、默认 `page_size`、状态张量 dtype（纯 paged KV 还是混合 slot 状态），以及目标开启的特性（如 Radix Prefix Cache、投机解码 MTP/EAGLE、多卡 TP/EP 等）。
- **门禁 G0（动代码前必须产出组件映射表）**：
  - 列出目标模型的每一类模块与算子，逐项标明：`复用已有包/单元` / `新增 definition + 搬运上游算子` / `无需搬运`。详见 [02-upstream-extraction-and-reuse.md](references/02-upstream-extraction-and-reuse.md)。

### Stage 1：四层单元包骨架 + 批处理层 + 纯 PyTorch 参照（CPU 可测）
- **搭好四层包边界**：对照 `rsinfer-packages` 中的 `qwen38`（共享层范本）与 `ds1017`（专属复合层范本）建立独立包骨架（模板见 [unit-skeletons.md](templates/unit-skeletons.md)，边界规范见 [01-four-layer-architecture.md](references/01-four-layer-architecture.md)）：
  - 模型包（如 `packages/models/<m>/`）：
    - `package.toml`（声明 `[compat]`、`[provides]`、`[requires]`、`[recommends]`、`[entry].recipe`、`[verify].pytest`）；
    - `recipe.py`（配方注册：`NAME`、`SERVED_NAME`、`PAGE_SIZE`、`matches`、`WORKER_ONLY`、`add_arguments`、`config`、`checkpoint` 随机权重生成）；
    - `units/models/<m>/` + `units/models/<m>_config.py`：薄模型装配、权重声明与 `refit`/布局标记、复用 `layers.embedding@1` 和 `state.*`；
    - `units/layers/<m>/`（若需专属层）：一次性 batched `prepare()`（处理多行批处理、前缀缓存快照、**中间分块 0 行输出**等边界），经 `layers.solutions.Kernels` 解析全部 definition；
  - 参照算子包（如 `packages/kernels/<m>/`，或在模型专属参照中拆出独立 `kernels.<m>` 单元）：
    - `units/kernels/<m>/` + `units/kernels/<m>_formats.py`：新增 `<m>.*@1` definition 与纯 PyTorch 参照（CPU/GPU 通用，用于隔离单测与逐算子对拍）。
- **门禁 G1**：
  - `./deploy/bin/rsinfer pkg install ./<model-pkg> -w ./ws --mode copy` + `pkg verify -w ./ws --pyright --pytest` 通过 Gate 0–3；
  - worker 启动日志中的 `core.plan: {json}` 必须清晰列出每个 phase（`prefill` / `decode` / `graph`）实际选中的 definition 与 solution，**绝不允许只出现一个黑盒 `<m>.eager`**；
  - 小配置 CPU 单元测试通过（覆盖多行并发、分块 prefill、0 行中间 chunk、前缀缓存恢复）。

### Stage 2：独立搬运上游生产算子（零 `sglang`/`vllm` 依赖）
- 按 Stage 0 的映射表，把上游实际命中的 GPU 算子接入独立 kernel 包/单元：
  - Python / Triton / FlashInfer / DeepGEMM / CuTe 算子 → 独立包 `kernels-<m>-sglang`（单元 `kernels.<m>_sglang`，或 `_vllm`），在 `package.toml` 的 `[compat].python_packages` 准确声明所需底层库（包管理器会自动动态探测），显存 workspace 经 `ctx.effect` 登记释放；
  - 确需编译的 C++/CUDA 算子 → 独立包 `kernels-<m>-cuda`（单元 `kernels.<m>_cuda`），在 `unit.toml` 配置 `build = "kernels.<m>_cuda.ops:build"`（变更准备阶段异步编译，不阻塞服务）；
  - 已被 `kernels-triton` / `kernels-flashinfer` / `kernels-cuda` 覆盖的算子直接通过 `[requires]` / `[recommends]` 复用，不重复搬运。
- 严格执行死代码裁剪（详见 [02-upstream-extraction-and-reuse.md](references/02-upstream-extraction-and-reuse.md)）。
- **门禁 G2**：
  - 在确认无法 `import sglang` / `import vllm` 的独立环境中完成编译、加载与前向；
  - `rsinfer pkg verify -w ./ws --pyright --pytest`（Linux）零错误。

### Stage 3：最小异构层集起跑 → 热扩全层 → 真实权重精度对齐
- **小层集快速起步**：不要一开始就反复冷启动完整大模型。按目标模型的层周期，先截取**能覆盖所有层类型与计算路径的最小前缀层集**（例如 2 层、4 层或 8 层，视模型实际异构周期而定），用 `serve --workspace ./ws --layers N` 冷启动引擎并走通全链路，验证无误后再扩到完整层数。
- **在跑着的引擎上用临时探针做二分对拍**：遵循 `AGENTS.md`「在引擎里做检查」规范——复制一份隔离工作区（如 `cp -rL ./ws /tmp/<m>-probe`）、临时插 `# PROBE` 探针、`control apply --source /tmp/<m>-probe` 热生效、采集并逐层比对，查完切回干净 `./ws` 再 `control apply`（绝不把 `# PROBE` 提交进仓库或包目录）。
- **系统排查常见数值差**：先区分“移植公式/dtype/分支错”还是“并行归约/top-k 顺序非确定性”。具体方法论与前人踩过的坑见 [03-accuracy-and-bitwise-playbook.md](references/03-accuracy-and-bitwise-playbook.md)。
- **门禁 G3**：
  - 覆盖短输入（中英文/代码/算术）与**触发稀疏/分块/长上下文阈值的长输入**，固定相同历史（及必要的非确定性索引顺序）下 top-1 / logprob / logits 与基线一致；
  - 开启 `alloc.radix_cache=true`（纯 paged KV 模型开箱即用；混合 slot 模型注意配足状态槽避免并发归零）验证多轮前缀命中正确；
  - 清理所有临时探针。

### Stage 4：冻结基线 + 剖析驱动的性能追平
- **冻结公平基线**：用**真实语料**（如开源代码仓库拼接、真实长文本，**不要仅用随机 token**，避免 MoE 路由坍缩和虚假投机接受率）在同一硬件与同等线上配置下测出 SGLang / vLLM 基线并冻结。详见 [05-benchmark-and-fairness.md](references/05-benchmark-and-fairness.md)。
- **剖析驱动、按差距归因逐项对齐**：
  1. **先确认 CUDA Graph 真的开启（绝不带着静默 eager 跑压测）**：检查 `serve` 的 `CUDA Graph:` 摘要或 worker 日志最后一条 `core.plan:`（`buckets` 非空、`reason == ""`；注意默认 `plan.graph_memory_bytes = 1 GiB` 在大模型开 MTP 时极易超限回退 eager，需调大 `--graph-memory-bytes`），验收时优先用 `--cuda-graph required`；
  2. 再用无探针 `StepStats` 看 `device_ms` / `host_ms` / `idle_before_ms`，分清瓶颈在 **Host/调度/launch**、**GPU 单步计算** 还是 **显存/状态拷贝**；
  3. 再用临时 `torch.profiler` 拆解 GPU Kernel 耗时，与上游源码逐项比对“上游启用了什么机制、我们是不是没接全”；
  4. 逐轮热改验证，**任何看似更快的算子都必须 L2-cold 实测对比**（切忌盲信手写 CUDA 一定比 Triton 快）；
  5. 无投机形态追平后，如果目标部署启用了投机解码（如 MTP/EAGLE 或 `SpecPlugin`）或多卡并行，再按同等超参对齐并复测。
- 具体剖析套路与典型性能差距排查案例（**仅作参考线索，按当前模型实际 profile 决策，不要机械照搬**）见 [04-perf-parity-checklist.md](references/04-perf-parity-checklist.md)。
- **门禁 G4**：
  - 真实语料下 Prefill 与 Decode（含目标投机/并行形态）全并发区间达到基线 **97%–100%+**，且精度对照无退化。

### Stage 5：全量回归、打包导出、坑点归档与 RSI 交接
- 用 `rsinfer pkg export` 导出干净的源码包目录（或直接在独立包目录整理），在 Linux 上用干净工作区跑通 `rsinfer pkg verify -w /tmp/ws-verify --pyright --pytest`（如修改了裸核仓库还需跑通 `uv run pyright` 和 `uv run pytest -n 8`）。
- 若在热改开发过程中遇到更新机制本身的 bug（重载跑旧代码、rollback 失败或残留状态、热改与冷启动不一致等），按规矩写进 [doc/framework-bugs/](../../../doc/framework-bugs/README.md)。
- 按 [handoff-report-template.md](templates/handoff-report-template.md) 写出交接文档与 RSI 开发记录，冻结基线复现命令、列出下一阶段“超越基线”的 profile 优化候选，让后续 RSI agent 可以直接接棒。

---

## 参考资料导航（按当前阶段按需阅读）

| 文档 | 何时阅读 |
|---|---|
| [references/01-four-layer-architecture.md](references/01-four-layer-architecture.md) | **Stage 1 前必读**：四层单元职责、`solutions.py`、复用边界、正反范例与扩展契约 |
| [references/02-upstream-extraction-and-reuse.md](references/02-upstream-extraction-and-reuse.md) | **Stage 0 & 2 必读**：SGLang/vLLM 代码搬运决策树、可复用官方包清单与死代码裁剪 |
| [references/03-accuracy-and-bitwise-playbook.md](references/03-accuracy-and-bitwise-playbook.md) | **Stage 3 必读**：最小异构层集起跑、热探针二分法、常见数值陷阱清单 |
| [references/04-perf-parity-checklist.md](references/04-perf-parity-checklist.md) | **Stage 4 必读**：剖析归因方法论 + 典型性能差距案例参考库 |
| [references/05-benchmark-and-fairness.md](references/05-benchmark-and-fairness.md) | **Stage 4 必读**：真实语料构造、防 MoE 坍缩、口径对齐与显存评估 |
| [references/06-case-study-hybrid-moe-postmortem.md](references/06-case-study-hybrid-moe-postmortem.md) | **开干前建议速览**：混合线性注意力 + 稀疏注意力 MoE 模型移植两次走偏与翻盘复盘 |
| [references/07-hot-reload-and-known-pitfalls.md](references/07-hot-reload-and-known-pitfalls.md) | **开发全程速查**：热更新实操细节、已知框架 bug 与环境避坑 |
| [templates/unit-skeletons.md](templates/unit-skeletons.md) | **Stage 1 复制起手**：`package.toml`、`unit.toml`、模型/层/kernel/`recipe.py` 最小骨架 |
| [templates/handoff-report-template.md](templates/handoff-report-template.md) | **Stage 5 交付使用**：追平基线后的标准交接文档与 RSI 记录模板 |
