# 性能追平基线方法论与典型差距案例参考库

在精度验证通过（Stage 3）之后，Stage 4 的目标是**让 RSInfer 在同等配置、同等真实负载下追平 SGLang / vLLM 基线**。

> **核心原则**：不要靠猜，也不要机械照搬前一个模型的具体技巧。**一切改动必须由当前模型的 `StepStats` + `torch.profiler` 数据与上游源码对照驱动**；下面列出的典型案例仅作为“曾经遇到并修掉的高频差距来源”供排查对照，不同架构模型会有不同的瓶颈分布。

---

## 一、通用的四步剖析驱动方法论

### 第 1 步：用无 Profiler 的 `StepStats` 先做粗定位
在关闭 profiler 的稳态压测中，看调度器/worker 统计的三个时间：
- **`idle_before_ms`（步间 GPU 空泡）**：若明显 > 0，说明是 **Host 调度 / Python 准备 / overlap 阻塞 / 隐式 `.item()` 同步**，先查 `prepare()`、`sched.overlap` 与跨进程通信，不要急着调 GPU kernel。
- **`host_ms` 远高于 `device_ms`**（尤其小 batch Decode）：通常是 **没进 CUDA Graph** 或图外 Python/launch 开销过大。
- **`idle_before_ms ≈ 0` 且 `device_ms` 落后基线**：差距 100% 在 GPU 算子本身或执行编排（例如未开双流、选了慢 tactic、冗余 copy/cast）。

### 第 2 步：用临时 `torch.profiler` 拆解 Kernel 占比
在隔离工作区对目标并发点（例如小 batch `D=4`、中 batch `D=16`、大 batch `D=64` 与典型 Prefill 档位）挂临时 `torch.profiler`（参考 `AGENTS.md`「在引擎里做检查」），按模块统计 GPU kernel 时间占比（MoE / Linear / Attention / SSM / KV 写回 / Sampler / Copy & Cast）。

### 第 3 步：逐项对照上游源码，分清「我们没接全」还是「上游固有瓶颈」
拿着 profiler 里的前几大耗时项，去读机器上**实际运行的 SGLang / vLLM 源码**，把问题分成两类：
- **A 类 — 上游已经做了、我们没接或接偏了**（**Stage 4 优先清零**）：例如未进图、未接融合 kernel、漏掉 autotune、多做 `.contiguous()` 或 `.float()`、没对齐上游的双流/缓存策略。
- **B 类 — 上游本身也慢的地方**（**记录进交接文档，留给 Stage 5 之后的 RSI 专项优化**）：先不急着魔改，避免把追平基线变成无止境的探索。

### 第 4 步：单变量验证 + L2-cold 微基准校验
- 每完成一组对齐项，先跑精度回归，再用同一冻结负载复测性能。
- **不要盲信“CUDA kernel 一定比 Triton 快”**：搬运或替换单个算子时，必须用 **L2-cold 多层微基准**（而非单次 warm cache）实测对比。
  - **真实反例**：某混合线性注意力模型的上游同时提供了手写 CUDA 版与零拷贝 Triton 版 packed decode 算子，但 L2-cold 多层实测显示手写 CUDA 版在 `D=4/8/16/64` **全段均慢于零拷贝 Triton**，果断回切零拷贝 Triton 反而更快且更易维护。

---

## 二、常见性能差距与排查线索（案例参考库）

> 以下条目整理自多个混合架构与 MoE 模型（含 `qwen38`、`ds1017` 及混合线性/稀疏注意力 MoE 模型）迁移过程中实际遇过的性能差距。**它们不是所有新模型都必须照搬的固定清单**，但当你在 profiler 里看到类似症状时，可以直接作为排查线索：

### 案例 1：Decode 落后基线一个数量级（5×–12×）→ 先查 CUDA Graph 是否静默回退 eager，再查图外拷贝
- **症状**：batch 翻 4 倍单步耗时几乎不涨，或者引擎看起来正常启动、热改成功，实际上在 `plan.cuda_graph = auto` 下**静默退回了 eager**。
- **高频静默回退原因（已多次踩坑，每次 `serve` 和 `control apply` 后必查）**：
  1. **图显存超过 `plan.graph_memory_bytes` 默认值（`1 GiB`）**：大模型全层或开启投机解码（MTP/EAGLE 同时录 verify + draft 图）极易超限——例如 64 层 `Qwen3.8` 开 MTP 录 12 桶约需 `~1.12 GiB`，`auto` 下会直接放弃录图静默退回 eager；调大 `--graph-memory-bytes 2147483648`（或更大）即可录图；
  2. **存在 `capturable=False` 算子或捕获期异常**：`core.plan:` 里会出现 `buckets: []` 和非空 `reason`；
  3. **桶覆盖不足或依赖过期（`StaleGraph`）**：实际并发超出 `plan.graph_buckets`，或依赖代次变化导致图过期，`auto` 下同样静默退回 eager。
- **排查与对齐**：
  - 每次冷启动看 stderr 的 `CUDA Graph: captured ...` 摘要，每次 `control apply` 后看 `<run>/host-a/snapshots/.run/worker-*/log` **最后一条** `core.plan:` JSON，确认 `cuda_graph.buckets` 非空且 `reason == ""`；
  - 跑基准或验收录图时**改用 `--cuda-graph required`**（并确保 `--graph-buckets` 覆盖 `--max-rows`，如 `--max-rows 4 --graph-buckets 1 2 4`），让任何超预算、不可捕获或 `StaleGraph` 直接报错暴露；
  - 消除每步在 Python 循环里动态重排/拷贝历史缓存的写法，把元数据做成**原地页表 + 固定容量静态 buffer**，接通 `core.plan` 的全量 Decode CUDA Graph。

### 案例 2：采样器 / 标量 Cast / 派生 Scale 占去数毫秒 → 检查融合采样与加载期预计算
- **症状**：Profiler 里看到大量零碎的 `.float()`、`direct_copy`、`.max()` reduction，或大词表 `torch.sort` 采样耗时达 1–3 ms。
- **排查与对齐**：
  - 替换纯 PyTorch 参考采样器为上游同款融合采样器（如 FlashInfer `top_k_top_p_sampling_from_probs` + greedy 快路径）；
  - 将上游本就固定为 `f32` 的小权重在加载期直接存 `f32`（消除图内数百次 `.float()`）；
  - 对量化权重（如 FP4 / FP8）的常量派生 scale 建加载期缓存（消除每步上百次 `.max()` 与标量 kernel，并缩小 CUDA Graph 显存）。

### 案例 3：MoE / 量化 GEMM 占 40%–60% 且小/中 batch 慢于基线 → 检查上游 Autotune 机制
- **症状**：同一套底层库（如 FlashInfer / Triton / DeepGEMM），但 profiler 显示我们的 MoE/GEMM 全部落到了单一 untuned 默认 tactic。
- **排查与对齐**：
  - 排查上游是否采用**两阶段 Autotune**：例如在 CUDA Graph 捕获前走真实模型权重与 router 调 Decode 桶（路由集中度更贴近共享前缀真实流量），再调 Prefill 桶，并持久化到磁盘缓存避免每次重启重调。
  - 教训：如果新模型依赖 FlashInfer / Triton autotune，务必看清上游**什么时候 tune、用什么分布 tune、是否持久化缓存**。

### 案例 4：Host 空泡已归零，但小 batch Decode 仍慢 ~1 ms → 检查图内双流并行
- **症状**：`idle_before_ms = 0`，单个 kernel 耗时也和基线差不多，但端到端小 batch Decode 仍稳定慢 ~1 ms。
- **排查与对齐**：
  - 对照上游是否在 CUDA Graph 捕获期内对无数据依赖的分支（如共享专家 / 辅助投影）启用了 **双流并行（`alt_stream`）**；同时注意控制辅助 stream 数量，避免重复分配 cuBLAS workspace 抬高 CUDA Graph 显存。

### 案例 5：Prefill / Decode 出现大量 `float8_copy` / `index_put` / 逐行 gather → 检查融合写回与批处理
- **症状**：Profiler 里出现几十上百次零碎的 `index_put`、`ConvertToFloat8`、`direct_copy`，或者 Prefill 里按请求逐行做 2D gather。
- **排查与对齐**：
  - 用融合单核写入 KV / Index cache（如 `kernels-cuda` 的 `kv_store_cu.py` 或融合 Triton 写入核）替代纯 PyTorch 分散 `index_put`；
  - 去掉向支持 stride 的 kernel 传参前多余的 `.contiguous()` 拷贝；
  - Prefill 索引/注意力改为批量处理并用 `out=` 复用目标缓冲区消除巨型临时拷贝。

### 案例 6：目标形态启用了投机解码（MTP / EAGLE / 自定义草稿）或多卡并行（EP / TP）→ 对齐真实线上形态
- **症状**：无投机纯 Decode 追平了，但目标线上服务实际跑的是投机解码或 Multi-Rank EP。
- **排查与对齐**：
  - 链式 EAGLE 复用裸核 `executors/pytorch/spec.py`（见 [doc/specs/mtp.md](../../../../doc/specs/mtp.md)）并在循环状态 backend 上实现 `CommitBackend`；非链式或需要融合草稿 CUDA Graph 的投机算法通过 `model.spec_plugin`（`SpecPlugin`）接入。严格对齐 `num_steps` / `topk` / `num_draft_tokens`，同时对比 **吞吐、单步延迟、平均接受长度 (`accept_len`) 和剩余 KV 显存**；
  - **开投机后务必复核 CUDA Graph 未因默认 `1 GiB` 预算静默回退 eager**：verify + draft 多套图显存开销显著增大（如 64 层 `Qwen3.8` MTP 12 桶需 `~1.12 GiB` > 默认 `1 GiB`），记得按需提高 `--graph-memory-bytes`（如 `2147483648`）并用 `--cuda-graph required` 验收；
  - 多卡 EP 模型（参考 `ds1017`）注意对标 `WORKER_ENV`（如 `CUDA_SCALE_LAUNCH_QUEUES=4x`）、无请求 rank 的 `IdleCaptureModel`（`idle()` / `capture_idle()`）、融合 MoE 进图条件以及 `sched.*` 重叠参数。
