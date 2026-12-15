# Qwen4Exp / Qwen3.8 Flash-Next W8A8 MTP 适配

## 目标与证据冻结

本包适配的实际 checkpoint 是 `/mnt/sfs_turbo/models/Qwen3.8-Flash-Next-w8a8-mtp-new`，架构为 `Qwen4ExpForConditionalGeneration`。本轮结构事实来自 `.runs/qwen38-w8a8-tpot13/preflight/model-config.json`、`model-summary.json`、`weight-keys.json`、`quant_model_description.json` 和实际 safetensors 索引；这些文件是证据输入，不是包运行时的依赖。

冻结的主要结构：48 个 decoder 层（36 个 linear attention、12 个 full attention，interval 4），hidden 2560，四个 HyperConnection 残差流，512 个 routed experts、top-k 10、专家中间维 640；PLE 在 checkpoint 的 layer 1（配置 `ple_layer_ids=[2]`，编号差异以实际上游代码为准）；MTP 为一个 hybrid full-attention 层；视觉塔 27 层并投影到 2560。

量化边界不能混淆：主模型 routed experts 和 full-attention 的 Q/K/V/O/indexer 投影是动态对称 W8A8（I8 权重 + 每输出通道 F32 scale + 全零 offset）；主模型 shared expert、全部 GDN 投影、HC 残差流、MTP 全层及 MTP 的两个输入投影在 checkpoint 里是 FLOAT（GDN/HC/MTP 实为 F32，加载时按参数 dtype 转换）；视觉与 PLE 权重是 BF16。加载时对所有量化 offset 做全零检查，不能只凭 shape 推断对称量化。

## Stage 0 组件映射

| 目标组件 | 适配方式 | 责任边界 |
|---|---|---|
| token embedding / LM head | 复用公共线性、采样和模型存储契约 | 本包声明真实词表与非 tied embedding |
| 四层 HC 残差流 | 模型层编排；调用 `hc.mix@1`、`hc.combine@1`、`hc.output_logits@1` | kernels-hc 提供算子，本包不改其实现 |
| 36 个 GDN 层 | 模型层负责投影、按请求状态和 prefill/decode 编排；通过 catalog 解析 GDN/norm definitions | 复用 layers-std 语义；不把 GDN 送入 W8A8 |
| 12 个 QSA full-attention 层 | 本包实现 Q/K norm、partial interleaved mRoPE、输出 gate、indexer 和 KV 编排；调用 `qsa.w8a8_projections@1`、`qwen4exp.qsa_prolog@1`、`qwen4exp.qsa_attention@1` | kernels-w8a8 提供原生 W8A8（可选）；O 投影输入 6144，独立解析 |
| routed MoE | 主模型动态量化后调用 `moe.w8a8_experts@1`，支持按 rank 的连续专家区间 | 权重加载打包 gate/up，校验所有 offset；模型层不实现私有 native GEMM |
| shared MoE | F32 的 gate/up/down 与 sigmoid shared gate，`qwen4exp.shared_float@1` | 主模型和 MTP 均不调用 W8A8 shared |
| PLE | 本包独立模型层：128 个 ngram shards、卷积、三组 group norm、key/value 投影与残差汇合 | 权重布局与 shard 行数由 config 推导（见下）；跨 rank 分片**未实现** |
| MTP | 本包实现 `DraftModel`：共享主模型 embedding/LM head，独立的 embedding/hidden 归一化与 `fc_embedding`/`fc_hidden`，一个全 FLOAT QSA+MoE 层 | hidden 交接宽度是 HC 残差的 `4*2560`；复用 executor 的 verify/draft/commit 契约 |
| 多模态 | 保留 chat template、图像预处理、视觉塔、mRoPE 和 image placeholder 替换的显式边界 | 文本-only worker 不得静默丢弃图像；HTTP 全链路需独立集成验收 |
| EP/HCCL | 复用 `comm.group@1` 与连续专家切分，局部结果 FP32 reduce | 不在模型层引入第二套通信或调度 |

## 四层单元交付

| 层 | 单元 | 内容 |
|---|---|---|
| kernels | `kernels.qwen4exp` | 纯 PyTorch 参照：`qwen4exp.project`（W8A8 与浮点分支）、`qsa_prolog`、`qsa_attention`（页式四 token 组 + tail + indexer top-k）、`route`、`float_moe`、`shared_float`、`dynamic_quant`、PLE 的 hash/lookup/project/conv/conv_verify/commit/context_after |
| layers | `layers.qwen4exp` | 组合层后端：QSA（投影拆分与可选取 packed）、MoE（int8 与浮点两条路径、EP reduce）、PLE（预填/解码/验证三条路径与提交）；GDN 与线性层委托外部单元 |
| models | `models.qwen4exp` | `model@1`：config/权重声明/checkpoint 映射/target 与 MTP draft 编排/状态声明；另提供既有 `model.qwen4exp.boundaries@1`（chat 输入、视觉、线性解码块） |
| state | `state.qwen4exp_slots` | `state.qwen4exp.ple@1`：PLE 卷积窗口与 ngram context 的 slot 池，支持 copy/clear/invalidate 与前缀快照 |

包的 `package.toml` 声明 `model@1` 服务、`Qwen4ExpForConditionalGeneration`、recipe、四个单元与 `policy.order@1`/`policy.compose@1` 能力（否则引擎缺调度策略起不来）。`qwen4exp.expert_parallel` 由 recipe 写出，模型单元声明并读取。

## 已实现并验证（本机 CPU / 参照路径）

1. **配置边界**：真实 config 全部字段校验通过；推导出 `ple_heads=16`、`ple_head_width=160`、`ple_shard_rows=2500012`（与 checkpoint 的 128×2500012 表头一致）、`q_projection_width=12288`、`kv=512`、`indexer=640`、`gdn_qkv=10240`、`gdn_value=6144`、`residual=10240`。不支持的结构（非 interleaved mRoPE、多 PLE 层、deepstack、dedicated MTP embedding、显式 MTP hidden 来源、非 FP32 GDN 状态、非 sigmoid gate）启动期 fail-closed。
2. **权重声明与映射**：对冻结的 224400 个真实 checkpoint key 做 `audit_keys`：全部识别、无缺失、无未知（333 个视觉张量显式排除，非本地专家按 EP 区间排除）；量化 offset 全零检查、GDN 四投影打包、gate/up 打包为 `[experts, 2*inner, hidden]` 由测试覆盖。随机 checkpoint 生成器（`write_random_checkpoint`）产出与声明完全一致的 config+index+safetensors。
3. **参照算子**：QSA prolog（gate 拆分、Gemma 参数化 norm、partial mRoPE 只转前段）、页式四 token 组注意力（含 indexer top-k 选择与 tail）、MoE 路由/浮点路径、shared expert、PLE ngram hash（含 EOS 复位，独立标量实现对比）、分片 lookup、卷积（decode 与 prefill 等价、verify 窗口提交）、context 更新，共 40+ 断言。
4. **模型装配**：以测试替身提供外部服务（weight/state store、holder、GDN、线性/embedding/norm）后，真实 `Qwen4ExpModel` 与真实 `layers.qwen4exp` 完成 prefill+decode 前向、MTP draft、PLE 验证窗口提交、EP 专家分片与 checkpoint 过滤；`start()` 经真实 `CheckpointMapper` 载入全部声明张量，PLE shard 进入 host 表，device 声明里没有 shard。
5. **接口一致性**：`pkg` manifest 可解析、单元 manifest 的 `[provides]`/`[requires]`/`[reads]` 与代码中的 `ctx.provide/use`、config 读取、catalog definition 调用逐项一致；recipe 的 import 目标存在，`--layers` 裁剪保持 PLE/attention interval 合法。
6. **PLE host 表**：`PleHostTable` 的 load→gather→H2D 语义（跨 shard 的 id 与独立 oracle 对比）、每步字节、host 预算断言（真实 config = 102400491520 B、device 增量 0、decode 32 token = 163840 B）、无 PLE 层子集不声明也不创建表。

本机验证：包内 CPU 测试 37 项、repo 侧 qwen4exp/manifest 测试 9 项通过；`pyright deploy/packages/qwen4exp` 0 错误；`git diff --check` 通过。

## 阻断与未验证边界（不得当成已通过）

- **PLE ngram 表：host 内存 + CPU gather（已实现）**。checkpoint 的 ngram 表是 128 shard × 2500012 行 × 160 列 BF16 = 102400491520 B ≈ **95.37 GiB**，与参考部署 `--engram-config {"cpu_offload":true,"embedding_across_dp":true}` 的语义一致：表常驻主机内存，前向按 token id 在 host 侧 gather 出 `[tokens, 16×160]`，只把这一小块 H2D。实现：`PleHostTable`（`weights.py`）持有 shard 主机张量（保留 safetensors 迭代器给出的张量，不复制；文件映射在关闭后仍有效，本机已验证），`CheckpointMapper` 拦截 `...ngram_embedding.shard_*.weight` 写入 host 表而**不声明为 device 权重**；`layers.qwen4exp` 在 `model.start()` 后拿到 host 表，`PleLayer.forward` 走 host gather 分支（无 host 表时才回退 device `ple_lookup@1`，仅用于小表测试）。device 侧 PLE 常驻增量为 **0**，每步只有 gathered 行：decode 32 token = 163840 B，prefill 12000 token ≈ 61.4 MB。
  - 预算断言：`qwen4exp.ple_max_host_bytes_per_rank`（int，默认 128 GiB）是**每 rank host 预算**；启动时用 config 推导的表字节（102400491520）比较，超出即报错并打印实际 GiB。它不读取 `/proc/meminfo`；宿主可用内存与 mmap 路径由 t9 的 go/no-go 自查（captain 实测 MemTotal 2010 GiB / MemAvailable 1675 GiB / `/dev/shm` 1006 GiB）。
  - **全机只放一份 host 副本**：包不做文件复制，也不创建 `/dev/shm` 文件；把 checkpoint 放在共享文件系统（`/data` 或 `/dev/shm`）并让所有 worker 指向同一路径即可，host 页缓存让 16 个 rank 共用同一份物理页。**禁止每 rank 复制一份**（16 × 95.37 GiB 会吃掉整机可用内存）。
  - `ple_shard_rows` 仍只用于随机 checkpoint/测试缩小表，**不得冒充真实权重**；生产路径由 config 推导 2500012，不接受覆盖。
- **真实 95.37 GiB host 表的实际加载：未在本轮执行**（需要目标机 checkpoint；本机无权访问 `/mnt/sfs_turbo/...`）。已用真实 config 的形状做字节/预算断言，并用缩小表覆盖 load→gather→H2D 语义；目标机上的真实加载与显存/内存实测留给 t9/validation。
- **PLE-free 层子集**：`Qwen4ExpConfig` 允许 0 个 PLE 层，因此 `--layers 1`（只含 layer 0，不含 layer 1）可在真实权重下加载，不需要 PLE 表；`--layers N≥2` 含 layer 1，必须提供 95.37 GiB host 表。任意层掩码（例如跳过 layer 1 但保留 layer 2/3）**未实现**：需要跨 state、权重前缀与 rotary/full-attention 周期的 id 保序子集支持，属于新任务；t9 的 L1–L3 若需要 >1 层且无 PLE，请按新任务排期。
- **原生 W8A8 kernel 数值**：`qwen4exp` 只按契约调用 `moe.w8a8_experts@1` / `qsa.w8a8_projections@1`（本包 CPU 测试用替身覆盖调用布局）；真实 torch_npu 实现、真实 scale/offset 数值、分组 GEMM 语义由 kernels-w8a8 与目标机验收，本包未在 NPU 上运行。
- **真机/HCCL/整模服务**：未执行任何 NPU、HCCL、容器或服务操作；48 层真实权重前向、MTP 接受/回滚、前缀缓存、CUDA/ACL Graph、业务 TTFT/TPOT/吞吐均未验证。
- **多模态 HTTP**：视觉塔加载、图像 placeholder 替换与 mRoPE 有显式边界与 CPU 测试，但通用 HTTP 前端尚未交接图像张量；文本-only 会 fail-fast，不能宣称整模多模态已通过。
- **`state.kv.paged` 额外张量**：QSA 把 `index_raw`/`index_compressed` 放进 `kv.paged` 的 tensors 里（与 KV 共享页号）；registry 的 `state-kv-paged` 实现是否接受 k/v 之外的张量名，只能在装配后的 worker 上验证。若不接受，需要为本包增加独立 request-lifetime 状态种类。
- **batch/plan 表约定**：`req_to_token` 行号 `row+1`、item `i` 位于 `i+1`、`slots.<kind>` 存 item+1 等约定按引擎源码实现，但只在本地测试替身上跑过，未在真实 worker 的 persistent batch 上验证。

## 装配与官方门禁（pkg verify）

`deploy/packages/qwen4exp` 作为源码包被装配进一个真实 workspace（`pkg install kernels-hc qwen4exp --registry <本地 registry> --mode copy --device cpu --offline`，registry 为 integration 在目标机 staged 的 7 个官方 registry 包：kernels-reference / layers-common / layers-std / policy-fcfs / policy-prefill-first / state-kv-paged / state-gdn-slots，经只读 SFTP 取回）。结果：

- Gate 0 layout：PASS（9 包锁定）。
- Gate 1 check_tree：PASS，0 warning。首次装配暴露并已修掉两类真实问题：(a) `layers.qwen4exp` 直接 import `models.qwen4exp.config`，属跨单元导入（`core.manifest` 禁止），已把 torch-free 的 config 解析器移到单元目录之外的共享模块 `units/models/qwen4exp_spec.py`（与 `qwen4exp_positions.py` 同一模式），`models.qwen4exp.config` 只做再导出；(b) 模块级可变常量（`STATE_DTYPES`/`_DTYPE`/`_ITEM_SIZE`）改为 `MappingProxyType`。另有 1 个 `manifest.unused_read` warning（layers 单元声明读 `model.dtype` 但未读），已从 `[reads]` 删除。
- Gate 2 pyright：本机 FAIL，15 个错误**全部**在框架 `engine/frontend/http/{api,unit}.py`，因为本机 .venv 缺 `fastapi`/`pydantic`/`uvicorn`（离线 wheel 不可得，见 pkg-verify.md）。用同一 Gate-2 配置（strict、pythonPlatform=Linux、extraPaths=engine+repo）把目标限定到已装配的 9 个包目录重跑：**0 errors**，即 15 个错误与本包无关。目标容器自带 fastapi 0.123.10，需在 t9/t10 的 Linux 环境重跑整条 gate。
- Gate 3 pytest：PASS，11 个 suite / 51 个测试（本包 4 个文件 + registry 包自带测试）。

## QSA attention 的 opt-in 原生臂

默认路径不变：`qwen4exp.qsa_attention@1` 只有一个 `reference.qsa_attention` 解，逐 token 的事务式参考实现（正确性 oracle）。新增 `qwen4exp.qsa_attention_batched@1`（解：`ascend.qsa_group_attention` 原生臂 + `reference.qsa_attention_batched` 回退），只有在 `qwen4exp.qsa_native=true`（layers 单元 startup 配置，默认 false）时层才改调该定义；默认/已 staged 的基线选择保持 `reference.qsa_attention`。

原生臂做的事情（`units/kernels/qwen4exp/ops.py::qsa_attention_batched`）：
- 步内所有 token 的 k/v/index 写入与"四 token 组"压缩各是一次 batched 调用（`index_copy_`；组内 4 行 gather + mean + Gemma norm + partial mRoPE 后写回 `index_compressed`），**没有 per-token 主机同步**；
- 每个请求：用 indexer 分数（按 head 求和、clamp≥0）对可用 complete groups 做 top-k（budget），把不可用组置 `-inf`；键集合 = 该请求逻辑前缀 `[0, L)`，掩码 = 选中组的 4 个 token ∪ tail（`4*complete..pos`），然后一次（或按 `query_chunk` 分块）masked SDPA；
- 主机侧只消费 `plan` 已有的 row/token 数/起始位置（`QsaMetadata.layout`），decode 每步的 Python 迭代 = 请求数 × QSA 层数，prefill 再乘 `ceil(tokens/query_chunk)`，不再随 token 数线性增长。

等价性（合成张量，CPU）：`tests/test_qsa_native.py` 覆盖 prefill/decode、多请求、预算受限选择、跨步压缩、tail/不完整组、分块 prefill、bf16。缓存写入（k/v/index_raw/index_compressed）与参考**逐位相等**；attention 输出因归约顺序不同（masked 全前缀 vs 参考的 selected-key gather）在 float32 下最大差 1.2e-7–3.6e-7（相对 ≤2.1e-5），bf16 ≤9.8e-4——不是逐位相等，这一点在交付里明确标注。结构证据：参考每步 100 次 `.item()`/31 token、93 次 per-token 写；原生臂 0 次 `.item()`、每请求 1 次 attend 调用。

边界与风险：kernels-w8a8 的 `attend_groups`/`PairedKVSequence` 要求单行 query 与 paired KV 布局（`(pages, page_size, 2, kv_heads, dim)`），本包的 `kv.paged` 是分离的 k/v/index 池，故原生臂自己做设备侧 gather，不 import 该内核；要接 NPU grouped kernel 需 paired 状态布局（或每步整块 stack，已否决）。prefill 每块显存：bool mask `chunk × prefix`，math 后端还会物化 float32 attention weights `kv_heads × (chunk*heads/kv_heads) × prefix × 4 B`；chunk=256、12K 前缀 ≈ 2.8 MiB mask + 281 MiB weights（chunk=64 则 0.75 MiB + 70 MiB）。选择时的并列（预算边界上同分）理论上可与参考取不同组——随机输入未出现；真实权重与 NPU 均未验证。

## 内置知识卡片的使用边界

本轮查询了本地固定版本索引，采用以下卡片形成验证假设：`dynamic-quant`（按 token 的动态量化只说明一般粒度，实际 scale 轴仍以 checkpoint 和整层对拍为准）、`quant-matmul`（逐输出通道 scale、转置和输出 dtype 需与目标 torch_npu 版本核对）、`grouped-matmul`（group list 与路由顺序必须用逐专家 reference 验证）、`mtp`（草稿必须由目标模型验证，记录验证宽度、提交长度和精度；参考源码方法名不能当成 RSInfer 已有能力）、`native-gdn`（只覆盖单行 decode，必须同时核对 recurrent 与卷积状态，不能外推 prefill 或性能）、`alltoallv` 与 `cluster-profile`（只用于后续 EP 通信假设和 profiling 分层）。HC 和 PLE 没有专门知识卡片，语义以固定参考源码和真实权重对拍为准。

## 本轮修正的缺陷（参照实现从未被跑过）

- `qsa_attention` 压缩 indexer 组时把 2-D 张量交给 `apply_rotary`（任何完成一个四 token 组的步都会崩）；改为显式单 head 视图。
- PLE 验证窗口的池宽少一列：`conv` 状态应为 `(ple_conv-1)*ngram + draft_tokens`；`ple_conv_verify` 的 base 长度、`ple_commit` 的起点与长度按“接受步 a-1 的窗口”修正（原实现写入越界）。
- `route` 在 bf16 激活与 F32 router 混用时崩溃；改为 FP32 计算 softmax 后返回。
- MTP 权重名（`mtp.` 前缀）与 `bind()` 的相对名字不一致；`_logits(mtp=True)` 的 HC 前缀同理。
- `CheckpointMapper.wants_weight` 会把未声明的 MTP/裁剪层专家当作错误；改为显式跳过，`load()` 仍对未知语言键 fail-closed。
- PLE shard 行数原需从 checkpoint 头读取，实际可由 config 的 ngram 词表布局推导（含 pad 与分片取整），随机 checkpoint 与声明因此可以自洽。
