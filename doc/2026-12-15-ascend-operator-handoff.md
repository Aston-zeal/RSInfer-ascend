# RSInfer-Ascend 算子优化移植交接（2026-12-15）

双请求性能目标现已由 DP87 真机三轮全部达成。最新组合结果、双 TP4/EP8 请求调度、832-token 预填分块和 vLLM-Ascend 移植验收顺序，见[DP87 双并发移植交接](2026-12-15-qwen38-dp87-vllm-ascend-porting.md)。本文以下内容记录 GT05 的早期单请求算子交接，不应作为 DP87 双请求验收状态。

## 交付物与结论

本记录供 vLLM-Ascend 开发者**差分移植** Qwen3.8 W8A8、TP4/EP8、D4（每次验证 4 个候选 token）的 decode 优化。已验收源码是 [GT05 快照](../deploy/optimizations/qwen38-w8a8-gt05/README.md) 的 `overlay/engine/`，14 个文件的校验值见同目录 `sha256.json`；它是 RSInfer 工作区快照，不是可直接覆盖 vLLM-Ascend 的补丁。`experiments/` 中的双并发候选不属于 GT05 验收结果。

GT05 单请求、12K 输入、15 图、700 输出，三轮 TPOT 为 **30.115428 / 10.318853 / 10.264037 ms/token**；首轮包含建图，热两轮均值 **10.291445**，三轮中位 **10.318853**，每轮 255 步。接受轨迹和已读正文通过当时的对照。与直接基准 GL05 的热均 10.432596 相比低 0.141151 ms/token，但独立部署波动仍需控制；**这些数字是组合路径的端到端结果，不是单个算子的收益**。两条请求串行热测的 9.055673 / 9.376648 ms/token 使用另一种输出长度，不能并入上述对照。原始运行记录在本地忽略目录 `.runs/qwen38-w8a8-tpot13/profile-priority/tune-1214/next/DECODE.md` 的「08:29 · GL05 叠加词表重叠」附近及 `cloud5/gl05-vs-gt05.json`；克隆仓库不包含 `.runs/`。

## 移植优先级

| 顺序 | 优化 | RSInfer 源码入口 | vLLM-Ascend 接入点 | 证据与边界 |
|---|---|---|---|---|
| 1 | QSA 四路写回合并 | [`qsa.py` 的 `_publish45`](../deploy/optimizations/qwen38-w8a8-gt05/overlay/engine/layers/qwen4exp/qsa.py) | QSA prolog 后的 KV、indexer 原始值、压缩值写缓存处 | 独立 Triton 写回逻辑；GT05 中启用，但无隔离净收益数字 |
| 2 | GDN 验证状态批量提交 | [`commit40.py`](../deploy/optimizations/qwen38-w8a8-gt05/overlay/engine/layers/gdn/commit40.py) | speculative accept 后的 conv 与 temporal 状态提交处 | 36 层合并写回；图回放和状态代际守卫须按 vLLM 的所有权重写 |
| 3 | QSA 原生 prolog、压缩与稀疏注意力组合 | [`qsa.py` 的 `_run23`、`_native15`](../deploy/optimizations/qwen38-w8a8-gt05/overlay/engine/layers/qwen4exp/qsa.py) | QSA decode attention backend | 依赖 `cloud_ops_turbo` 的已存在算子；需核对 vLLM 现有实现后仅移植差分 |
| 4 | GDN 四 token 卷积路径 | [`verify_windows.py`](../deploy/optimizations/qwen38-w8a8-gt05/overlay/engine/layers/gdn/verify_windows.py) | GDN speculative verify 的 causal conv 更新 | 依赖 `cloud_causal_conv1d_update`；缓存历史和 accepted token 的语义必须一致 |
| 5 | MoE 双域派发与 TP4 汇集、共享专家侧流 | [`model.py` 的 `_serve48`](../deploy/optimizations/qwen38-w8a8-gt05/overlay/engine/models/qwen4exp/model.py) | 每层 MoE 路由、专家通信、共享专家与残差合并处 | QA05 隔离了部分改动，较 GM96 原中位低 0.105709 ms/token；完整 GQ01 与 GM96 的差异还含门控等变化，不能全部归给派发 |
| 6 | PLE 主机哈希与查表 | [`ple.py` 的 `_lookup94`](../deploy/optimizations/qwen38-w8a8-gt05/overlay/engine/layers/qwen4exp/ple.py) | PLE/词表嵌入取数边界 | GL05 相对 GQ01 的差异处于部署波动内，尚无可确认独立收益；有主机指针生命周期要求 |

先在目标 vLLM-Ascend revision 搜索上述功能对应的已有实现和调用位置，再移植缺失的写回、状态或通信部分。`cloud_ops_turbo` 是被调用的算子库；本快照未包含其实现、二进制或适配许可，需在目标环境核对版本、签名和分发条件。优先级依据接入范围与可隔离性，**不是经实测排序的逐项加速量**。

## 各路径的算子契约

### 1. QSA 写回和注意力

`_run23` 将四行 `BF16 [4,2560]` 输入动态量化，调用 `cloud_qsa_prolog` 生成 Q/K/V/gate，调用 `cloud_qsa_compress_gemma_norm_mrope` 生成 index query 与四 token 压缩结果；`_native15` 调用 `cloud_qsa_sparse_attention`。`_publish45` 用一次 Triton launch、四个 program 写入 K、V、indexer raw 和 compressed 池，并返回当次完成组的压缩 key。其具体形状为 K/V `[4,1,256]`、raw 与 compressed `[4,128]`，池分别为 `[N,1,256]`、`[N,1,256]`、`[N,128]`、`[N/4,128]`，`N` 为 128 的倍数；地址索引是设备上的 `int64`，物理页大小 128。`ends` 必须落在 `[0,4)`，目标 token slot 和 group slot 必须有效。移植时将 vLLM 的 block table、逻辑位置、speculative 回滚后的物理位置逐一映射，不能把连续逻辑 token 假定为连续物理 slot。

QSA 路径还固定 indexer budget 512、compress=4、单请求图路径及独立的 MRoPE 位置。先保留 vLLM 的参考 QSA 输出，用同一前缀及回滚轨迹比对 query、选组、attention 输出和四种缓存写回；再单独替换写回，最后尝试 prolog/压缩/稀疏算子组合。代码中的 `_check23` 和 `_native15` 有对应检查，通用 paged/batched 参考语义见 [`ops.py`](../deploy/optimizations/qwen38-w8a8-gt05/overlay/engine/kernels/qwen4exp/ops.py)。单请求图缓存的地址、shape、stride、catalog 版本均须固定；请求切换或池重绑定时重录图。

### 2. GDN 四 token 卷积与状态提交

`plan()` 预计算按 `(step, channel, tap)` 取四步窗口的索引。`cloud_plan()` 将 `[2560,4]` 权重转为 Cloud 卷积所需布局并准备私有 scratch；`update()` 限定单 lane、`BF16`、`x=[1,2560,4]`、live conv history `[slots,2560,3]`、stage `[1,4,2560,3]`。它在调用 `cloud_causal_conv1d_update` 时保持 RSInfer 已提交的三 token 历史和 `num_accepted_tokens` 语义，`defer44` 路径将最终写回交给外部提交点。vLLM 的 speculative 状态策略若不同，应重新推导起点与历史，不可直接照搬 `accepted=1` 的解释。

`commit40()` 一次遍历 36 层，将已接受 step 对应的 conv `[2560,3]` 与 temporal `[12,128,128]` 从 staged 池写至 live slot。设备端检查 slot、step、lane，有效 lane 固定为 0；主机还检查 dtype、连续性、池形状和地址别名。其私有 NPUGraph 仅在池地址、shape、dtype、stream、owner generation 不变时复用。vLLM 应把这一守卫接到自己的 graph 生命周期和 request/slot 所有权上，并在 accept、reject、回滚、slot 复用后检查两类 live 状态与参考逐项相等。

### 3. MoE 与共享专家

`_mc2_pack` 将专家权重转 NZ 格式（`torch_npu` format 29）；`_serve48` 使用 `cloud_moe_fusion`，EP8 × TP4、隐藏维 2560、512 experts、top-k 10、D4，按 TP rank 取一行路由后在 TP4 组内汇集。共享专家的 gate/up/down GEMM 在侧流执行，主流进行路由与融合专家，合并时等待侧流。`_gm96_proof` 与 `_shared19_check` 校验两个 EP 副本、512 专家计数、路由概率和最终合并。vLLM-Ascend 可能已有融合 MoE，因此先比对其通信组、权重布局、量化 scales 和 shared expert 合并次序；仅替换缺少的双域派发或侧流重叠。不得把 TP4 组内 gather 改成 EP8 全域 gather，也不得在尚未完成的侧流上读取共享结果。

### 4. PLE 主机查表

`_host_hash32` 对三元 ngram、每 ngram 8 头执行与设备参考一致的有符号 64 位哈希；`_gather66` 从 128 片、每片宽 160 的 BF16 主机表拼接 `[4,2560]`；`_lookup94` 的原生编译路径把两步合并。它只适用于这套表结构、单请求 D4 和固定 payload `[43]`。缓存主机地址时同时持有 tensor/storage 的强引用，并逐次核对 tensor 身份及 `data_ptr`；`put()`、`set_()`、重新绑定和 slot 复用必须失效旧缓存。移植先验证哈希 ID 逐项相等，再按 BF16 位模式比对嵌入输出，最后测试表替换及回退。GL05 与 GQ01 的中位仅差 0.004563 ms/token，处于波动内，不应以这项作为确定性收益承诺。

## 跨层组合与不宜直接复制的部分

[`model.py`](../deploy/optimizations/qwen38-w8a8-gt05/overlay/engine/models/qwen4exp/model.py) 的 `_g25_run`、`_group68`、`_verify_replay` 把 36 个 GDN 层、12 个 QSA 层、共享专家和 TP4 通信接入图回放；`_draft_decode_graph`、`_draft25`、`_mtp_merge`、`verify40` 又包含 MTP 草稿、词表局部投影与接受长度处理。它们依赖 RSInfer 自己的状态池、graph owner、执行器和调度接口。移植到 vLLM 时应分解为模型层计算、状态提交和 graph 生命周期三个补丁，逐层验证；不要覆盖 vLLM 的执行器或调度器文件。

GT05 源码快照中还有 `core/worker`、`executors`、`core/plan` 和 `core/sched` 文件。这些是组合实验的运行环境，不是独立算子交付物。双并发尤其需要单独验收，不能用 GT05 单请求数字推断双并发结果。

## vLLM-Ascend 接收方的最小验收流程

1. 固定 vLLM-Ascend revision、镜像/CANN/torch-npu/Cloud 算子版本、权重、八卡 TP4/EP8 映射和单请求业务输入；保存原版延迟、接受轨迹、输出及峰值显存。
2. 按上表一次接入一项。先用固定输入比对独立算子输出和所有 live/staged 缓存，再验证单层、36+12 层、八秩、完整模型；对 QSA 加页边界和回滚，对 GDN 加部分接受及 slot 复用，对 PLE 加表重绑定，对 MoE 加两组 TP4/EP8 通信一致性。
3. 确认目标路径实际命中该算子和图回放，记录 fallback、launch 次数、graph 重录、接受步数。profiling 与正式计时分开；相同请求和设备背景负载下交替运行 baseline→candidate→baseline，重复热轮次，并单独报告首轮建图成本。
4. 单项收益、组合收益和服务 TPOT 分开登记。若候选改变接受步数、输出或状态，则先定位语义差异。双并发和不同输出长度使用各自基线，不与上述 700 输出数据合并。

PF05 四秩 profiling 的时间戳没有通过共同时间轴筛查，仅可使用**秩内时长**，不可据此计算精确跨秩关键路径。记录见本地 `.runs/.../next/device05/skew.md`；该运行产物不随 Git 分发。
