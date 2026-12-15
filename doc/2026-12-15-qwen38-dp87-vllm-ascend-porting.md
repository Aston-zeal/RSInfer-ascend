# Qwen3.8 W8A8 MTP 双并发特性移植交接

面向 vLLM-Ascend 开发者。本文以 RSInfer 八卡实测通过的 DP87 为目标，说明应移植的语义、接入边界和验收顺序。源码快照是供阅读和差分的参考，**不可直接覆盖 vLLM 文件**。RSInfer 的 executor、scheduler、state pool 和 NPUGraph 生命周期都与 vLLM 不同，移植时需要接入 vLLM 自己的执行路径。

## 验收结果

负载为两个独立请求，各 12000 输入 token、15 张图片和 700 输出 token，Qwen3.8 W8A8、双 TP4/EP8、MTP 三步草稿。八卡在同一进程预热后连续三轮真实重叠解码。客户端 TPOT 按首末 token 到达时间差除以 699 计算。

|轮次|请求 A|请求 B|连续双行步|整批时间|
|---|---:|---:|---:|---:|
|串行热对照|9.600 ms|9.725 ms|0|40.435 s|
|并发 1|9.580 ms|9.716 ms|246|28.339 s|
|并发 2|9.644 ms|9.770 ms|246|28.471 s|
|并发 3|9.668 ms|9.792 ms|246|28.142 s|

六个并发读数平均 **9.695 ms/token**，最慢 **9.792 ms/token**。与 DUAL14 的 11.556 ms 两轮平均相比，整体降低约 16.1%。DP87 的首词分别约 21.0–21.6 秒。三轮均有 246 个连续双行解码步，随后 B 多解码 3 步。两条正文与本部署串行和相同预填策略的 DP77 指纹一致，与 DUAL14 指纹不同。字符检查未发现乱码或异常重复，**但这不代表回答符合任务要求**。抽样正文出现不符合预期的元分析/指令式表述，任务准确率和语义合规性尚未验证。TPOT 结果不代表模型质量等价。

详细测量、启动参数和复核入口见 [DP87 实测记录](../deploy/optimizations/qwen38-w8a8-dp87/README.md)。DP79 是 DP87 的 decode 基线快照，可查看 [DP79 记录](../deploy/optimizations/qwen38-w8a8-dp79/README.md)。较早的单请求算子笔记见 [Ascend 算子交接](2026-12-15-ascend-operator-handoff.md)。

下一模型可复用的实验设计、Ascend 上机纪律和失败候选结论汇总于[调优经验手册](2026-12-15-ascend-model-optimization-playbook.md)。

## 移植范围与优先顺序

先在目标 vLLM-Ascend revision 中搜索等价实现，优先移植缺失的数据流和内核优化。表中 vLLM 接入点按职责描述，因为接收分支及其模块拆分尚未指定。

|顺序|DP87 特性|RSInfer 参考源码|建议接入 vLLM 的位置|注意点|
|---|---|---|---|---|
|1|MTP decode 的稀疏状态检查、周期审计和状态写回优化|DP79 [model.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/models/qwen4exp/model.py)、[hc38.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/models/qwen4exp/hc38.py)、[qsa.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/layers/qwen4exp/qsa.py)|MTP verify/draft、QSA KV/indexer cache 更新、GDN 状态提交和 CUDA/NPU graph capture 生命周期|只移植 vLLM 缺少的具体路径。保留原参考计算和采样语义，按 vLLM 的请求、slot、graph 所有权重建失效规则。|
|2|EP8 双 TP4 双请求执行与 owner 固定|DP79 [spec.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/executors/pytorch/spec.py)、[executor unit.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/executors/pytorch/unit.py) 及 scheduler/worker 参考文件|speculative scheduler 到 model runner 的 batch 形成、DP/EP rank 间请求归属和请求完成路径|这是服务执行策略，不能把 RSInfer planner 或 worker 文件整体搬进 vLLM。保证两个 TP4 域对 EP8 collective 的参与顺序一致，处理取消、超时和请求重排。|
|3|贪心选词与 D4 接受长度合并|DP79 [hc38.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/models/qwen4exp/hc38.py) 中 `_accept76`、`accept76`，调用处在 [model.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/models/qwen4exp/model.py)|MTP 接受判定和 token/accept length 生成|验证分片并列时选最小 token ID、NaN/Inf 的拒绝策略、三个草稿位置的连续前缀接受规则。保留原 sampler 作为 oracle。|
|4|将图形态的全真专家 mask 改为无 mask 快速路径|DP79 [model.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/models/qwen4exp/model.py) 中 `_serve48`、`_full75`、`_shared19_check`|Ascend fused MoE dispatch/fusion 的全有效 token 路径|先确认当前 `cloud_moe_fusion` 版本对 `x_active_mask=None` 的契约。DP87 保留半掩码参考、路由计数和双 EP 副本对拍，不应删除错误检测。|
|5|融合并调度有限性、图结果和参考校验回读|DP79 [model.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/models/qwen4exp/model.py) 的 `_tv72`、`_audit_piece57`、`_mtp24_audit`，以及 [hc38.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/models/qwen4exp/hc38.py) guard|图内只读 reference/audit 任务和 host 消费结果之前的事件同步|周期性抽检不能省略。把可合并的 device flags 合并后仍按旧顺序报告错误。图输出若会被下一次 replay 覆盖，必须复制到有明确所有权的张量。|
|6|复用草稿 mRoPE 固定参数|DP79 [ops.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/kernels/qwen4exp/ops.py) 的 `_table67`、`_norm67`，调用处在 [qsa.py](../deploy/optimizations/qwen38-w8a8-dp79/overlay/engine/layers/qwen4exp/qsa.py)|草稿 QSA 的 mRoPE、Gemma norm 和草稿输入准备|仅复用模型配置不变的频率、轴索引和增益。逐层校验角度、轴顺序、dtype、广播和多模态位置。|
|7|固定形状双请求预填分块，另限制浮点 MoE 临时路由数|DP87 [prefill policy](../deploy/optimizations/qwen38-w8a8-dp87/overlay/engine/policies/prefill_first/unit.py)、[spec.py](../deploy/optimizations/qwen38-w8a8-dp87/overlay/engine/executors/pytorch/spec.py)、[executor unit.py](../deploy/optimizations/qwen38-w8a8-dp87/overlay/engine/executors/pytorch/unit.py)、[ops.py](../deploy/optimizations/qwen38-w8a8-dp87/overlay/engine/kernels/qwen4exp/ops.py)|chunked prefill scheduler、model runner 输入切片、block table/KV 分配以及浮点专家批量矩阵乘|832 方案是针对本验收负载的专用计划。每请求 4096 前缀后处理 8×832、2×512 和 224。该计划依赖 RSInfer 对半页 KV 的增量分配方式。vLLM 应先核对 page/block 对齐和前缀缓存，不要照抄常数。|

建议先完成顺序 3–6 的单请求 decode 微测和逐项校验，然后实现顺序 2 的双 TP4/EP8 请求归属，最后单独评估顺序 7 的预填策略。DP87 端到端成绩由 DP79 的 decode 组合与 DP87 的预填调整共同构成。DP79 并发均值为 9.890 ms，DP87 为 9.695 ms。该差值只适用于这两套完整组合，**不可拆成 832 分块或某一内核的独立收益**。

## 算子与状态契约

### 双域并发 decode

双请求分别固定归属两个 TP4 域，两个域都参加 EP8 collectives。每个 decode step 都必须在 rank 全体保持相同 collective 数量、调用顺序和 tensor shape。只有 owner TP4 运行其请求的模型前向。非 owner 域的配合 token 和 KV 位置需要按 RSInfer 的 shadow/prefix 规则维护，不能让第二条请求读取未写入的 KV page。vLLM 的 paged KV、请求 swap、抢占和取消策略不同，先限定无迁移实验建立正确基线，再扩展运行条件。

### MTP 接受判定

D4 每次 target 验证产生四个候选位置，三个草稿 token 逐位与 target greedy token 对比，只接受从位置零开始的连续匹配前缀并保留一个 target token。TP4 词表分片的并列分数必须保持既有最小 token ID 规则。`_accept76` 把分片的 16 组 `(score, token)` 结果选胜和连续接受长度计算合为一个小 kernel。移植应独立比较全词表 logits、四个 token、accept length 和最后接受位置，覆盖并列、NaN、Inf、每个拒绝位置及图回放重入。

DP74 曾尝试把两个域的词表投影合成共享 EP8 投影。其文本指纹虽没变，B 的接受步数却从 248 变成 284，TPOT 退化到约 11.5 ms。问题与不同 MTP 图分支间的通信 buffer/图地址生命周期相关。DP87 未使用该方案。此案例说明仅比较输出哈希不足以验证 speculative decode。

### MoE 全真 mask

DP75/DP87 对四行都有效的目标图使用无 mask fused-MoE 路径。原掩码路径仍用于半有效参考检查，并对比路由 ID、概率、专家计数、EP 副本及共享专家合并结果。上机需确认算子 ABI 中无掩码参数的语义、输出初始化责任、空路由行为和所有 rank 的计数一致。错误路径保持有 mask 的安全参考，不让不可信图输出直接驱动专家索引。

### 预填 832 分块

正式配置关闭 radix/prefix cache，以 128-token 物理页作基准。单请求与双请求对照使用完全相同的分块。DP87 的 scheduler 针对两个相同 12K 请求固定首个 4096 前缀阶段，之后两个 TP4 域以相同 shape 各自处理请求尾部。主要分块 832 可提高后续重叠解码前的 prefill 吞吐，但实际 KV allocator 可能要求整页。必须在 vLLM 中对 block allocate/reuse、request cancel、preemption、image payload、位置编码和 block table 回收进行适配验证。无完整页复用证明时，改用页对齐分块并重新测量，不能以 DP87 数字作预期保证。

`float_moe` 在 `rows>512` 且路由数超过 384 时，将选中的专家权重分段进行 BMM，单段最多 384 条，避免一次性构造过大的临时 `gate_up` 张量。保持原路由排序、SiLU、gate/up 顺序、量化与否、权重乘法、`index_add` 累加顺序。固定 chunk size 可能影响 kernel 效率，需按 vLLM 当前的 grouped GEMM/MoE 路径判断是否需要移植。

## 不能直接照搬的实验结论

- DP87 两条输出与 DUAL14 不同。只确认了正文可读、无乱码/异常重复，并与相同分块的串行输出一致。未做任务准确率和语义等价评估。
- 832 分块的三轮均值是 10.062 ms，A/B 步数 246/249。DP87 再叠加 DP79 decode 优化后，三轮六读数全部低于 10 ms。两者差异来自完整组合。
- 960 分块平均约 10.954 ms，896 分块约 10.151 ms，均劣于 832。不要根据 chunk 越大越快的假设替换配置。
- DP74 共享词表投影发生接受步数回退，不能移植其代码或只用正文 SHA 作验收。
- 本测量为固定两请求、每条 15 图、各 12K 输入和 700 输出。不同到达率、prompt 长度、图像数、输出长度、batch size、TP/EP 拓扑、CANN/torch-npu/Cloud 算子版本都需要独立复测。

## vLLM-Ascend 移植验收顺序

1. 记录目标 vLLM 和 vLLM-Ascend commit、容器/CANN/torch-npu/`cloud_ops_turbo` 版本、模型权重校验、设备拓扑和启动参数。确认 vLLM 是否已有等价优化，先只做缺失部分。
2. 在不改变算法和请求计划的情况下复现原始 TP4/EP8 MTP 双并发指标。记录请求 ID、首词时间、客户端 TPOT、accepted length 序列、每轮重叠步数、整批时间和正文 SHA。
3. 一次只移植一个 decode 算子或 graph/state 路径。对比独立 kernel 结果、完整 logits、状态池和 accept trace。至少运行串行、真实双行重叠和状态复用/回滚用例。
4. 预填分块作为单独变量测试。先使用页对齐安全配置，再测试 832 变体。确认 scheduler 日志中请求真实重叠，检查 KV block table 与物理 slot 对照。
5. 同一进程预热后至少三轮计时。每轮 A、B 都必须低于目标阈值。TPOT 用客户端 token 时间戳计算，不以 device kernel 平均、TTFT、串行时延或挑选较快一条代替。
6. 任一输出、accept count、KV/GDN/QSA state 或 rank 间 collective 有变化，先停止性能比较并定位差异。准确率评估未完成前，报告限于性能和文本可读性结论。

DP87 源码 SHA-256 清单在 [快照目录](../deploy/optimizations/qwen38-w8a8-dp87/sha256.json)。本地原始轮次、调度日志、marker、正文质量统计和复核脚本存于工作区忽略目录 `.runs/qwen38-w8a8-tpot13/profile-priority/tune-1214/next/`，不会随仓库克隆。可复核脚本为 `dp87/verify.py`。目标 vLLM revision 未指定，因此本文提供职责级接入位置，不声称已有特定分支的精确文件路径。
