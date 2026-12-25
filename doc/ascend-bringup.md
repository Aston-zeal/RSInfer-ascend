# Ascend target bring-up

The package profile accepts device `npu`, a SoC architecture string and optional Python runtime requirements. To resolve for another machine, pass `--device npu --arch Ascend910_9391 --no-probe-runtimes --with-runtime torch_npu` to the package command. This declares a target; it does not verify the target's CANN installation. A package must opt in using `compat.devices = ["npu"]`. Existing CPU/CUDA manifests keep their defaults.

## Runtime seams still to port

| Source | Current dependency | First acceptance check |
| --- | --- | --- |
| deploy/rsinfer.py | serve --device npu selects ascend_eager and uses topology device IDs | One visible NPU maps to one worker, with eager execution explicitly selected |
| engine/platforms/torch_eager | ascend_eager shares eager buffer management and targets logical NPU devices | A real tensor resides on npu:0; allocation, views, stable pointers and release obey the platform contract |
| engine/platforms/cuda_graph | CUDA streams and graph capture | Eager path runs without importing CUDA graph implementations; assess Ascend graph capture separately |
| Worker and model packages | Device placement, collectives and accelerator-specific kernels | Compare deterministic single-die logits to a reference before introducing HCCL or quantized kernels |

Package resolution alone does not qualify an inference worker. After single-die inference, verify an update to a stateless unit preserves the weight buffer, and verify a failed update restores the baseline output. Multi-rank collectives and service performance require separate device runs.

## W8A8 专家数值回放

安装带有 `moe-w8a8-reference` 任务的 InferRSI，并在 RSInfer 仓库根目录使用装有 CPU PyTorch、safetensors、pyzmq 和 msgspec 的环境运行下列命令。两端只交换 JSON 文件，可以使用独立的 Python 环境。

```sh
for routing in balanced skewed; do
  inferrsi benchmarks run moe-w8a8-reference --case "$routing" --emit-input > "$routing.input.json" || exit 1
  PYTHONPATH=engine python doc/evaluations/w8a8_expert_replay.py "$routing.input.json" "$routing.output.json" || exit 1
  inferrsi benchmarks run moe-w8a8-reference --case "$routing" --check-output "$PWD/$routing.output.json" || exit 1
done
```

可独立安装的算子包位于 `deploy/packages/kernels-w8a8`。模型可通过 `kernels.catalog@1.call("moe.w8a8_experts@1", shape, tokens, scales, expert_ids, probabilities, active, weights)` 调用它。激活为 INT8，形状为 [行数, 隐层宽度]，每行一个 FP32 量化尺度。路由 ID 和概率均为 [行数, top_k]，ID 使用 int64，-1 表示空槽。active 是布尔行掩码。weights 中的 gate、up、down 均为按专家堆叠的 INT8 矩阵，各自的 *_scales 为逐专家逐输出通道的 FP32 尺度。返回合并后的 FP32 行张量和逐专家有效路由次数。

回放在本地进程加载 worker 单元，权重由 `state.weights@1` 从临时 safetensors 读取。一层验收模型将计划里的 token ID 映射到用例的激活和路由。序列化的 decode 计划通过内存队列进入 `core.worker`，经过 `executors.pytorch`、`core.plan` 和模型 forward，再由 catalog 调用算子。采样器保存实际收到的浮点输出，worker 按标准协议返回采样 token 和步骤统计。脚本核对回包的 rank、epoch、行号、采样 token 和实际执行的 solution 后才写结果。InferRSI 在独立进程验算输出和专家计数。这一验收覆盖单 worker 的执行和数值语义。完整模型、跨进程调度和设备性能需分别验证。

在安装了匹配版本 CANN 和 torch_npu 的环境里，给回放脚本加上 `--gemm-backend npu`，将结果写入独立的文件。该路径使用当前逻辑 NPU 执行 gate、up 和 down 的 INT8 矩阵乘法，取回 INT32 累加值，其余步骤在 CPU 上执行。这样可以单独定位矩阵乘法的数值偏差。结果中的 `gemm_backend` 记录所选路径。设备验证需实际跑通两个用例，本地 CPU 用例仅用于对照。[Ascend npu_quant_matmul 的 A3 输入输出约束](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_quant_matmul.md)

## Ascend worker 平台

`serve --device npu` 选择 `ascend_eager`。每个 worker 按拓扑分配的设备 ID 设置 ASCEND_RT_VISIBLE_DEVICES，单进程在逻辑 NPU 0 上分配张量。显式设备列表沿用 --gpus。Ascend eager 通过 torch_npu 查询设备和显存、获取当前 stream、同步设备。多 rank 的设备通信组选择 HCCL，主机控制数据沿用 Gloo。模型包仍须声明支持 npu 并提供设备兼容的实现。当前验证覆盖本地配置与运行时分派，真机分配、通信、完整模型仍待验证。本地算子分析与候选验收见下文。

## 用已有 W8A8 计数器测试候选

在仓库根目录运行。两个 skill 仓库使用本地检出，InferRSI 环境需要包含 moe-w8a8-reference。输出目录须为新目录。

```sh
PYTHONPATH=engine python doc/evaluations/w8a8_tuning_round.py \
  --counters "$W8A8_COUNTERS" --msagent "$MSAGENT_ROOT" --cannbot "$CANNBOT_ROOT" \
  --infer-src "$INFERRSI_ROOT/src" --infer-python "$INFERRSI_PYTHON" --output "$NEW_ROUND"
```

输入为 CloudMoeFusion 的逐 rank 计数器摘要。适配器把各流水时间的中位数除以同 rank 的任务时长中位数，交给 msAgent bound_analyzer 初筛。输出中的原始 occupancy 提示仅适用于逐 block 数据，在本回放中不可使用。脚本用 CANNBot bottleneck_to_sources 检索策略，在匹配 P71 时生成独立的 CPU 候选包。两个专家投影复用一次转换后的输入矩阵，用于验证共享输入的数值语义。设备端 L1 IBShare 的实现、适用条件和实际加速仍需另行验证。已有候选包也可通过 w8a8_expert_replay.py 的 --units-root 与 --expect-solution 送入同一个验收入口。

## P71 设备端候选

`deploy/packages/kernels-w8a8/p71/generate.py` 接收上一轮的结果目录、原始计数器与本地 CANNBot 检出。它核对策略、数据摘要和采集形状，使用 CANNBot 的直调 Torch 扩展 CMake 模板与 RSInfer 的 INT8 专用 kernel 模板生成独立源工程。source_manifest.json 记录输入与生成文件的 SHA256。当前为 dav-2201 实验候选。P71 原始策略卡标注 A2，A3 的工具链兼容性与实际分块需要实测。

```sh
python deploy/packages/kernels-w8a8/p71/generate.py --round-dir "$ROUND" --counters "$COUNTERS" --cannbot "$CANNBOT_ROOT" --output "$NEW_PROJECT"
cmake -S "$NEW_PROJECT" -B "$NEW_PROJECT/build" -DPython3_EXECUTABLE="$(command -v python)"
cmake --build "$NEW_PROJECT/build" --target p71_ops
python deploy/packages/kernels-w8a8/p71/verify_device.py "$NEW_PROJECT/build/libp71_ops.so"
```

编译使用已配置 CANN 的 Linux 环境和匹配的 torch_npu。worker 启动时通过 `w8a8.p71_library` 指定该库的绝对路径，检查 PrivateUse1 注册，再向 catalog 注册 `ascend.p71_gate_up`。每个新二进制使用新 worker 进程。已有模型需通过 `moe.w8a8_experts@1` 调用专家层。设备 worker 回放入口支持 `--p71-library`，需传入宽度 2560、每专家中间维度 640 的用例。

每次投影将有效路由分块至 16 行。单个 MIX 块的两路共享 16 × 2560 字节的输入，分别乘以 gate 和 up 权重并写入 INT32 输出的不同列。实际 tiling 必须给出两路各 640 列、完整 M/K 分块及 A 在 L1 全载。缩放、SwiGLU、再量化、down 和 combine 由 worker 继续在 NPU 执行。该实现每块包含 tiling 计算和上传，首次上机验收以正确性为准。记录选中的 solution、实测 MTE2 和端到端 TPOT 后才判定收益。

### Qwen 稀疏 MLP 的同路径 A/B

模型包在独立的 rsinfer-packages 仓库。将本仓库的补丁应用到该仓库的固定版本，然后使用其中的 qwen38 包和本仓库的 kernels-w8a8 包。保留原有 dense MLP 和 MTP dense MLP 分支。带专家的 decoder MLP 通过 router 计算 FP32 softmax/top-k，按需归一化，动态量化输入，再调用 catalog。当前实现面向单 rank、同构 SwiGLU 路由层，支持可选的 sigmoid 门控 W8A8 共享专家。完整 Flash-Next 模型的专有注意力及 EP 通信需要另外适配。

从 RSInfer 根目录执行，令 PKGS 指向独立包仓库的干净检出，FIXTURE 指向已有 balanced 或 skewed W8A8 JSON 文件。

```sh
git -C "$PKGS" checkout 1abf82b1577acef24f4c74dcda6f4d9b8e81a42e
git -C "$PKGS" apply "$PWD/deploy/packages/kernels-w8a8/p71/qwen38-w8a8.patch"
PYTHONPATH=engine python doc/evaluations/qwen_w8a8_ab.py "$FIXTURE" result.json \
  --model-units "$PKGS/packages/models/qwen38/units" --pattern balanced
```

另一次回放用 skewed JSON 和 `--pattern skewed`。驱动从夹具中取活跃非零输入与专家权重，扩展到 14 行和目标 2560/640 维度，并生成可复现的 router 权重。它只创建一次含 `model.layers.0.mlp.gate.weight` 和逐专家 `{gate,up,down}_proj.{weight,weight_scale}` 的 safetensors。两个 worker 实例分别通过原模型的加载器将相同文件装入，再调用同一个模型方法。报告包含文件摘要、实际路由、catalog 选择、采样和逐元素误差。

在 A3 配好 torch_npu 并编译 P71 后，同一回放命令增加 `--device npu --p71-library /absolute/path/to/candidate.so`。A 使用 NPU 原生 gate/up，B 加载自定义算子。两臂复用相同输入、router、量化、down 和 combine。模型单元本身也使用同一 catalog，启动配置中 A 的 `w8a8.p71_library` 为空，B 填库路径。此回放验收一层的数值正确性，真实模型权重及服务性能需要独立测量。

### 从安装工作区验证混合注意力整模

以下命令从上述同一固定版本的干净包仓库起步。两个补丁分别适配 Qwen 路由层和 eager 依赖包。后者也修复了 Ascend 上大容量 GDN 状态池复用时部分层未清零的问题。生成的单 rank 工作区包含参考算子、W8A8、公共层、KV/GDN 状态和调度策略。

```sh
git -C "$PKGS" apply "$PWD/deploy/packages/kernels-w8a8/p71/qwen38-w8a8.patch" "$PWD/deploy/packages/qwen-eager-dependencies.patch"
python deploy/rsinfer.py pkg install qwen38 ./deploy/packages/kernels-w8a8 --registry "$PKGS/packages" --device npu --offline --no-recommends --mode copy -w ./ws-qwen
OMP_NUM_THREADS=1 python doc/evaluations/qwen_eager_acceptance.py ./ws-qwen ./cpu-result --http-port 18880
```

在 Ascend 950 上，torch_npu 2.13.0 对形状为 `[48, 92, 48, 128, 128]` 的 FP32 状态池执行 `index_fill_` 时，实测物理槽 91 的第 44–47 层（从 0 开始）仍有残留。补丁在 NPU 上逐层清零目标槽。以下回归测试直接调用安装后的 `MambaPool.clear`，检查单槽、多槽及未选中的槽。需预留约 13 GiB 设备内存及运行时开销。

```sh
PYTHONPATH=./ws-qwen/engine:./engine python -m pytest -q doc/evaluations/test_gdn_clear_npu.py
```

Linux 上 `--http-port` 会启动实际的本机 HTTP 服务并在验收后停止。Windows 可省略该参数运行整模 worker 验收。脚本生成四层小权重，覆盖三层 GDN、一层 paged attention 和每层两个路由专家及一个不同宽度的门控 W8A8 共享专家。它以 HF 的 CPU 模型和独立逐专家计算为参考，对照整段及分块 prefill 之后连续 decode 的 logits、token 及使用中的缓存。结果写入新目录的 result.json。在已配置的 NPU 环境，对同一命令添加 `--device npu` 并给一个新的结果目录，验收原生 NPU 专家路径；P71 专项验收仍使用上节的 2560/640 形状。

HTTP 验收会应用等价的算子修改，在候选初始化中注入失败，再恢复原包、执行 sleep/wake，逐次请求对照 HF 输出和服务标识。整模 worker 还用同一 checkpoint 对照 MTP 验证宽度 2、3 与普通贪心解码。固定合成草稿权重用于覆盖单 token 提交和多 token 提交，接受率仅用于检查执行路径。

双 rank 验收可附加 `--ep-pair`，NPU 上通过 `--ep-devices` 指定当前分配的两个物理 die ID。它以同一份权重开启 `serve --qwen-expert-parallel` 和 MTP，经 HTTP 再次校验输出。一个调度域向两个 rank 提交相同输入，各 rank 在加载阶段只读取并分配自己的路由专家，算完局部输出后以 FP32 求和，共享专家在每个 rank 独立计算。CPU 使用 Gloo，NPU 使用 HCCL。这条路径用于检查专家切分、合并和 token 一致性；生产分组 TP/DP、异步 all-to-all dispatch 及计算通信重叠仍需单独适配。

NPU 结果中的 `decode_device_us` 使用 stream event 记录每个 MTP 验证步的设备时间。小模型的数值验收使用构造权重，不能代替生产请求的 TTFT、TPOT、吞吐和精度评测。

### Ascend 调优资料检索

`doc/evaluations/ascend_knowledge.json` 保存中文技术摘要、适用范围、RSInfer 实验建议、上游提交和文件对象摘要。来源包括 CANN Ascend C、ops-transformer、HCCL、TorchNPU OpPlugin、msprof-analyze、ModelSlim 和 vLLM-Ascend。查询只使用本地索引。可用下列命令查看全部条目、按任务查询，以及从已有 Git 仓库读取固定版本原文。读取原文需要本地已有对应提交和文件对象。

```sh
python doc/evaluations/ascend_knowledge.py --list
python doc/evaluations/ascend_knowledge.py --search 专家矩阵乘 mte2_stall
python doc/evaluations/ascend_knowledge.py --search HCCL 通信重叠
python doc/evaluations/ascend_knowledge.py --read grouped-matmul --checkout "$OPS_TRANSFORMER_ROOT"
```

W8A8 回放把命中条目和索引 SHA256 写入 result.json。P71 生成器会把这轮的来源 ID、固定链接和 blob 写入 source_manifest.json，便于复查候选依据。检索排序按匹配术语数量；算子适用性、性能收益和精度仍由实验判定。更新资料时同步核对提交、文档内容和适用范围，再更新摘要。

### 常驻 eager worker 上切换 P71

先用同一个 worker 和一份常驻权重运行基线、候选、恢复基线三个 decode 步。报告列出每一步真正执行的 solution、误差和本地单元重载耗时。恢复后的 CPU 结果逐元素与首次基线相等。设备端运行需要已为当前 CANN / torch_npu 编译的 P71 库。

```sh
PYTHONPATH=engine python doc/evaluations/qwen_w8a8_ab.py tests/units/pkg/p71_replay_fixture.json cycle.json \
  --model-units "$PKGS/packages/models/qwen38/units" --pattern balanced --live-cycle \
  --device npu --p71-library /absolute/path/to/candidate.so
```

启动安装了本版本算子包的 eager 服务时，附加 `--set w8a8.p71_library=/absolute/path/to/candidate.so --set w8a8.p71_mode=baseline`。各 NPU worker 在开始服务前加载同一不可变库并核对设备端注册。运行中通过现有控制面的更新屏障切换：

```sh
./deploy/bin/rsinfer control apply --config '{"w8a8.p71_mode":"p71"}' --dry-run
./deploy/bin/rsinfer control apply --config '{"w8a8.p71_mode":"p71"}' --intent "trial P71"
./deploy/bin/rsinfer control apply --config '{"w8a8.p71_mode":"baseline"}' --intent "restore native W8A8"
```

先核对 dry-run 的参与进程和重载范围，确认目标拓扑无需重启。切换针对同一个预加载二进制和 P71 支持的专家尺寸。新二进制仍需新进程；使用不同文件名保留可追溯性。多 rank 的请求停顿需在目标拓扑下以外部请求实测，回放里的 `local_reload_ms` 只计量单 worker 的 runtime reload。

### 用文件选择本次实验

启动一份安装本版本算子包的 eager 服务，预加载 P71 并选择 baseline。每个服务使用独立开关目录，由一个控制端进程监视。以下命令中的 RUN 指服务的 run 目录。监视器支持连续运行或单次同步（`--once`）。

```sh
FLAGS="$RUN/experiment-flags"
python doc/evaluations/experiment_flags.py --run "$RUN" --flags "$FLAGS"
```

在另一终端执行 `touch "$FLAGS/p71.enabled"` 或 `touch "$FLAGS/jump_moe.enabled"`，删除当前标记即恢复 baseline。两个标记同时存在会报告冲突并保留已有配置。每次改动后等待 `status.json` 的 mode 与请求相同且 state 为 ready，检查 workers 中的目标进程。监视器在 dry-run 后通过 control apply 提交，再从各 worker 的 introspection 读回配置。压测期间让监视器独占该配置键。ready 表示配置已确认；具体请求使用的算子另由 catalog 回放核验。

jump_moe 在所有调用该 W8A8 路由专家实现的位置返回零贡献，保留路由、共享专家及外层残差路径。这个开关用于诊断该段耗时；精度验收使用 P71 与恢复后的基线。

A3 的原生双投影候选通过 `packed.enabled` 选择。Qwen 加载器把 checkpoint 中每个 routed expert 的 gate 和 up 写入同一个 INT8 缓冲区的两个切片，基线与 P71 各自读取对应视图。packed 路径执行一次量化矩阵乘法并拆出两路 INT32 输出。使用配套的 Qwen 补丁后，NPU 的 `--live-cycle --packed-trial --timing-steps 60` 会额外测量该候选和恢复后的基线。每组预热三步，记录单层 worker 从取步到同步完成的耗时，包含回放采样开销。

持续压测中，默认策略可能因已有请求而拒绝切换，并保持原配置。需要等待已有请求完成时，可在文件监视器命令上添加 `--wait-empty 15`（秒）。排空期间新请求可能收到 HTTP 503 和 Retry-After，压测时应同时记录拒绝次数与成功请求的耗时。

`grouped.enabled` 在 packed 投影基础上为小批量 decode 增加一个路由实验。它将已掩码的专家 ID 一次复制到主机，按专家整理行号和 top-k 槽位，再一次上传索引，仅执行有 token 的专家。通过与 packed 对照可以单独测量这项改动。

`gmm.enabled` 将本 rank 所有有效路由按专家排序，使用两次 NPU grouped matmul 分别完成合并的 gate/up 和 down 投影。专家间共享调用，激活和逐通道量化尺度保留，合并按专家顺序进行。需使用配套 Qwen 权重布局。空路由返回全零贡献。

`planned.enabled` 保留两次 grouped matmul，将小 decode 批次的专家分组、累计 token 数和输出归并索引在主机上准备，再一次上传。与 `gmm.enabled` 的对照衡量准备路由的成本；它适用于 CPU 同步开销可接受的小批次，尚需按实际并发和序列长度验证。

若 checkpoint 的 routed experts 是 INT8、共享专家的三个投影及 sigmoid 门权重是 FP32，使用 `--set qwen.shared_expert_fp32=true`。模型将共享专家保留为 FP32 SwiGLU，按原精度计算并在路由专家归并后相加。该启动配置会改变权重缓冲区声明，默认继续使用 W8A8 共享专家。可用 `qwen_eager_acceptance.py --fp32-shared` 对照独立模型的 logits、缓存和生成结果。

### 用真实 checkpoint 回放多 rank MoE 层

安装配套 Qwen 和 kernels-w8a8 包后，可对含 FP32 共享专家、对称 INT8 路由专家的索引式 safetensors checkpoint 做逐层检查。每个进程只加载本 rank 的专家，使用相同的随机 hidden，按实际模型路径完成路由、两次投影、HCCL 归并和共享专家计算。回放先逐元素核对完整层输出，再以正序和反序测量各候选。每个 rank 分别写出每组样本的平均毫秒数。

```sh
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  doc/evaluations/checkpoint_moe_replay.py "$WORKSPACE" "$CHECKPOINT" "$RESULTS" \
  --layer 0 --rows 1 4 14 32
```

先为进程配置已分配的 NPU；运行前按 rank 数预留该层权重的 HBM。CPU 单进程可加 `--device cpu` 验证装载和 reference 路径。种子输入和逐步同步适合定位算子差异，服务 TPOT 仍通过流式请求测量。量化偏移若存在，加载器检查其长度及数值；当前仅支持零偏移。

## Feature validation

Use one running engine for **every change confirmed safe to hot-apply**. Use an isolated deployment for any change with known or unresolved hot-reload risk, including changes requiring a restart. Develop independent candidates and run CPU comparisons in parallel. Serialize timing runs on the same NPUs.

1. Inspect the change plan with `control apply --dry-run` using the same `--source` or `--config` as the proposed change. Check the affected ranks, transitive consumers, restart requirements and rollback path. A live setting such as `sched.overlap` is a candidate for reuse when the plan and runtime confirm the scheduler alone changes.
2. Check the lifetime of weights, host tables, request state, communicators and captured NPU graphs. For example, a Qwen model reload may create an empty PLE table while the resident weights skip loading. A kernel-only change may leave old graph captures active. Isolate these cases until rebinding, graph invalidation and rollback have been verified. Record the specific risk for each isolated run.
3. For a safe change, finish the current workload, apply with `--wait-empty`, and verify a committed change, expected worker identities and the effective configuration or executed kernels on every affected rank. Verify graph reuse or recapture as appropriate. If evidence is missing, invalidate the measurement and isolate the candidate. Avoid forced interruption of requests.
4. Compare baseline, candidate and restored baseline on the same inputs. Record switch time, warm-up and graph capture separately from steady-state latency. Save the plan, changes, output checks, memory and performance results per variant. Keep single-request screening separate from formal concurrency and accuracy acceptance.

Example using the deployment CLI on a dedicated test engine with overlap initially disabled. Measure the baseline before the first change and the restored baseline after the last change.

```bash
python deploy/rsinfer.py control apply --run "$RUN" --config '{"sched.overlap":true}' --dry-run
# Review the plan before committing.
python deploy/rsinfer.py control apply --run "$RUN" --config '{"sched.overlap":true}' --wait-empty 60
# Confirm activation and measure the candidate before restoring the baseline.
python deploy/rsinfer.py control apply --run "$RUN" --config '{"sched.overlap":false}' --dry-run
# Review the restore plan.
python deploy/rsinfer.py control apply --run "$RUN" --config '{"sched.overlap":false}' --wait-empty 60
```
