# W8A8 原生基线支持范围（2026-12-11）

本包给 eager worker 提供对称 W8A8 算子及可审计的 catalog 选择。下列目标尺寸来自本轮只读预检的 `model-config.json`、`model-summary.json` 和 `quant_model_description.json`；config SHA256 为 `889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b`。合成 shape 契约与真机数值/性能证据严格分开。

## 目标 checkpoint 的量化边界

| 模块 | 已核实的权重与形状 | 原生路径决策 |
|---|---|---|
| 48 层 routed MoE | 512 专家、top-k 10；gate/up `[640,2560]` I8，down `[2560,640]` I8；scale/offset 为逐输出通道 F32 | 使用 `moe.w8a8_experts@1`，2560/640 通用原生基线 |
| 共享专家及 gate | gate/up/down 与 router 均为 F32 | **不使用** `moe.w8a8_shared@1`；模型必须走 FP32 shared expert |
| 12 层 QSA | q `[12288,2560]`、k/v `[512,2560]`、index_qk `[640,2560]`、o `[2560,6144]`，均 I8 + F32 scale/offset | q/k/v/index 输入宽 2560；o_proj 输入宽 6144，不能误用 2560-only packed 候选 |
| 36 层 GDN | 投影、conv、norm、A_log/dt_bias 均 FLOAT/F32 | 保持浮点 GDN，不新增 W8A8 转换 |
| 1 层 MTP | full-attention；attention/experts 均 FLOAT/F32 | 走既有 verify/draft 和浮点层，不调用上述 W8A8 投影/专家 |
| HC / LM head / vision | 以 F32 或 BF16 浮点权重为主 | 保持 `kernels-hc` reference 或显式浮点候选 |

量化描述只证明 offset 的 dtype/shape，不证明其数值为零。当前 W8A8 路径是对称量化，模型加载器必须逐张量检查 offset 全零；发现非零值应拒绝加载，不能丢弃 offset 后继续计算。

## MoE 路由专家

- 公开 definition：`moe.w8a8_experts@1`；通用 `moe.w8a8_shared@1` 仅用于其他确实含 INT8 shared expert 的模型。
- 输入激活为 INT8 `[rows, hidden]`，每行一个 FP32 scale；路由 ID 为 INT64 `[rows, top_k]`，`-1` 表示空槽；概率为 FP32，active 为逐行 BOOL 掩码。
- `gate`、`up`、`down` 是 `[experts, out, in]` INT8 权重，对应 `*_scales` 是 `[experts, out]` FP32 逐输出通道 scale。重复专家 ID 的每个有效槽都计入输出。
- 输出是 FP32 `[rows, hidden]` 及逐专家有效路由计数。错误 dtype、维度和越界路由不作静默修正。
- `ascend.native_experts` 执行 `torch_npu.npu_quant_matmul`，先得到 INT32 累加，再在通用组合代码中反量化、SwiGLU、再量化及归并。
- 固定原生基线时设置 `w8a8.p71_mode=baseline`，避免 auto 同时注册其他候选。CPU 使用 `reference.w8a8_experts`。`packed`、`grouped`、`gmm`、`planned` 和 P71 都是独立实验路径，不是本基线的完成证据。
- catalog 的 `shape={"tokens": rows, "width": 2560}` 和 solution recording 保持不变，供后续按 decode/MTP verify 行数归因。MoE 外的 HCCL reduce 不被算子隐藏，通信 profile 仍在模型/executor 边界。

## QSA 投影与回退

- 公开 definition：`qsa.w8a8_projections@1`。原生路径只接受 BF16 激活；权重使用调用方已转置的 INT8 矩阵和 FP32 逐输出通道 scale。
- 设置 `qsa.w8a8_projections=true` 后，NPU worker 注册 `ascend.qsa_w8a8_split`。它逐投影调用 `npu_dynamic_quant` + `npu_quant_matmul`，返回与 `widths` 对应的 BF16 tuple。独立 solution ID 供运行日志核验。
- `qsa.packed_projections=true` 才额外注册实验候选 `ascend.qsa_w8a8_packed`；它要求同时开启上述基线且运行在 NPU。
- 目标的 q/k/v/index 输入宽 2560，显式开启 packed 时命中候选；o_proj 输入宽 6144，不满足 packed gate，自动选择 `ascend.qsa_w8a8_split`。关闭 packed 时所有 BF16 宽度都使用 split。
- 直接调用 `register_qsa(register)` 保留历史 A/B 行为，即同时注册 split 和 packed。worker 默认不开启 QSA definition；模型需要该能力时必须显式设置 `qsa.w8a8_projections=true`。
- 非 BF16 激活在 dispatch 前明确报错，不通过改变输出 dtype 来假装支持。

## 稀疏注意力、HC 与 MTP

- `qsa.group_attention@1` 的 reference 是逐 token gather；`ascend.qsa_group_gather` 仍受既有 page/head/dim/BF16 gate 和 `qsa.paired_kv` 开关约束，未命中时使用 reference。page size 需由实际部署配置确认。
- `kernels-hc` 的 `hc.mix@1` / `hc.combine@1` 默认使用纯 PyTorch reference。cloud 候选保持独立 opt-in 和已有 shape gate，本次未改变其数值路径。
- MTP 不新增私有 kernel 接口；verify/draft 继续复用模型层、executor 和 catalog 记录。历史三草稿校准、混合跳层及融合选词不是本包已移植功能，也不把历史约 11.22 ms 当作本轮结果。

## 验证边界

本地测试同时覆盖小尺寸边界和已核实的目标 shape：

1. 原生 MoE 与 reference 在空槽、inactive 行、重复路由和逐通道 scale 下逐元素一致，并核对 INT32 accumulator 调用；
2. 用扩展视图构造 512 专家、2560/640、top-k 10 的 decode/verify-like 多行输入，避免分配完整权重，同时核对原生/reference 输出及计数；
3. QSA q/k/v/index 的真实输出宽度、split/packed 一致性，以及 6144 输入 o_proj 向 split 的选择；
4. FP32 shared expert 被 W8A8 校验明确拒绝；非 BF16 和错误开关组合显式失败。

```sh
python -m pytest \
  tests/units/pkg/test_w8a8_native_baseline.py \
  tests/units/pkg/test_p71_device_candidate.py \
  tests/units/pkg/test_w8a8_worker.py -q
```

测试使用合成值和 fake `torch_npu` INT32 accumulator。目标机当前所有 die 均有现存占用，本轮未执行 NPU、未停止服务。后续仍需由 validation/integration 在协调后的资源上完成真实权重逐层对拍、零 offset 检查、solution 日志、BF16 KV、整模/MTP 精度及性能验证；上述测试没有 TPOT 或加速比结论。

## t22 的 opt-in P1 臂（默认不变）

t19 冻结的 P1 候选在包里以**显式 opt-in、默认仍走 t4 基线**的方式提供给 t16；它们没有真机证据，性能影响 unverified。

| 开关 | 默认 | 选中的 kernel id | 回退/报错 |
|---|---|---|---|
| `w8a8.grouped_experts` | false | `ascend.grouped_experts`（`grouped_gmm_experts`：设备侧 `npu_grouped_matmul`，`gmm_experts` 的 device plan） | `Solution.shapes={"width":[2560]}`：其他 width 由 catalog 选回 `ascend.native_experts`；非 INT8 权重/激活、缺 weight bank 直接 `ValueError`；opt-in 只允许与 `w8a8.p71_mode=auto|baseline` 同用，保证 native 是显式回退 |
| `qsa.packed_projections` | false（需 `qsa.w8a8_projections=true`） | `ascend.qsa_w8a8_packed`（`register_packed_projections`：q/k/v/index 一次宽 GEMM） | hidden=2560 选中 packed；其他 BF16 width（含 o_proj 6144）选回 `ascend.qsa_w8a8_split`；非 BF16 激活、非 INT8 权重/非 FP32 scale 直接 `ValueError` |

`grouped_gmm_experts` 在模型未传 `gate_up` 时把 gate/up 视图重建成一个 packed 视图（相邻切片不复制），否则复制一次；调用方已传 `gate_up` 时直接使用。其算术顺序与 `reference.w8a8_experts` 相同，测试要求逐元素全等（G0）。

回归测试见 `tests/units/pkg/test_kernels_w8a8_candidates.py`：默认选择与 t4 基线一致、显式开关才选中新臂、模拟 `torch_npu` 下逐元素全等、shape 回退的选中 id、非法 dtype 报错。模拟后端只证明契约与选择逻辑，不是真机证据；收益与延迟影响 unverified。



## Gate 3 测试登记（t31）

`deploy/pkg/verify.py` 的 `[verify].pytest` 条目是**相对已安装包根**解析的（workspace 的 `.rsinfer/packages/kernels-w8a8`），Gate 3 以仓库根为 cwd 运行 pytest。仓库测试不在包根下，因此本包在 `tests/units/pkg/` 放了四个极薄的 shim（路径与仓库测试同名），它们从 cwd 加载仓库里的真实测试模块并重新导出 `test_*` 函数；断言不复制，避免两份真源。Gate 3 的 `PYTHONPATH` 仍把 `core.*` 指向候选 workspace engine；三个模块级 shim 还把 `unit`/`qsa` 和 `SOURCES` 绑定到安装包副本，`test_w8a8_worker.py` 保留仓库子进程。这些是契约测试，不是已安装包或 NPU 测试；Gate 3 在 Windows 本机可独立通过，Gate 2 的 fastapi 缺失属环境性失败（见 `.runs/qwen38-w8a8-tpot13/kernel-prep/gate3-registration.json`）。t31 之前装配的 workspace 需要重新 install/update 才会复制 `tests/` shim；旧 workspace 会显式报 `declared verify test ... does not exist`，而不是静默跳过。


## QSA decode 批量 attention（t35）

`qsa.group_attention_batch@1` 是 decode 专用的批量变体：输入每请求 1 token 的 query、paired KV pool、每请求 ragged 的 selected-group 列表（`offsets` 前缀和 + 每请求 `token_counts`），实现 id `ascend.qsa_group_gather_batch`。它把每请求 gather 出的 K/V 拼成 `[n_req, 4*max_groups, 2, kv_heads, dim]` 并加 mask，一次 SDPA 覆盖全部请求；参考/回退 id 是 `reference.qsa_group_batch`（逐请求调用现有 `attend_groups`）。`attend_groups` 单行实现保持不变。

catalog 只在 shape 同时给出 `batch`（1..32）与 `max_groups`（1..4096）且 `page_size=128/dim=256/kv_heads=2/heads=24/bf16` 时选批量臂；缺失/超限时显式回退参考。内核把请求拆成 balanced native chunks：每 chunk 必须满足 padded K/V+mask ≤512MiB 且 padded+gathered+mask+fp32 SDPA scores ≤1GiB，拆批在分配前完成，不静默回退 per-request；32×2048 的边界计划是 [16,16]，32×4096 是 [11,11,10]。调用方传 host 侧 `offsets`/`token_counts`/`max_groups` 时热路径没有 device 标量读取；`validate_batch_inputs()` 是显式调试/接线检查，不在热路径调用。该变体在 `qsa.paired_kv=true` 的 NPU worker 上与单行定义一起注册；模型侧批量接线由 model-port-2 负责，本次未改 qwen4exp。


## QSA decode 批量 attention：分离 k/v 池（t36）

`qsa.group_attention_batch_split@1` 是 paired 批量变体的分离池版本，实现 id `ascend.qsa_group_gather_batch_split`，参考/回退 id `reference.qsa_group_batch_split`（逐请求调用新的单行 `attend_groups_split`）。`key_cache`/`value_cache` 接受 `(pages, page_size, kv_heads, dim)` 或 qwen4exp `kv.paged` 实际暴露的扁平 `(pages*page_size, kv_heads, dim)`；`page_map` 接受全 batch 共享的 1-D 逻辑页→物理页向量，或 `[n_req, pages]` 的逐请求矩阵（qwen4exp `req_to_token` 每行独立分配，必须用后者）。gather 顺序、4-token group、tail 截断、budget=0 与 mask 语义与 paired 版逐项对齐；index 池不进入 attention，selected groups 由调用方（qwen4exp indexer）先算好。

catalog 仅在 `page_size=128/dim=256/kv_heads=2/heads=24/bf16` 且给出 `batch`（1..32）、`max_groups`（1..4096）时选分离批量臂；缺失/超限/CPU 时显式回退 `reference.qsa_group_batch_split`。与 paired 版共用 512MiB padded / 1GiB peak 的 chunk 规划，32×2048 同样拆成 [16,16]；`offsets`/`token_counts`/`max_groups` 以 host 序列/整数传入时热路径无 device 标量读取。该定义在 NPU worker 上独立于 `qsa.paired_kv` 注册，qwen4exp 侧可直接按 definition 调用；Gate 3 新增 `test_qsa_group_batch_split.py` 的包内 shim。
