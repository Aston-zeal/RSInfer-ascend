# 精度对齐与逐层二分实战手册

精度对齐是新模型移植中最容易耗时的环节。目标不是“肉眼看着输出通顺”，而是**清晰区分“移植引入的 bug”与“算子合法的舍入/非确定性差异”**，确保二者界限分明。

---

## 一、动手前先对齐运行环境（省掉一半冤枉时间）

**第一原则：RSInfer 与基线（SGLang / vLLM）必须在完全一致的底层算子库版本上做精度对拍。**

- 常见踩坑：若 RSInfer 与基线分别运行在不同版本的 PyTorch / FlashInfer / Triton / DeepGEMM 下，仅仅因为底层算子版本差异就能耗费数小时追查莫须有的数值偏差。
- 核对清单（两边都打印并记录）：
  - `torch.__version__`、`torch.version.cuda`
  - `flashinfer.__version__`、`deep_gemm` / `triton` / `tilelang` 版本
  - GPU 型号与权重目录 SHA / 软链目标

---

## 二、从最小异构层集起跑，再热扩全层

不要一开始就反复冷启动完整数十层大模型去排查低级错误（加载 150+ GiB 权重一次就要几十秒到几分钟）：

1. **截取最小异构前缀层集**：查看目标模型的 `config.json` 与层排布周期，选出**刚好覆盖所有层类型和计算路径的最小前缀层数**（视模型周期而定，可能是 2 层、4 层或 8 层——例如既含线性注意力又含全注意力/稀疏注意力，既含 Dense FFN 又含 MoE 层）。
   - `./deploy/bin/rsinfer serve <model> --workspace ./ws --layers N` 支持直接截断前 `N` 层启动，基线 SGLang/vLLM 也可用相同的裁剪 `config.json`（只改 `num_hidden_layers`）对照。
2. **用热更新迭代修复**：引擎起来后，优先在 `--mode copy` 工作区修改并通过 `./deploy/bin/rsinfer control apply --source ./ws` 热生效代码修改，而不是每次停掉重起。
3. **验证后再扩全层**：最小层集逐层对拍通过后，再切到完整层数做整模型端到端对拍。

---

## 三、在跑着的引擎里做逐层二分（热探针打法）

遵循 `AGENTS.md`「在引擎里做检查」规范，不要另起一套脱离 worker 栈的脚本瞎猜：

1. **隔离工作区插探针**：把已装好的工作区复制一份隔离副本（如 `cp -rL ./ws /tmp/<m>-probe`），在目标 layer/kernel 中加入带 `# PROBE` 标记的临时检查（保存中间张量、或同输入旁路调用参照算子），通过 `control apply --source /tmp/<m>-probe` 热加载，发一次确定性请求，读取 worker 日志/dump 后切回干净工作区 `./ws` 再 `control apply`。
   - 裸核里的 `tests/scenarios/test_no_temporary_checks.py` 会阻止 `# PROBE` 残留进正式代码。
   - 也可以在模型包的 `tests/` 目录中编写可复用的 GPU 对拍脚本（参考 `rsinfer-packages` 中 `packages/models/qwen38/tests/` 和 `packages/models/ds1017/tests/` 的组织方式）。
2. **固定变量做二分**：
   - 先测 **Prefill-only（单步）**：给定完全相同的 `input_ids`，比对第 0 层到最后一层每一层的 `attn_out`、`ffn_out`、`residual`、最终 `logits`；
   - 再测 **Decode Step 1（紧接 Prefill 后的第一步）**：如果 Prefill 逐字节一致但 Decode 第一步分叉，99% 是 **Prefill 写出的 KV/SSM/Conv 状态与 Decode 读回的格式、dtype 或页表索引不一致**；
   - 最后测 **长输入（超过稀疏选择 / 分块 prefill / 滑窗阈值）** 与 **多轮 Prefix Cache 复用**。
3. **区分“公式/路径错误”与“并行非确定性”**：
   - 某些 GPU 并行算子（例如并行 Top-K 稀疏索引）在同一引擎连跑两次也会出现“入选集合 100% 相同，但返回顺序不同”，而不同顺序喂进后续 BF16/FP8 Attention 会带来 1-ULP 累加顺序差（在长序列上可能引起数千个 BF16 元素末位变化）。
   - **正确验收姿势**：验证移植正确性时，先在探针里**固定相同的索引顺序（与相同 `lm_head` 投影行数）**确认能对齐到逐位/容差内，再恢复正常自由生成检验 top-1 / top-5 重合率与 logprob 差。

---

## 四、高频数值陷阱清单（来自真实踩坑）

每移植一个新模型，下面这几项建议逐条核对：

| 类别 | 真实踩过的坑 | 怎么提前防住 |
|---|---|---|
| **循环/线性注意力状态 dtype** | 上游把线性注意力状态存成 **FP32**，初版错存为 BF16 → Prefill 完全一致，Decode 第 1 步立刻漂移 | 检查上游 `MambaPool` / `ssm_dtype` / `conv_dtype` 真实配置，在 `recipe.py` 和 `states()` 中显式锁死 |
| **路由/门控累加精度** | MoE Router GEMM 初版先把输入和权重升 FP32 再乘，而上游是 **BF16 GEMM + FP32 累加**，导致长序列路由分叉 | 逐个核对 Router、Compressor、Norm 等小矩阵的输入 dtype 与累加 dtype |
| **隐藏的配置条件分支** | 线性注意力 decode 在配置了 gate 下界时，上游自动切到另一条安全 Triton 分支；短 Prefill 与 Decode 走不同注意力实现（BF16 dense vs FP8 absorbed MLA） | 在上游运行态打印实际进入的分支与 kernel 名，不要只读最显眼的默认分支 |
| **量化 Scale 排布与舍入点** | FP8/FP4 block scale 的 swizzle/pad 格式、SwiGLU 后中间截断/舍入时机不同 | 优先复用上游权重重排与 scale 打包逻辑；在 `kernels.<m>` 中为每个 definition 明确区分 `EXACT` / `TIGHT` / `LOOSE` / `CHAINED` 容差 |
| **长序列分块 0 行输出** | 长上下文分块 Prefill 时，中间 chunk 只写 KV/状态不采样，`logits` 输入为 0 行；模型若对 0 行调用 GPU RMSNorm 会直接崩溃 | CPU 单测与 GPU 对拍必须覆盖“中间 chunk 无采样行”的空输出分支 |
| **Prefix Cache 状态槽配额** | 开启 `alloc.radix_cache=true` 后，混合模型调度器按 `StateDecl.slots_per_request`（默认 5 槽）预留每并发请求的循环状态；若总槽位不足，开启缓存后可接并发直接归零 | 必做 `radix_cache=true` 冒烟：确认并发容量 > 0，且第二轮对话实际 `prefill` token 数按预期减少、输出正确 |
| **Tokenizer / BOS / Chat 模板** | 参照引擎是否自动加 `add_bos_token`、chat template 参数是否一致，会影响首 token 位置与整个序列 | 精度对拍优先直接喂**预分词后的相同 `token_ids`**，排除 tokenizer 包装差异后再测 `/v1/chat/completions` |
