# 上游 SGLang / vLLM 代码搬运与复用决策树

新模型开源后，SGLang 或 vLLM 往往已经有了可跑通且数值正确的参考实现。移植时的黄金原则是：**该复用的复用、该搬运的搬运、该裁剪的裁剪，严禁在“自己重写一套”和“整包无脑复制万行死代码”两个极端之间反复横跳。**

---

## 一、三步决策树（Stage 0 组件映射表按此填写）

对目标模型 `forward` 里的每一个计算块 / 算子，按顺序回答三个问题：

```text
1. 现有官方包（rsinfer-packages）中是否已经提供了等价语义与精度的实现？
   ├─ 是 → 在 package.toml 的 [requires] / [recommends] 中直接复用
   │       （如 layers-common、layers-std、state-kv-paged、state-gdn-slots、
   │       kernels-triton、kernels-flashinfer、kernels-cuda）
   └─ 否 → 进入第 2 步

2. 上游（SGLang / vLLM）是否直接调用已安装的底层 wheel（FlashInfer / DeepGEMM / TileLang / PyTorch）？
   ├─ 是 → 只搬运薄封装 + 参数/布局适配代码到 kernels-<m>-sglang（或 -vllm），
   │       在 package.toml [compat].python_packages 中声明所需运行库，
   │       绝不自己重写公式，也绝不 import sglang / vllm
   └─ 否（上游自带自定义 Triton / CuTe / C++ / CUDA 源码）→ 进入第 3 步

3. 上游源码中，当前模型 + 当前目标硬件实际命中的文件是哪些？
   ├─ 纯 Python / Triton / CuTe → 仅复制实际命中的文件，剥离 sglang/vllm 内部 import，
   │                              放到 kernels-<m>-sglang（或 -vllm），文件头标明出处与 # type: ignore
   └─ C++ / CUDA / TVM-FFI → 先判断是否已有等价 Triton/FlashInfer 且性能相当：
                             • 有且性能达标 → 不搬 C++ 源码，省去编译与维护负担
                             • 确属性能/精度必需 → 只抽最小必要源码放入 kernels-<m>-cuda，
                               删掉其他模型/ROCm/未调用量化分支，并配置 [unit] build
```

---

## 二、现有可复用官方包盘点（动手前先查表）

在新建任何包或搬运文件前，先核对官方包仓库（`open-agent-infra/rsinfer-packages`）中以下已有包能否直接复用：

| 能力 | 官方包名 / 单元 ID | 复用要点 |
|---|---|---|
| Embedding / Sampler / 后端选择库 | `layers-common`（`layers.embedding`、`layers.sampler`、`layers.solutions`） | 几乎所有文本模型直接复用；`layers.solutions.Kernels` 自动处理 `prefill`/`decode`/`graph` 三表解析、`shared` 共享定义、`outside` 图外调用与 `catalog.version` 重载刷新 |
| 标准层（Attention / GDN / Linear / Norm / RoPE / Activation） | `layers-std`（`layers.attn`、`layers.gdn`、`layers.linear`、`layers.norm`、`layers.rope`、`layers.activation`） | 标准 Dense/MoE + GQA/GDN 架构可直接复用 |
| Paged KV Cache | `state-kv-paged`（`state.kv_paged`） | 支持每层自定义张量名与字节排布，且支持 `ratio > 1`（一页存 `page_size / ratio` 条压缩记录） |
| 线性注意力 / Mamba 状态槽 | `state-gdn-slots`（`state.gdn_slots`） | 支持按 `ssm_dtype` / `conv_dtype` 独立配置（例如需要 FP32 状态保持精度的线性注意力）与 Radix Cache `extra_buffer` 快照 |
| 滑动窗口 / 压缩环状态槽 | `state-swa-slots`（`state.swa_slots`） | 每请求一槽，适合 SWA 窗口环、未满压缩组、n-gram 回看 |
| Triton 通用算子 | `kernels-triton`（`kernels.triton`） | 已有 GDN/线性注意力 prefill conv/gating/chunk、decode 投影解包+conv/packed decode、gated RMSNorm、QK norm+RoPE+gate 融合、KV indices 拼接 |
| FlashInfer 通用算子 | `kernels-flashinfer`（`kernels.flashinfer`） | 已有 paged prefill/decode wrapper、RMSNorm、SiLU·mul |
| C++/CUDA KV 写入 | `kernels-cuda`（`kernels.cuda`） | 示范了最小 C++/CUDA 单元写法（`kv_store_cu.py` ~220 行、零额外头库、源码放字符串以便 `core.deps` 追踪变更、`[unit] build` 提前编译） |
| 通用纯 PyTorch 参照 | `kernels-reference`（`kernels.reference`） | CPU/GPU 通用参照实现，支持无 GPU 环境的 Gate 3 验证 |

---

## 三、反面教材：为什么要坚决裁剪上游 C++/CUDA 死代码

在混合架构模型的早期移植实践中，曾出现过直接将上游 `kernels/jit/` 下 7 个 TVM-FFI kernel 连带整套 `include/` 头文件原样复制进模型包的情况，导致原生源码膨胀到 **25 个文件 / 8,900+ 行**。事后逐项审计发现其中绝大部分完全不必要：

- 公共头文件包（11 文件，**2,800+ 行**）：纯连带依赖，只要保留任何一个上游 `.cuh` 就被迫全套引入；对比 `kernels-cuda` 自有 `kv_store_cu.py` 仅 ~220 行零依赖。
- 重复的变换实现（5 文件，**1,000+ 行**）：同目录已有 ~20 行 Triton 实现，完全冗余。
- 泛化量化/激活组合核（2 文件，**700+ 行**）：85% 是未调用的量化死代码，当前模型只命中极简单的 clamped SwiGLU。
- 多架构合一的 Top-K / 索引核（3 文件，**2,800+ 行**）：混入整套其他模型的路径分支与 ROCm 分支代码。

**裁剪原则**：
1. 搬运前用 `grep` / 运行态追踪（在 SGLang/vLLM 跑一次真实 prefill + decode 并记录实际命中的 kernel 入口）确认**到底调用了哪些函数**，只搬活代码。
2. 确认无 `import sglang` / `import vllm`：用独立测试脚本在 `sys.meta_path` 中屏蔽 `sglang` / `vllm`（或在未安装它们的虚拟环境）验证导入、编译与前向。
3. **出处与许可证规范**：搬运的文件头注明上游仓库与 commit SHA，对应包目录放一份 `LICENSE.sglang` 或 `LICENSE.vllm`（参考 `rsinfer-packages` 中各包的 `LICENSE.sglang` 做法），第三方搬运的 Triton 文件首行可加 `# type: ignore` 避免污染严格 `pyright`。

---

## 四、SGLang 与 vLLM 常见模块的 RSInfer 映射速查

| 上游概念 | SGLang 常见位置 | vLLM 常见位置 | 对应到 RSInfer 包内位置 |
|---|---|---|---|
| 模型类 & 权重映射 | `sglang/srt/models/<m>.py` (`load_weights`) | `vllm/model_executor/models/<m>.py` (`load_weights`) | `<model-pkg>/units/models/<m>/unit.py` + `<m>_config.py`（只留声明、切分与布局置换，不含算子实现） |
| 量化权重布局 / Scale 打包 | `sglang/srt/layers/quantization/*` | `vllm/model_executor/layers/quantization/*` | 格式转换放 `<kernel-pkg>/units/kernels/<m>_formats.py`；GEMM/MoE 调法放 `kernels.<m>_sglang`（或 `_vllm`） |
| Attention / SSM Backend & Metadata | `sglang/srt/layers/attention/*`（`ForwardBatch`、`init_forward_metadata`） | `vllm/v1/attention/backends/*`（`CommonAttentionMetadata`、`build`） | `<model-pkg>/units/layers/<m>/unit.py` 的 `prepare()`（构造 batched/graph 元数据并调 `Kernels`） |
| KV / 状态池 | `MHATokenToKVPool` / `MambaPool` | `KVCacheManager` / `MambaState` | 优先复用 `state-kv-paged` / `state-gdn-slots` / `state-swa-slots` |
| CUDA Graph 捕获与重放 | `CudaGraphRunner` / `base_runner.py` | `CUDAGraphWrapper` / `gpu_model_runner.py` | 由裸核 `core.plan` + `executors.pytorch` 托管；layer/kernel 只需提供固定容量 buffer 与 `capturable` solution |
| 自定义 Triton / CUDA / JIT 算子 | `sglang/srt/layers/...`、`sglang/kernels/` | `vllm/_custom_ops.py`、`vllm/model_executor/layers/fused_moe/`、`csrc/` | 优先复用 `kernels-triton` / `kernels-flashinfer`；新增的进独立包 `kernels-<m>-sglang`（或 `-vllm`）与 `kernels-<m>-cuda` |
| 投机解码（MTP / EAGLE / 自定义） | `EAGLEWorkerV2` / `eagle_utils.py` | `vllm/v1/spec_decode/eagle.py` | 链式 EAGLE 复用裸核 `executors.pytorch/spec.py`（见 [doc/specs/mtp.md](../../../../doc/specs/mtp.md)）；非链式或融合草稿 Graph 通过 `model.spec_plugin`（`SpecPlugin`）在模型包内实现 |
