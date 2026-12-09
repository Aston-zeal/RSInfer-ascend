# `<Model Name>` RSInfer 迁移与追平基线交接文档模板

> 交付 Stage 5 时，把本模板实例化为模型包内的 `HANDOFF.md`（或归档到 `doc/evaluations/<YYYY-MM-DD>-<model>-handoff.md`；若同时记录了热改开发过程，另写 `doc/rsi/<YYYY-MM-DD>-<model>-on-a-live-engine.md`）。

---

## 1. 环境与基线版本

- **硬件**：GPU 型号 / 显存 / 节点环境
- **RSInfer 核心与包版本**：core `<branch>@<sha>`，模型包 `<pkg>@<version>`
- **上游参照（SGLang / vLLM）**：版本 / Commit / 运行环境路径
- **核心底层库版本**：PyTorch `<ver>`、CUDA `<ver>`、FlashInfer `<ver>`、DeepGEMM / Triton `<ver>`
- **模型权重路径**：`<path>`（含格式：BF16 / FP8 / FP4）

## 2. 包与单元地图及架构边界

| 层次 | 包名 / 单元 ID | 职责与复用说明 |
|---|---|---|
| 模型装配 | `<m>` (`models.<m>`) + `recipe.py` | |
| 批处理层 | `layers.<m>` 或复用 `layers-std` | |
| Kernel 定义与参照 | `kernels-<m>` (`kernels.<m>`) | |
| 生产 Kernel 后端 | `kernels-<m>-sglang` / `kernels-<m>-cuda` | |
| 复用的已有包 | `layers-common`、`state-kv-paged`、`kernels-triton` 等 | |

- `core.plan:` 启动日志摘录（确认无黑盒 eager、确认各 bucket 录图状态）。

## 3. 一键复现命令

### 3.1 装配工作区与启动 RSInfer（含关键参数说明）
```bash
# pkg install + serve 完整冷启动命令（含 --workspace、--mem-fraction、--cuda-graph、--graph-buckets、投机参数等）
```

### 3.2 热更新与导出命令
```bash
# 日常 control check / control apply --source ./ws 与 pkg export 示例
```

### 3.3 启动冻结基线（SGLang / vLLM）
```bash
# 同硬件、同配置的基线启动命令
```

## 4. 精度与功能验收

- **对拍脚本**：`<model-pkg>/tests/<m>_accuracy.py`（附运行命令）
- **结果摘要**：
  - 短输入（中/英/代码/算术）：top-1 一致率、平均绝对 logprob 差
  - 长输入（触发稀疏 / 分块阈值）：固定索引顺序 logits 对齐情况 + 自由生成重合率
  - 多轮 `alloc.radix_cache=true` 冒烟：命中 token 数与输出正确性
- **门禁与测试验证（Linux）**：
  - `rsinfer pkg verify -w ./ws --pyright --pytest`：Gate 0–3 全绿
  - （如涉及裸核改动）`uv run pyright`：`0 errors, 0 warnings`；`uv run pytest -n 8`：`X passed`

## 5. 双边性能对比（真实语料）

- **负载说明**：真实语料来源（如开源代码库拼接）、预分词 token 序列路径、上下文长度、采样与投机超参。

### 5.1 Decode 对比
| 并发 `D` | 基线 (`tok/s` / `tok/s/u`) | RSInfer (`tok/s` / `tok/s/u`) | RSInfer / 基线 | 基线 `step_ms` (`acc`) | RSInfer `step_ms` (`acc`) |
|---:|---:|---:|---:|---:|---:|
| 4 | | | | | |
| 8 | | | | | |
| 16 | | | | | |
| 32 | | | | | |
| 64 | | | | | |

### 5.2 Prefill 对比
| New Tokens `B` | 基线 (`tok/s` / `ms`) | RSInfer (`tok/s` / `ms`) | RSInfer / 基线 |
|---:|---:|---:|---:|
| 4,096 | | | |
| 8,192 | | | |
| 16,384 | | | |
| 32,768 | | | |
| 65,536 | | | |

- **显存对比**：相同 `--mem-fraction` 下权重、状态池、Graph 与剩余 KV tokens 对比。

## 6. RSI 热改过程记录与已知问题

- 本次迁移中热变更次数、冷启动次数及原因；
- 遇到的框架更新机制问题及对应 `doc/framework-bugs/` 链接（若无则写“无”）。

## 7. 下一阶段 RSI「超越基线」优化候选（基于最新 Profile）

按当前最新 `torch.profiler` 占比列出高价值优化方向，供下一棒直接开启 RSI 迭代：
1. `[模块/算子]`：当前占比 `X%`（`Y ms`），瓶颈原因与候选优化方向；
2. ...
