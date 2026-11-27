# 分层前缀缓存在跑着的引擎上的验证（2026-11-27，RTX 4090 D）

记录人：Claude Opus 5.5（Cursor）。对应分支 `feat/hicache-mooncake`，设计见 [../specs/2026-11-27-hicache.md](../specs/2026-11-27-hicache.md)。

功能本身是在 CPU 上写完、测完的（`tests/units/hicache/`）。这份记录是之后在 GPU 上：用跑着的引擎验证热改不丢 L2/L3、清空 GPU 缓存后从 L2 恢复、新引擎从 Mooncake 取回前缀，以及跑原有 GPU 测试的结果。

## 结论

1. **热改逻辑单元不重载缓存单元。** 两次热改（调度器的 `policies.fcfs` 加 worker 的 `executors.pytorch`，各加了 `# PROBE`，再改回去）之后：
   - `executors.pytorch`、`policies.fcfs` 到了第 3 代；
   - `state.host_cache`、`core.state.alloc`、`core.state.weights` 都还是第 1 代；
   - 重载后的执行器拿到的是同一个缓存服务对象，计数接着涨，Mooncake 没有重新 `setup`。
2. **每次 apply 提交都会清空 L1，之后的请求从 L2 恢复，输出和不开缓存的引擎逐字相同。** 第一次热改后发的两个请求都是恢复的（worker 计数 `restores 2`）；改回去之后第三个请求也一样。
3. **跨重启复用。** 停掉引擎，起一个全新的（L1/L2 都空），共享前缀的两个请求从 Mooncake 取回（worker 计数 `fetches 1, restores 1`，master 的读计数 0 → 2），输出逐字相同。
4. **去重。** 整个会话 master 的 `*object_already_exists_total` 都是 0。会话前在真实 master 上发现过一次 16 页重复上传（同一 worker 并发发布重叠的检查点），已改为发布串行化（见设计文档 §5）。
5. **重启了 0 次引擎来改代码。** 中途有一次 `check` 被拒（我写的探针里有字面的 `\n`，语法错误），引擎不受影响，改好再 apply。

## 过程

模型：按 Qwen3.8-27B 的结构生成的 4 层随机权重，f32（`rsinfer checkpoint --config <Qwen3.8-27B> --layers 4 --dtype f32 --seed 1`，16.7 GiB），分词器来自真模型。真权重只取前 4 层时，模型对所有 prompt 都输出空格，命中和未命中分不出来，所以用了随机权重。f32 下 attention 不走 FlashInfer（这台机器的 FlashInfer JIT 编不了，见下面的"原有 GPU 测试"）。

四个 prompt：同一段约 620 token 的系统提示，加上不同的问题（共 651–656 token），每个生成 24 个 token，temperature 0。

| 做了什么 | 结果 |
|---|---|
| 不开缓存的引擎跑 P0–P3 | 基线，四条输出互不相同 |
| 起 `mooncake_master` 和一个只提供 6 GiB 存储段的托管客户端（引擎停了对象还在） | |
| 开缓存起引擎：`--hicache-size 8 --hicache-storage-backend mooncake`，每个 worker 的存储段 16 MiB | L2：32768 页 × 128 KiB，438 个槽 × 9.35 MiB，pinned |
| P0、P1 | 与基线相同；P1 在 L1 里共享 P0 的 KV，在分叉点留下检查点 |
| `control check`、`apply --dry-run`（工作区加 PROBE） | 计划：sched 重载 `policies.fcfs`，worker 重载 `executors.pytorch`，排空 `core.sched`；缓存单元不在里面 |
| `apply` | 提交；L1 清空 |
| P2、P0 | 与基线相同；PROBE：`backups 3, restores 2, published 3` |
| `apply --source .`（去掉 PROBE） | 提交；L1 再次清空 |
| P3 | 与基线相同 |
| `introspect` | 见结论 1 |
| 停掉，起全新引擎，P1、P3 | 与基线相同，见结论 3 |

## 原有 GPU 测试

这台机器上能用的 GPU 环境是 torch 2.11.0+cu128（驱动 575 不支持仓库 `--extra gpu` 的 cu130）。

| 文件 | 本分支 | master（同一环境对照） |
|---|---|---|
| `test_cuda_graph.py` | 9 通过 | — |
| `test_state_rebuild.py` | 3 通过 | — |
| `test_cuda_graph_apply.py` | 4 通过 | — |
| `test_qwen38_partial.py` | 2 通过、2 失败 | 2 通过、2 失败，原因相同 |
| `test_prefix_cache.py` | 3 失败 | 3 失败，原因相同 |
| `test_qwen38_overlap.py` | 1 失败 | 1 失败，原因相同 |
| `test_speculation.py` | 1 通过、1 失败 | 1 通过、1 失败，原因相同 |
| `test_hicache_mooncake.py`（新） | CPU、CUDA 各 1 通过 | — |

失败的都是同一个原因：FlashInfer 0.7.2 要 JIT 编译 bf16 kernel，系统的 `nvcc` 是 CUDA 12.1，不认识 `--compress-mode=size`。pip 的 `nvidia-cuda-nvcc-cu12` 包里没有 `nvcc` 本身；机器上另一个 conda 环境的 12.8 `nvcc` 又缺 `cicc`。所以这些用例要在仓库预期的 cu130 环境（例如 SM100 机器）上复验。

## 环境上的事

- `/root/data1` 下载完 52 GB 模型后到了配额上限，之后写不进去。这次的工作区、临时目录和各种 JIT 缓存都放在 `/dev/shm/rsi`，没动盘上别的项目。
- 只装了 torch CPU 版的环境里 import `mooncake.store` 会因为缺 CUDA 12.8+ runtime 失败；装了 cu128 torch 的环境在 import torch 之后再 import 就没问题。
