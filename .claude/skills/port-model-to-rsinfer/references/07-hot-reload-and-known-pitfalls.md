# 热改开发技巧与已知坑点索引

在 RSInfer 上迁移模型，默认应**在 `--mode copy` 工作区起引擎并用 `control apply --source ./ws` 热改**（见 [RSInfer 目录地图与热改开发](../../rsinfer/SKILL.md) 与 [RSInfer 包管理指南](../../rsinfer-packages/SKILL.md)），同时避开已经踩过的环境与框架边界坑。

---

## 一、热改开发实用技巧

1. **区分哪些能热改、哪些必须冷启动**：
   - **可热改**：`<ws>/engine/` 下的 `models/<m>`、`layers/<m>`、`kernels/<m>*`（含带 `[unit] build` 的 CUDA 单元）、`executors/pytorch`、`core.plan`、`policies/*`，以及 `live` 配置键。
   - **必须重启引擎**：修改 `engine/framework.toml` 里的框架本体模块（`apply` 会直接以 `escalate.restart_engine` 拒绝）、更改多卡并行 `comm.size`、更改 `binding = "startup"` 的底层状态容量/传输配置。
2. **先 `check` / `apply --dry-run` 再 `apply`**：
   - 检查 `core.deps` 给出的变更计划，确认只重载了预期的单元，没有意外触发整池重建或误碰框架文件。
3. **带 `[unit] build` 的 CUDA 单元热改**：
   - 把 C++/CUDA 源码放进 Python 模块（或确保 `core.deps` 可追踪），在 `unit.toml` 配 `build = "kernels.<m>_cuda.ops:build"`，变更准备阶段会另起进程编译，不阻塞正在服务的引擎。
   - 注意：若某次变更触发重新编译或重新 autotune，耗时较长，可适当留意 `--timeout` 设置，避免误判卡死。
4. **改完后用 `pkg export` 回写源码包**：
   - 在 `./ws/engine/` 中完成热改迭代后，使用 `./deploy/bin/rsinfer pkg status -w ./ws` 查看改动并用 `pkg export <pkg> -w ./ws -o ./out/<pkg>` 导出干净的源码包目录；不要直接发布 `<ws>/.rsinfer/packages/<pkg>/`（那里只是安装期快照）。
5. **发现更新机制本身的 bug 必须建档**：
   - 按 `AGENTS.md` 规范，把最小复现步骤、现象、绕过方式（如退回冷启动）写进 [doc/framework-bugs/](../../../../doc/framework-bugs/README.md)，不要在模型移植 PR 里顺手改框架本体。

---

## 二、已知框架边界坑（移植中容易撞到）

仓库 [doc/framework-bugs/](../../../../doc/framework-bugs/) 已记录了多个真实边界问题，移植新模型时重点防范以下几类：

| 类别 | 现象与根因 | 应对与参考记录 |
|---|---|---|
| **权重 / 状态 dtype 变更 OOM 与回滚** | 在显存贴上限时热改状态 dtype 或 `model.dtype`，重建池子时新旧并存 OOM，且 rollback 可能失败 | 调整大状态 dtype 或接近满显存调整池大小时，先做 `sleep` 或直接冷启动；见 [2026-11-10-gdn-ssm-dtype-rebuild-oom.md](../../../../doc/framework-bugs/2026-11-10-gdn-ssm-dtype-rebuild-oom.md)、[2026-11-13-a-weight-dtype-change-runs-out-of-memory-and-its-rollback-is-unconfirmed.md](../../../../doc/framework-bugs/2026-11-13-a-weight-dtype-change-runs-out-of-memory-and-its-rollback-is-unconfirmed.md) |
| **原生 CUDA 扩展哈希变化触发 sticky CUDA 错误** | 热更新改动/删除头文件导致原生扩展加载到不兼容构建，重载期触发设备异常后 CUDA 上下文进入 sticky error，rollback 无法确认 | 遇到 CUDA sticky error 导致 worker 不可恢复时，先记录到 `doc/framework-bugs/`，再干净重启引擎进程 |
| **投机解码 rollback 残留草稿权重或 workspace** | 变更失败回滚时，新声明的草稿权重或外部缓冲区若未登记清理逻辑，可能残留在显存中 | 在加载阶段务必用 `ctx.effect` 登记所有额外分配的 workspace/buffer；遇到显存未释放先 `introspect` + 重启 |
| **长 GIL 持有被误判为失联** | 单元加载期若有长时间持 GIL 的纯 CPU 同步操作，心跳可能超时 | 耗时编译放进 `[unit] build` 独立进程，见 [2026-11-10-a-long-gil-hold-looks-like-a-dead-peer.md](../../../../doc/framework-bugs/2026-11-10-a-long-gil-hold-looks-like-a-dead-peer.md) |
| **多 rank 部分失败挂起 rollback collective** | 多卡 EP 某个 rank 重载失败时，其他 rank 可能在 collective 上互等至 `comm.timeout_s` | 见 [2026-11-16-partial-rank-reload-failure-hangs-rollback-collectives.md](../../../../doc/framework-bugs/2026-11-16-partial-rank-reload-failure-hangs-rollback-collectives.md)；多卡融合 MoE 异常退出后若 `apply` 返回 `change.recovery_required` 需重启整组 |

---

## 三、常见环境与测试避坑

1. **高危必查 — 严防 `plan.cuda_graph = auto` 静默回退 eager（已多次踩坑）**：
   - `auto` 模式下，只要触发**图显存超过 `plan.graph_memory_bytes` 默认 `1 GiB`**（典型如 64 层 `Qwen3.8` 开 MTP 录 12 桶 `verify+draft` 图需 `~1.12 GiB`，需传 `--graph-memory-bytes 2147483648`）、命中 `capturable=False` 算子、并发超出 `plan.graph_buckets` 或热改后图过期（`StaleGraph`），引擎都会**不报错并静默退回 eager**。
   - **习惯动作**：每次 `serve` 盯紧 stderr 的 `CUDA Graph: captured ...` 行，每次 `control apply` 后查 `<run>/host-a/snapshots/.run/worker-*/log` **最后一条** `core.plan:` JSON（确认 `cuda_graph.buckets` 非空且 `reason == ""`）；做性能验证或确认录图生效时直接用 `--cuda-graph required`（注意 `--graph-buckets` 必须覆盖 `--max-rows`）。
2. **不要在 macOS 上跑全量测试**：
   - `ipc/test_streams.py::test_slow_consumer_blocks_the_producer[tcp]` 在 macOS 上偶发失败，且重型框架/IPC 并发测试容易超时遗留子进程；提交前全量 `uv run pyright`、`uv run pytest -n 8` 与 `rsinfer pkg verify --pyright --pytest` 务必在 **Linux** 上跑。
3. **多引擎同机限制 OpenMP 线程数**：
   - 在高核数物理机上同时起多个引擎（或测试进程）时，设置 `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`（CI 中设为 `1`），防止数百上千个 OpenMP 线程在 CUDA Graph 准备期互相拖死。
4. **测试隔离注意第三方原生库**：
   - FlashInfer 原生扩展在同一进程内不能反复清除重 import，CuTe DSL 子模块被清理后再次 import 可能触发编译异常；编写 GPU 测试时需保留其模块缓存。
5. **不要留下 `# PROBE` 临时代码**：
   - `tests/scenarios/test_no_temporary_checks.py` 会扫描 `engine/`，提交前务必移除所有临时探针与调试 dump。
6. **`rsinfer checkpoint` 不会提醒缺失 tokenizer**：
   - `rsinfer checkpoint --config <目录>` 只在源目录已有 tokenizer 文件时才会拷贝它们；若源目录仅含 `config.json`，`serve` 时记得额外传 `--tokenizer <与词表匹配的 tokenizer 目录>`。
7. **共享机器礼仪**：
   - 清理进程前先用 `ps` / `nvidia-smi` 看清 GPU 和端口占用，只停止自己启动的引擎与临时进程，绝不误杀他人的常驻服务。
