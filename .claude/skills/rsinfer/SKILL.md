---
name: rsinfer
description: Working in the RSInfer repository - where each component, unit, test and document lives (the directory map), and how to develop on a running engine by hot-applying changes (check, apply --dry-run, apply, --wait-empty, --force), what a normal refusal looks like, how to swap weights on a running engine (weights.path, model.dtype), what to do when a rollback fails and status shows stale units (introspect, restart), and how to report a bug of the update mechanism in doc/framework-bugs/. Use before changing code, tests or docs in this repository, or when starting, changing or debugging a running engine.
---

# RSInfer：目录地图与热改开发

规矩在 [AGENTS.md](../../../AGENTS.md)；这里是东西在哪，以及怎么在跑着的引擎上改东西。本文件的目录地图要和代码保持一致（AGENTS.md「文档是开发笔记」）。

## 目录地图

需要把真实算子交给 AKA 研究或接回已验收候选时，见[用 AKA 优化服务路径](../optimize-kernels-with-aka/SKILL.md)。

### 顶层

| 路径 | 内容 |
|---|---|
| `engine/` | 裸核心引擎源码树（微内核框架本体 + 控制面/调度/前端/通用执行器与存储骨架；具体模型、算子、层、策略与可选特性以独立包托管，通过 `rsinfer pkg install` 装配进 `<workspace>/engine/`） |
| `tests/` | 全部测试 |
| `doc/` | 设计文档、规格、评估记录 |
| `.github/workflows/ci.yml`、`.github/scripts/framework_changed.py` | CI：`uv sync --python 3.12 --extra cpu`、`uv run pyright`、`uv run pytest -n 8`。CI 里设 `OMP_NUM_THREADS=1`，避免多核机器上每个引擎进程的 torch 都按核数开线程导致并发测试互相拖超时。PR 每次 push 只跑一遍；push 只在 `master` 上触发。PR 和 push 没碰框架本体（`engine/framework.toml` 列出的模块）、`tests/framework/`、共用的测试设置、依赖和 `.github/` 时，跳过 `tests/framework/` |
| `pyproject.toml`、`uv.lock` | 依赖与 pytest / pyright 配置 |
| `third_party/` | `aka`（Atrex Kernel Agent SDK 子模块，详见 `optimize-kernels-with-aka` skill） |
| `.claude/skills/rsinfer/SKILL.md` | 本文件：目录地图与热改开发。Claude Code 按 skill 自动加载，其他 agent 照 AGENTS.md 的指引读它。用户同意为它新开 `.claude/` |
| `deploy/` | 部署与包管理工具，不属于 pytest，用户同意为它新开这个顶层目录。`bin/rsinfer`：便捷启动脚本；`rsinfer.py`：主命令行（`serve` / `status` / `stop` / `sleep` / `wake` / `control` / `chat` / `complete` / `checkpoint` / `pkg`）；`pkg/`：模块化包管理器（详见 [`rsinfer-packages` skill](../rsinfer-packages/SKILL.md)）；`models/hf.py`：各模型包 `recipe.py` 共用的 HF 配置读取与截层工具；说明见 `deploy/README.md`；在 pyright 的范围内 |

### `engine/`

不安装成包（`[tool.uv] package = false`），靠 `pythonpath = ["engine", "."]` 导入。导入名是 `core.*`、`unit.*`、`platforms.*`，**不是** `engine.*`。运行时进程从按身份物化的快照目录加载这棵树（`doc/specs/nodeagent.md` §3）。

| 路径 | 内容 | 规格 |
|---|---|---|
| `engine/framework.toml` | 哪些模块属于框架本体；改它们只能重启引擎，不能热重载 | `doc/specs/README.md` |
| `engine/core/common/` | 标识、单元清单解析、消息信封、`Ok`/`Failed` 结果、可调参数 | `doc/specs/README.md` |
| `engine/core/context/` | 配置项、运行时 flag、资源、capture 依赖记录 | `context.md` |
| `engine/core/ipc/` | RPC、pubsub、step stream（同机共享内存环 / 跨机 TCP）、open records、宿主替单元持有的数据通道 `proc.streams@1`（`channels.py`） | `ipc.md` |
| `engine/core/nodeagent/` | 每台机器一个的节点代理（`python -m core.nodeagent`） | `nodeagent.md` |
| `engine/core/supervisor/` | 进程管家、拓扑、管家与节点代理之间的消息 | `supervisor.md` |
| `engine/core/change/` | 变更事务：协调者、参与者、事件日志、blob 存储、队列；`build.py` 是单元构建步骤跑在里面的那个进程 | `change.md` |
| `engine/core/control/` | 控制面进程（`python -m core.control serve`）、控制接口的消息和客户端（`python -m core.control.client`） | `control-plane.md` |
| `engine/unit/runtime/` | 单元运行时：加载 / 重载 / 撤销、`ProcessHost`、注册表、静态 import 图 | `unit-runtime.md` |
| `engine/platforms/` | 平台接口 `base.py`；CI 用的 `fake/`；真张量、只做 eager 的 `torch_eager/`（CPU 或进程自己的 CUDA 卡）；`cuda_graph/` 复用 torch 分配并提供进程 capture stream、warm-up、capture/replay/close。合法平台名 `PLATFORMS`（`__init__.py`），由拓扑角色的 `platform` 决定 | `platform.md`、`cuda-graph.md` |

控制面单元（单元，不属于框架本体，不在 `framework.toml` 里）：

| 路径 | 内容 | 规格 |
|---|---|---|
| `engine/core/identity/` | 系统身份 `core.identity` | `control-plane.md` §2 |
| `engine/core/manifest/` | 清单与静态检查 `core.manifest` | `control-plane.md` §3 |
| `engine/core/deps/` | 影响分析（动作计划、dry-run）`core.deps` | `control-plane.md` §4 |
| `engine/core/api/` | 控制接口 `core.api` | `control-plane.md` §5 |
| `engine/core/sourcetree.py` | 读源码树（清单、模块）的库，`core.manifest` 和 `core.deps` 共用；不是单元 | |
| `engine/core/contracts/` | 单元目录之外的共享接口库，避免 `manifest.cross_unit_import`；只放实际交接的数据和必要调用，不 import torch，不放内部算法和整对象镜像；修改原则见 AGENTS.md「约定」 | `stage2-contract.md` §3 |

调度宿主里的通用单元（来源、行为和已知缺口见 `engine/core/sched/README.md`）：

| 路径 | 内容 |
|---|---|
| `engine/core/sched/` | 调度器 `core.sched`（`proc.loop@1`）：两个决策点、在途步队列（深度 1，开 `sched.overlap` 为 2）、多 rank、调度域（`sched.domains`：各 rank 跑各自的请求、联合推进步循环）、出错不冻结（`loop.py`）；变更前排空（`drain.py`，`doc/specs/empty-apply.md`）。策略实现（`policy.order@1`、`policy.compose@1`）由独立策略包（如 `policy-fcfs`、`policy-prefill-first`）提供，接口在 `core/contracts/policy.py` |
| `engine/core/state/alloc/` | 联合账本 `core.state.alloc`（`ledger@1`，接口在 `core/contracts/ledger.py`）：默认是 `radix.py` 的前缀缓存，同时支持纯 paged KV 模型（无 slot kind）与通过 `StateDecl.{checkpoint_mode, checkpoint_align, slots_per_request}` 声明的任意 slot 状态（兼顾 0.1.0 的 `gdn.slots`/`swa.slots` 默认策略）；`alloc.radix_cache = false` 时为不带缓存的 `JointLedger`；支持可选 `ledger.tier@1`（`LedgerTierFactory`）或安装 `hicache` 包并设 `hicache.capacity_bytes > 0` 时启用 `hierarchy.py` 的 `HierarchicalLedger`（L2 主机内存与 L3 共享缓存） |

文本前端与请求表：`engine/frontend/http/`、`tokenizer/`、`detok/` 是前端的三个单元（`frontend.http` 也是变更时引擎的门：变更期间新请求回 503，`api.py` 的 `Gate`），`frontend/interfaces.py`（它们之间的本地接口）和 `transport.py`（前端的两条记录流）是它们共用的库；`engine/sched/reqs/` 是调度宿主里的请求表状态单元 `sched.reqs`。来源、行为和运行方法见 `engine/frontend/README.md`。

worker 里的通用运行骨架单元（位于核心仓库 `engine/`，`stage2-contract.md` §6）：

| 路径 | 内容 |
|---|---|
| `engine/core/kernels/` | kernel 目录 `core.kernels`（`kernels.catalog@1`）：登记 definition 和 solution，按 shape 和平台能力选，没有合适的就用参照实现；`select(capture=True)` 给从 graph 回放的步选可捕获的 solution |
| `engine/core/state/weights/` | `core.state.weights`（`state.weights@1`）：参数存储、safetensors 读取（支持可选 `SelectiveWeightLoader` 过滤与切片）、dummy 权重、`refit` |
| `engine/core/state/holder/` | `core.state.holder`（`state.holder@1`）：按设备内存预算统一规划各状态池容量（支持 `extra_item_bytes` 与 `fixed_items`），启动时定，阶段 2 不在线扩容 |
| `engine/worker/batch/` | 持久 batch `worker.batch`（按 `req_to_token` 管理已注册的 paged 状态与各 `slots.<kind>` 映射，纯 PyTorch 向量化页写入） |
| `engine/worker/comm/` | `worker.comm`（`comm.group@1`）：worker 在通信组里的位置（`torch.distributed`，默认 gloo，多卡并行时建卡上 nccl 组）。`comm.size = 1`（默认）时什么都不建；改组大小需重启引擎 |
| `engine/executors/pytorch/` | `executors.pytorch`（`executor@1`）：worker 唯一的 executor，在 `torch_eager` 和 `cuda_graph` 上共用；`spec.py` 提供内置链式投机解码并支持模型通过 `model.spec_plugin`（`SpecPlugin`）挂载自定义投机算法；`state.host_cache@1` 同时支持 `StoreAttachment` 与 0.1.0 `HostCache.attach_stores` |
| `engine/core/plan/` | `core.plan`（`plan@1`）：eager（bucket 0）与 decode/verify/draft/plugin CUDA Graph 录制和依赖守卫（`graph.py`），按 `CommitBackend`/`FetchBackend`/`SpecPlugin` 能力接口发现后端，不硬编码具体层服务名。单元加载时录制，`plan.cuda_graph` 为 `auto` / `off` / `required`；依赖变更由 `core.deps` 触发重载。启动时打印 `core.plan: {json}`（`deploy/rsinfer.py serve` 会自动将其格式化为人类可读摘要输出到 stderr） |
| `engine/core/worker/` | worker 循环 `core.worker`（`proc.loop@1`）：读计划、交给 `executor@1`、按顺序回 `Sampled` / `Resync` / `StepFailure` |

#### 模块化包提供的可插拔单元（安装进 `<workspace>/engine/`）

> 具体模型、硬件算子库、层、调度策略、模型状态池与可选特性均不在核心仓库 `engine/` 中，而是作为独立包托管于外部包仓库（官方公开仓库：[open-agent-infra/rsinfer-packages](https://github.com/open-agent-infra/rsinfer-packages)）。通过 `./deploy/bin/rsinfer pkg install <pkg> -w ./ws` 装配到 `<ws>/engine/`（加 `--mode copy` 可原地热改），并通过 `pkg export` / `pkg publish` 发布。完整用法见 [`.claude/skills/rsinfer-packages/SKILL.md`](../rsinfer-packages/SKILL.md)。

| 类别 | 官方包名 | 装入 `<ws>/engine/` 的主要单元与职责 |
|---|---|---|
| 模型（`model`） | `qwen38`、`ds1017` | `models.qwen38`（`model@1`，Qwen3.8 GDN+GQA 混合架构）、`models.ds1017` + `layers.ds1017`（DeepSeek-V4.1 压缩 KV + SWA + Engram + FP8/FP4 MoE）；各模型包自带 `recipe.py` 与独立验证测试 |
| 算子库（`kernel`） | `kernels-reference`、`kernels-torch-graph`、`kernels-triton`、`kernels-flashinfer`、`kernels-cuda`、`kernels-ds1017`、`kernels-tilelang`、`kernels-deepinfer` | 分别提供 `kernels.reference` / `kernels.torch_graph` / `kernels.triton` / `kernels.flashinfer` / `kernels.cuda`（含 `[unit] build` 异步编译）/ `kernels.ds1017`（含 `ds1017_formats.py`、`ds1017_compose.py`、`ds1017_ep.py`）/ `kernels.tilelang` / `kernels.deepinfer`（含 SM100 `mega.py` 融合算子与 `tilelang_ops/`） |
| 层（`layer`） | `layers-common`、`layers-std` | `layers.embedding`、`layers.sampler`；`layers.linear`、`layers.norm`、`layers.rope`、`layers.activation`、`layers.attn`、`layers.gdn` |
| 状态（`state`） | `state-kv-paged`、`state-gdn-slots`、`state-swa-slots`、`state-expert-placement` | `state.kv_paged`、`state.gdn_slots`、`state.swa_slots`、`state.expert_placement`（EPLB 专家槽位与搬运机制） |
| 策略（`policy`） | `policy-fcfs`、`policy-prefill-first`、`policy-eplb` | `policies.fcfs`（`policy.order@1`）、`policies.prefill_first`（`policy.compose@1`）、`policies.eplb`（`policy.rebalance@1`） |
| 特性（`feature`） | `hicache` | `state.host_cache`（`state.host_cache@1`，worker 主机内存 L2 前缀缓存与 Mooncake Store L3 客户端，热改逻辑单元时保留缓存与连接） |

从 SGLang（`e838360`）或 DeepInfer 搬运的包代码在各自包目录注明出处并保留上游许可证。每个单元目录下有一份 `unit.toml`，均不列进 `engine/framework.toml`。

**多模型包与多 worker 机制**：不同模型包各自提供 `model@1`（单工作区默认安装单模型；如需共存多个模型包，需传 `--allow-multiple-models`）。
- `deploy/rsinfer.py` 按 `config.json` 从工作区已安装的模型包里发现配方（`<ws>/.rsinfer/packages/<pkg>/recipe.py`），在拓扑里按 `WORKER_ONLY` 筛选当前模型族所需的 worker 单元；`control apply --source ./ws` / `check --source ./ws` 会按新工作区重算名单并更新拓扑。绕过 `rsinfer.py` 直接使用 `core.control.client` 时需自行维护拓扑中的单元名单。
- `core.plan`、`executors.pytorch`、`core.state.alloc` 和 `worker.batch` 均通过 `engine/core/contracts/` 的能力接口与 `model.assembly.states` / `model.backends` / `model.stores` 交互，不硬编码具体模型或层服务名。
- `rsinfer serve --gpus 0,1,2,3` 每张卡起一个 worker（`--ranks N` 在单卡或 CPU 上起 N 个）：每个 worker 为一个调度域（`sched.domains`），是否跨 rank 分片权重或执行集体通信由模型配方与 `worker.comm`（`comm.size`）决定；修改 `comm.size` 需要重启引擎。
- 模型可选扩展契约（定义在 `core/contracts/{model,plan,storage,ledger}.py`）：`IdleCaptureModel`（空步多 rank 参与 `idle()` / `prepare_idle()` / `capture_idle()`）、`StepCallbackModel`（`stepped()`）、`FetchBackend`（`fetch()`）、`CommitBackend`（`commit()`）、`SpecPlugin`（`model.spec_plugin`）、`SelectiveWeightLoader`、`StoreAttachment` 与 `LedgerTierFactory`。
- 各模型包的专属运行参数与调优说明（如特定后端、显存预算与 benchmark 选项）详见各自包目录下的 `DESIGN.md` / `recipe.py` 或历史开发笔记（如 `doc/rsi/`、`doc/specs/`）。

### `tests/`

- `tests/__init__.py`：让 `tests` 成为包。所有测试辅助代码都用 `tests.…` 绝对导入。
- `tests/conftest.py`：autouse 的 `_isolate_imports`，对所有测试生效：每个测试后恢复 `sys.path`、`sys.modules` 和各个包的 `__path__`（toy unit 被导入进全进程共享的 `sys.modules`；进程内的控制面会让包先去快照里找模块）。
- `tests/framework/`：框架本体（`engine/framework.toml` 列出的模块）的测试。
  - `conftest.py`：`pkg`、`snapshot` fixture。
  - `support/`：通用工具 `spec`、`manifest_toml`、`write_tree`、`PROC`、`events`、`GENERIC_UNIT`。
  - `unit_runtime/`、`context/`、`ipc/`、`platforms/`、`change/`、`cluster/`：按组件划分。`ipc/test_location_transparency.py` 扫描整个 `engine/`，禁止写死本机地址或用 PID 当地址（P7）。
  - `adversarial/`：对抗与故障边界测试，对应 `doc/evaluations/` 的记录。
  - `formal/`：TLA+ 有限模型（`models/`）、runner（`run.py`）、对真实实现的轨迹回放和契约测试。细节见 `tests/framework/formal/README.md`。
- `tests/units/`：裸核心自带单元与包管理器的测试（不是框架本体的测试）。
  - `units/core/`：控制面单元 `core.identity`、`core.manifest`、`core.deps`，在小源码树上逐条测规则，不起进程。
  - `units/contracts/`：接口库 `core.contracts`（编码往返、单元能 import 它、每个模块只 import 到本接缝的模块）。
  - `units/scheduler/`：调度器、账本和前缀匹配算法的测试。`support.py` 把调度宿主的单元放进进程内的单元运行时，配上线程上的夹具 worker 和充当前端的客户端；`test_processes.py` 用真实控制面起调度宿主和两个夹具 worker 进程；`test_defer.py`：`Ledger.defer` 只在有行时问、被挡住的请求固定在那个调度域。`units/schedfix/` 是测试夹具单元（夹具 worker 与 `order`/`compose` 策略），真实进程测试把它拷进工作区。
  - `units/frontend/`：前端和请求表的测试。`support.py` 提供字节 tokenizer、脚本调度器（真请求表、固定回复，测试夹具）和只回答 Lookup 的假进程管家；`demo.py` 起一个无模型的 HTTP 服务。
  - `units/hicache/`：调度器侧的分层前缀缓存核心测试：`test_flags.py`（`--hicache-*` 参数）、`test_hashes.py`、`test_hierarchy.py`（`HierarchicalLedger`，配 `support.py` 脚本化 worker）。worker 侧 `state.host_cache` 测试随 `hicache` 包托管。
  - `units/pkg/`：模块化包管理器测试：`test_pkg_manager.py`（解析、安装、校验、适配、CLI）、`test_pkg_registry.py`（HTTP 仓库 publish/yank/认证）、`test_pkg_static_registry.py`（静态索引生成、合并、离线缓存）、`test_pkg_hardening.py`（安全守卫、升级/回滚、`export`/`sync`、`pkg verify` 流式进度与 `serve` 可读启动日志）。
  - `units/support/`：`engine_tree.py`（裸核心树辅助）、`tokenizer.py`（测试用真 HF tokenizer）。
  - `units/test_engine_boundary.py`：裸核心边界回归守护测试（禁止 `engine/` 残留具体模型名、反向包导入或 GPU DSL 依赖，并验证 `CommitBackend`、`SpecPlugin`、`StateHolder` 与动态 runtime 探测契约）。
  - 各模型/算子/状态/特性包（如 `qwen38`、`ds1017`、`hicache`、`kernels-*`）的专项单元测试与 GPU 测试随各自包托管在包目录 `tests/` 下，通过 `./deploy/bin/rsinfer pkg verify -w ./ws --pytest` 隔离执行。
- `tests/ci/`：CI 自己的工具（`.github/scripts/`）的测试，比如判断一个 PR 有没有碰到框架本体。它既不是框架本体，也不是单元或整个引擎，所以单独一个目录。
- `tests/scenarios/`：整个引擎（框架本体 + 单元）的测试：modules.html 的 9 个场景（`test_scenarios.py`）、控制面 `serve`（`test_serve.py`）与覆盖检查（`test_coverage.py`）。
  - `test_no_temporary_checks.py`：`engine/` 里不能留下标着 `# PROBE` 的临时检查（「在引擎里做检查」）。
  - `units/scn/`：场景测试用的单元（测试夹具，写法和真单元一样，但只做场景需要的那一步）；`harness.py` 把它们和本仓库的 `engine/` 一起拷进工作区，但不拷 `engine/` 里控制面以外的单元（前端、请求表等）。
- 测试辅助模块（不以 `test_` 开头，pytest 不收集）：

  | 模块 | 提供 |
  |---|---|
  | `framework/cluster/harness.py` | 测试事件循环里的真实控制面 + 子进程里的节点代理（`Cluster`，`async with cluster(...)`） |
  | `framework/change/engine.py` | 基于 cluster harness 的协调者测试台（`Engine`，`async with engine(...)`） |
  | `framework/change/harness.py` | 进程内 Coordinator + 两个真实 `ProcessHost`，可在传输边界丢请求 / 回执（`Harness`、`Capture`、`OLD`、`harness`） |
  | `framework/adversarial/peer.py` | 单个真实 `ProcessHost`，逐条投递参与者消息（`Peer`、`peer`） |
  | `framework/ipc/peers.py` | IPC 测试在子进程中运行的代码 |
  | `scenarios/harness.py` | 进程内的控制面（带控制面单元）+ 两台假主机，通过控制接口改工作区、`apply`（`Scenario`、`async with scenario(...)`、`build_workspace`、`rungs`） |
  | `scenarios/coverage.py` | 覆盖检查要数的东西：6 种边、动作阶梯 0–6、3 种模块 |

- 被多个测试文件共用的代码放进上面这类辅助模块（同目录或 `support/`），**不要从另一个 `test_*.py` 里导入**。fixture 以 `from … import harness as harness` 的形式在测试文件中重新导出。

### `doc/`

- `doc/quickstart.md` / `doc/quickstart_zh.md`：快速上手、模块化包安装与热更新实操指南（装包、启停、OpenAI API、配置/代码热改 Demo、`pkg export` 导出发布与 `sleep`/`wake`）。
- `doc/modules.html`：**设计真源**。冲突时：`modules.html` > `v0-plan.md` > `discussion-summary.md`。
- `doc/roadmap.md`：阶段和验收。
- `doc/specs/`：框架本体七个组件的规格，以及控制面（`control-plane.md`：控制面进程和四个控制面单元）、变更只作用于空引擎（`empty-apply.md`：除了只改 live 键，每次变更前排空整个引擎，有请求时默认拒绝；取代 `state-changes.md` 的排空与版本迁移）、阶段 2 的单元契约（`stage2-contract.md`：单元清单、接口、分工、里程碑、分支和合并；草案）、投机解码（`mtp.md`：照 SGLang 的 MTP 和 EAGLE 链式验证，2026-11-13）、v1 多卡和多机的讨论记录（`v1-distributed.md`：未定，2026-11-13）、v1 的盘点和计划（`v1-ds1017.md`：DS 1017 的结构、权重和状态的大小、能对照的实现、阶段，2026-11-14）、CUDA Graph 实现方案（`cuda-graph.md`：TP1 decode graph、最小改动与 fail fast、暂停期重录、首版实现选择和验收矩阵）；前缀复用的计划（`prefix-cache.md`：照 SGLang `e838360` 的 radix cache 加 mamba `extra_buffer`，2026-11-13）；分层前缀缓存（`2026-11-27-hicache.md`：GPU 下面的 worker 主机内存和 Mooncake Store，照 SGLang 的 HiCache，含与 refactor guide 的差异和验证）；full attention 的 kernel 接入（`attn-kernel.md`：两族 kernel 和怎么选、paged operator 的约定、KV 槽列表和写入、decode graph 里的固定 buffer 和 padding lane；描述的是 #51 和 #53 的实现）；`README.md` 是总览和公共约定（标识、清单、信封、结果、测试约定）。
- `doc/v0-plan.md`、`doc/discussion-summary.md`：v0 计划、讨论纪要。
- `doc/evaluations/`：历次修复 / 对抗测试的评估记录，属于历史，不随代码更新。
  - `doc/evaluations/gpu-probes/`：阶段 1′ 的 GPU 探针脚本（`run.sh` 一次跑完）和原始输出 `logs/`，结论在 `doc/evaluations/gpu-probes.md`。探针用完就扔，不进骨架；不在 pyright 和 pytest 的范围内（要 GPU、torch 和第三方 kernel 库）。
- `doc/framework-bugs/`：热改时发现的更新机制 bug 的报告，格式见其中的 `README.md`。
- `doc/rsi/`：agent 用热更新做开发的过程记录（文件名带日期）：一次工作里实际热改了多少、冷启动了多少、为什么，以及专门对更新机制做的试验和结论。属于历史，不随代码更新。发现的 bug 仍然写进 `doc/framework-bugs/`。
- `doc/archive/`：旧版文档，不再维护。
- `doc/figures/`：图片。

## 在跑着的引擎上热改

AGENTS.md 规定默认这样开发：把引擎拉起来，改完用 `apply` 生效。这样开发本身就是对热更新机制（变更协议、单元运行时的重载、`core.deps` 的计划）的测试。碰到机制本身的问题，按 [`doc/framework-bugs/README.md`](../../../doc/framework-bugs/README.md) 写报告；实在绕不过去，就重启引擎，退回每次冷启动的开发方式。热改不代替提交前的 pyright、pytest。

### 起一个引擎

按这次要改、要看的东西起，需要什么就起什么。下面只是几个例子，没有推荐的哪一种：

- 用 `./deploy/bin/rsinfer`（或 `python deploy/rsinfer.py`，说明见 `deploy/README.md` 与 `rsinfer-packages` skill）先装包再起引擎：
  - 先装配工作区：`./deploy/bin/rsinfer pkg install qwen38 -w ./ws --mode copy`（或 `ds1017`）；
  - 真权重，在后台跑：`./deploy/bin/rsinfer serve <模型目录> --workspace ./ws --detach`，引擎起来就返回；不加 `--detach` 就在前台跑到 Ctrl-C；
  - 4×SM100 上跑完整 DS1017（DP4/EP4）：
    ```sh
    ./deploy/bin/rsinfer pkg install ds1017 -w ./ws-ds --mode copy
    ./deploy/bin/rsinfer serve /path/to/DeepSeek-V4.1-Flash-1017 --workspace ./ws-ds --gpus 0,1,2,3 --cuda-graph auto --detach
    ./deploy/bin/rsinfer status
    ./deploy/bin/rsinfer chat "Hello"
    ./deploy/bin/rsinfer control apply --source ./ws-ds --dry-run
    ./deploy/bin/rsinfer control apply --source ./ws-ds --intent "hot edit on live DS1017"
    ./deploy/bin/rsinfer stop
    ```
  - 只要前几层、dummy 权重（仅 Qwen3.8）：再加 `--layers N --dummy`；
  - 整个引擎跑在 CPU 上：加 `--device cpu`，模型可以用 `./deploy/bin/rsinfer checkpoint --workspace ./ws ...` 生成的小随机模型；
  - 没有专门参数的配置键：`--set 键=值`（值按 JSON 解析，解析不了就当字符串）。
- 直接用控制面，起任意拓扑和单元组合（单机时 `--spawn-agents` 在本机给拓扑里每台主机起节点代理）：

  ```sh
  PYTHONPATH=engine uv run python -m core.control serve --source <工作区> --topology <topology.json> \
      --state-dir <目录> --host <HostId> --bind <地址> [--config <config.json>] --spawn-agents
  ```

- 测试里的起法也可以参考：`tests/scenarios/harness.py`（进程内控制面加两台假主机）、`tests/units/scheduler/test_processes.py`（真实控制面加夹具 worker 进程）。

起来以后：
- **一个运行目录就是一个引擎**（`--run`，默认 `run/rsinfer`），后面的命令都靠它找到引擎：
  - `$A status --run <目录>`：在不在跑、URL、控制面地址、身份、各进程的状态；
  - `$A stop --run <目录>`：停引擎，等它的进程全部退出，到时限（默认 60 秒）还没退的 kill 掉；
  - 同一个运行目录里已经有引擎在跑时，`serve` 会拒绝；若旧引擎已停止且无残留进程，重新 `serve` 到同一 `--run` 目录会自动清理旧的 `<run>/host-a/snapshots/.run/` 目录。
- 控制面地址：`serve` 会在 stderr 实时打印人类可读启动日志（启动参数 banner、各进程日志里程碑、`core.plan` CUDA Graph/backend 摘要、失败时的 `diagnostics` 以及最终 `engine up: ... (control <地址>)`），并保留完整原始结构化日志在 `<run>/engine.log` 与 `<run>/control/control.json`。用 `$A control` 就不用自己找地址。
- **高危必查 — 确认 CUDA Graph 真的开了，严防 `auto` 静默回退 eager**：
  - `plan.cuda_graph = auto` 不会在录图失败时中止启动或 `control apply`，以下情况都会**静默回退到 eager**（吞吐掉数倍却不报错）：
    1. **图显存超默认预算**（`plan.graph_memory_bytes` 默认仅 `1 GiB = 1073741824`）：大模型或开投机解码（MTP/EAGLE 同时录 verify + draft 图）极易超限。例如 64 层 `Qwen3.8` 开 MTP 时，12 桶 `verify+draft` 图约占 `~1.12 GiB`（`1,203,765,248` B），`auto` 下会直接放弃全部桶并退回 eager；传 `--graph-memory-bytes 2147483648`（或热改 `{"plan.graph_memory_bytes": 2147483648}`）即可正常录图。
    2. **命中不可捕获算子（`capturable=False`）或捕获期出错**（如新接算子未支持 graph capture）。
    3. **桶覆盖不足或依赖过期（`StaleGraph`）**：实际并发超过已录 `plan.graph_buckets` 上限，或热改/运行期依赖变化导致图过期。
  - **每次 `serve` 或 `control apply` 后务必核对**：看 `serve` stderr 里的 `CUDA Graph: captured ...`（切忌忽略 `CUDA Graph: off (mode=auto, reason=...)`），或在热改后检查 `<run>/host-a/snapshots/.run/worker-*/log` 里**最后一条** `core.plan: {...}` JSON，确认 `cuda_graph.buckets` 非空、`reason` 为 `""`（开 MTP 时同时确认 `verify`/`draft`）。
  - **性能测试与录图验收一律用 `--cuda-graph required`**（注意：`required` 要求 `plan.graph_buckets` 必须覆盖 `batch.max_rows`，例如 `--max-rows 64` 配合默认桶，或小桶测试时同步传 `--max-rows 4 --graph-buckets 1 2 4`），让超预算、不可捕获算子或 `StaleGraph` 在启动/首步直接 fail-fast。
- 引擎的源码是 `--workspace`（或 `--source`）指向的工作区里的 `engine/`，各进程从按身份物化的快照目录加载它。
- 各进程的日志：`<run>/host-a/snapshots/.run/<角色>-<编号>-<n>/log`；控制面和节点代理的原始日志在 `<run>/engine.log`。
- 想用这张卡跑其他 GPU 任务又不想停引擎：`$A sleep`，见下面「让出显存」。

### 改一次

在已装配的 `--mode copy` 工作区（如 `./ws`）里改文件，然后：

```sh
A="./deploy/bin/rsinfer"   # 加 --run <目录> 指定引擎，默认 run/rsinfer
$A control check --source ./ws              # 静态检查：清单、服务、跨单元 import、配置键；不排队、不碰引擎
$A control apply --source ./ws --dry-run    # 影响分析：哪些进程重载哪些单元、要不要重启引擎、notes
$A control apply --source ./ws --intent "为什么改"
$A control apply --config '{"sched.overlap": true}'   # 只改配置，不改代码
$A control status                               # 也可以是 introspect（单元、配置、谁读了哪个键）、logs（变更日志）
```

- `$A control ...` 就是 `python -m core.control.client --control <地址> ...`，地址从运行目录里找。
- `apply` 默认打印摘要（状态、身份、notes、每个进程动了什么、诊断），`--json` 打印完整结果；退出码 0 表示提交了（`--dry-run` 时是规划成功）。
- 变更只作用于空引擎（`doc/specs/empty-apply.md`）：除了只改 live 键，引擎里有请求时 `apply` 被拒，诊断里写着有多少请求。接着：
  - `--wait-empty [秒]`：前端关门（新请求回 503），等里面的跑完再 apply，默认最多 3600 秒，到了就失败、什么都不中止；
  - `--force`：立刻结束里面的请求（客户端收到 503），再 apply。
- 改完用请求验证：`$A chat "..."`、`$A complete "..."`，或直接对前端发 HTTP；需要时对照冷启动的结果。

### 让出显存（sleep / wake）

2026-11-11 加的，记录见 `doc/evaluations/recovery-sleep-cli.md`。

- `$A sleep`：一次变更（`holder.sleep` 设成 true）。worker 把权重换成不占内存的 meta 张量，KV 和 GDN 状态池缩到每种一项，不录 graph；调度器拒绝所有请求，错误信息说引擎睡着了。和 vLLM 的 sleep mode、SGLang 的 `release_memory_occupation` 是一类东西。
- `$A wake`：改回去。从 checkpoint 重新读权重，重建状态池，重录 graph。`refit` 换过的权重会回到 checkpoint。
- 4090 D 上 4 层的引擎：21,482 MiB 降到 962 MiB（剩下的是 CUDA 上下文和 kernel 库的工作区），睡 2 秒，醒 3.6 秒，醒来输出和睡前逐字相同。睡着的时候同一张卡可以直接跑其他 GPU 测试。
- 和别的变更一样要求引擎是空的，`--wait-empty`、`--force` 照常可用。
- 第一次醒来的身份和睡之前不一样：`holder.sleep` 这时显式写进了配置。之后每次醒来都是同一个身份。
- 醒的时候读权重在暂停期里，受执行时限 `change.execute_timeout_s`（默认 3600 秒；2026-11-12 以前是 `supervisor.rpc_timeout_s` 的 30 秒，64 层模型在 SM100 上不够）约束。完整 64 层模型上还没试过。

### 换权重（2026-11-13）

在 4090 D 上实际试过，记录见 `doc/rsi/2026-11-13-weight-swap-on-a-live-engine.md`。都是普通的变更：引擎要是空的（`--wait-empty`、`--force` 照常可用），前缀缓存在提交时丢掉，graph 在暂停期内重录。换完照常用请求验证，需要时对照用新配置冷启动的输出。

- **换一份 checkpoint**：`$A control apply --config '{"weights.path": "<目录>"}'`。
  - worker 重载 `core.state.weights` 和用它的单元，在暂停期内读新的 checkpoint。旧权重先释放再读新的，不用放得下两份。
  - 4090 D 上 4 层（7.6 GiB）整个 apply 3.2 秒，输出和用这份 checkpoint 冷启动逐字相同。大模型读权重要几分钟，受 `change.execute_timeout_s`（默认 3600 秒）约束。
  - 只换内容：新 checkpoint 的结构要和现在的模型一样（模型结构是 `model.hf_config` 等别的键）。只试过同结构的两份随机 checkpoint。
  - 目录里没有 `*.safetensors`：`aborted`，旧权重从原来的 checkpoint 读回来，照常服务。所以撤回也要重读一遍，大模型同样要几分钟。
- **换 dtype**：`$A control apply --config '{"model.dtype": "f32", "state.gdn.conv_dtype": "f32"}'`（`serve --dtype`、`--conv-dtype` 对应的键）。
  - 权重按新 dtype 从 checkpoint 重读。holder 按新权重的大小重新给状态定数量，KV 池和 GDN 池跟着重新申请，和用这个 dtype 冷启动一样：4090 D 上 4 层，bf16 是 656 个槽、107,020 页，f32 是 250 个槽、20,934 页。输出和冷启动逐字相同，改回来也一样。
  - 池子大小显式定死了的（`state.kv.pages`、`state.gdn.slots` 不为 0），不跟着变，可能放不下：`aborted`，旧版本照常服务。
  - 2026-11-13 以前这个变更在 24 GB 的卡上 OOM、撤回也失败，只能重启（`doc/framework-bugs/2026-11-13-a-weight-dtype-change-runs-out-of-memory-and-its-rollback-is-unconfirmed.md`）。
- **`refit`**：`core.state.weights` 的动作，把 checkpoint 读进同一组张量，不重录 graph，撤回时读回原来的内容。现在只有引擎内部发起的变更能请求它（`ChangeSet.state`），控制接口和 `$A control` 还没有入口。从外面换权重用 `weights.path`。
- `$A wake` 从 `weights.path` 重读，`refit` 换过的内容回到 checkpoint。

### 投机解码（MTP，2026-11-13）

做法和数见 `doc/specs/mtp.md`，过程见 `doc/rsi/2026-11-13-mtp-on-a-live-engine.md`。

- 打开：冷启动 `serve --speculative-algorithm EAGLE`（还有 `--speculative-num-steps` 等，和 SGLang 同名，默认 3、1、4），或者在跑着的引擎上 `$A control apply --config '{"spec.algorithm": "eagle"}'`：调度宿主重载 `core.sched`、`core.state.alloc`，worker 重载模型、GDN 存储和后端、executor，几秒。关掉是把它改回 `""`。checkpoint 里要有 `mtp.*`；`$A checkpoint` 生成的有（随机的）。
- 打开以后正常的现象：KV 页变少（草稿模型的那层 attention 也占页）、GDN 槽变少（验证要的中间状态先从预算里扣）；`core.plan` 录的是验证步的 graph（日志里 `"verify": true`），不录 decode 的；还录草稿模型的 decode forward 和验证步之后的草稿扩展（`"draft": true`）。草稿扩展用验证步 prepare 好的 attention metadata，只跟在回放过的验证步后面回放。
- 随机权重的 MTP 几乎什么都不接受，所以本机上开投机更慢，这是对的：4 层时 LM head 占满带宽（mtp.md §6.4）。要看接受多个 token 的路径，测试里用 `Oracle` 换掉 `models.qwen38` 实例的 `draft_forward`；录了 graph 的，换掉以后还要重载 `core.plan`，否则回放的还是录 graph 时的草稿模型；`Oracle` 只用张量运算，graph 录得进去。
- **投机的 graph 有没有真在用（极易踩坑，必查）**：
  - 开 MTP/EAGLE 会同时录制 `verify`、`draft_extend` 和 `draft` 三类图，显存占用明显高于普通 decode，极易撞上默认的 `plan.graph_memory_bytes = 1 GiB`（例如 64 层 `Qwen3.8` 开 MTP 录 12 桶约需 `~1.12 GiB`），导致 `plan.cuda_graph = auto` **静默回退 eager**！务必调大 `--graph-memory-bytes 2147483648`（或热改 `{"plan.graph_memory_bytes": 2147483648}`）并检查 worker 日志最新一条 `core.plan:` 中 `cuda_graph.buckets` 非空、`reason == ""`、`verify`/`draft` 为 `true`。
  - 验收时用 `plan.cuda_graph = required`（`--cuda-graph required`，确保 `--graph-buckets` 覆盖 `--max-rows`）冷启动：图显存不够会在启动时直接报错，graph 过期时第一个投机步就报 `StaleGraph`（草稿、验证、草稿扩展都这样），不会悄悄退回 eager。2026-11-13 的第一版里，graph 一录完就过期，`auto` 下全退回了 eager，直到在 SM100 上排查才发现（`doc/evaluations/mtp-sm100.md`），原因见下一节第 11 条。
- 开投机前后文本不同时，先分清是 kernel 的数值还是 bug：用 fp32，并且两边都 `--set gdn.backend=reference --set attn.backend=reference`，再比。2026-11-13 就是这样查出开重叠时清掉刚 prefill 完的 GDN 状态那个 bug（只在 GPU 上、请求一个一个来时出现）。

### 撤回没成功、引擎要求恢复的时候

- 表现：`apply` 的结果是 `failed`，诊断里有 `escalate.restart_process`（"reload rolled back, but units did not come back: `<单元>` is FAILED: `<原因>`"）、`change.abort_unacknowledged`、`change.recovery_required`。之后每次 `apply` 都被拒。
- **这时 `status` 里各进程的单元是过期的**：那是进程上次检入、确认提交或确认撤回时报的，撤回没得到确认就不更新，可能还显示 ACTIVE、旧的代数，其实是 FAILED。看真实状态用 `$A control introspect`，它现问每个进程。请求发过去可能一直没有回应。
- 处理：v0 没有在线恢复，`$A stop` 再 `serve`，重启引擎。先从诊断里的原因和 worker 日志找为什么没回来；撤回本该成功的，按 `doc/framework-bugs/README.md` 写报告。
- 2026-11-13 以前，这种时候诊断里还有一句 "reload rolled back; the previous units are serving"，是错的。现在只有单元全都回来了才这么说。
- 撤回时 OOM，一个原因是 PyTorch 缓存的碎片：诊断里 "reserved by PyTorch but unallocated" 很大，加上设备空闲其实够。释放了旧的块以后，新的一批大申请会从旧块里切，把它们钉住，下一块大的就放不下了。要大块显存的单元，先放掉旧的、`torch.cuda.empty_cache()`，再申请。权重存储和两个状态存储都这样做了，新写的这类单元也照做。

### 在引擎里做检查（排查和验证）

2026-11-11 在 4090 D 上实际试过，记录见 `doc/rsi/2026-11-11-real-kernels-hot-apply.md`。

**推荐的路径**：要排查一个问题，或者验证一个改动算得对不对、跑得快不快，先把检查临时写进单元的代码里，apply，发请求，读 worker 的日志；查完把临时代码去掉再 apply。不要一上来就去写 pytest、在测试进程里另搭一套 worker 栈。最后要留下来的回归测试再写成 pytest。

一轮是这样的：

1. 临时检查写在**另一份临时工作区副本**里，不写进核心仓库或干净的基线工作区。`apply --source` 收任何带 `engine/` 的目录：

   ```sh
   WS_PROBE=<临时目录>
   rm -rf "$WS_PROBE" && cp -rL ./ws "$WS_PROBE"   # 从当前已装包工作区复制一份隔离副本
   # 在 $WS_PROBE/engine 里改单元的代码，临时的几行前面加一行 `# PROBE` 注释
   ```

   基线工作区或核心仓库改了，要再同步一次，否则 apply 上去的是旧的。万一写进了核心仓库，`tests/scenarios/test_no_temporary_checks.py` 会因为 `# PROBE` 失败。
2. `$A control apply --source "$WS_PROBE" --dry-run` 看计划，`$A control apply --source "$WS_PROBE"`。
3. 发请求（`$A chat`、`$A complete`，或直接发 HTTP）。
4. 读结果：
   - `print(..., file=sys.stderr, flush=True)` 的输出在 worker 的日志里：`<run>/host-a/snapshots/.run/worker-<i>-<n>/log`，`core.plan: {...}` 也在这个文件里。日志只追加，先记下行数或用 `grep -c` 取增量。
   - 大的东西（张量、profiler 的 trace）存成文件。worker 进程的当前目录就是日志所在的目录，`os.getcwd()` 下的文件落在那里。
5. `$A control apply --source ./ws`（回到干净的基线工作区），检查就撤掉了；改过的配置也改回去。用 `$A status` 确认身份回到了原值。

试过的四种检查：

| 要看什么 | 加在哪 | 怎么做 |
|---|---|---|
| 一个 kernel 和参照实现在真实激活上差多少 | 调这个 kernel 的层（`layers/*/unit.py`） | 参照实现从目录里取：`catalog.resolve("reference.<definition>")`。有状态的 kernel 先把这几行的状态拷出来（`pool[idx].clone()`），参照实现在拷贝上按 0..n-1 的下标跑，再比输出和状态 |
| graph 回放和 eager 的 logits 是否相同 | `executors/pytorch/unit.py` 的 `submit`，`chosen.run(...)` 之后 | 每步把 logits 存文件。同一个请求在 `plan.cuda_graph` 为 `off` 和 `auto` 时各跑一遍（`apply --config`），离线比 |
| 每步发了哪些 kernel、各花多少时间 | `submit` 开头 | 在实例上数步数，第 N 步进 `torch.profiler.profile(...)`，第 N+20 步 `torch.cuda.synchronize()`、退出、`export_chrome_trace` 到文件。Kineto 看得到 graph 回放里的 kernel |
| 显存到哪去了（重载或撤回时 OOM） | 单元加载、卸载的前后；要看卸载和撤回之间的，加在 `unit.runtime` 的 `_reload`、`_rollback` 里（框架本体，只能冷启动带进去，2026-11-13 这样查过） | `torch.cuda.memory_allocated()`、`memory_reserved()`；`gc.get_objects()` 里的 CUDA 张量按 `untyped_storage().data_ptr()` 去重求和；`gc.set_debug(gc.DEBUG_SAVEALL)` 后 `gc.collect()`，`gc.garbage` 里的就是循环引用里还没回收的，看完 `gc.garbage.clear()`、`gc.set_debug(0)`，状态和查之前一样 |

**好处**：

- **快**。一轮 apply 两三秒；冷启动光启动那次变更就要 10 秒左右，还要重读权重。
- **看到的是真的**：真实请求的激活、真实的调度路径。单测里的随机张量和测试夹具都只是近似。
- **引擎不用停**。一张卡放不下引擎和 GPU 测试同时跑时，在 pytest 里查就得先停引擎，回来又是冷启动。
- **顺带测了热更新机制**，这是 AGENTS.md 要的。
- **多数写错的情况是安全的**：加载时或录 graph 时出错的改动会被撤回，引擎照常服务旧代码。处理请求时才出错的，见下面第 3 条。

**问题和注意点**：

1. **回放的 graph 里不跑 Python。** 检查只在 eager 步和录 graph 时执行，回放的 decode 步里什么都不会打出来。要看 decode 步，先 `apply --config '{"plan.cuda_graph": "off"}'`，查完改回 `auto`。
2. **被录进 graph 的前向里不能在 host 上读张量的值**（`.item()`、`float(t)`、`.cpu()`、打印张量）。capture 会失效，apply 被撤回，诊断是 `AcceleratorError ... during capture`。
   - 在层里做检查时按 backend 的元数据跳过 graph 桶（`layers.attn`、`layers.gdn` 里是 `m.graph`）；
   - 或者把检查放在 graph 之外：executor 的 `submit` 里、`chosen.run(...)` 之后；
   - 也别把参照实现的计算留在被录的前向里，它会被录进 graph。
3. **检查代码在处理请求时抛异常，这一步失败，引擎里的请求立刻全部回错误**（2026-11-11 起；以前在途的请求一直挂着，改好再 apply 也不恢复，见 `doc/framework-bugs/2026-11-11-a-repaired-worker-stays-stopped.md`）。
   - 之后的新请求回 400，错误信息里有异常的文字，直到下一次变更提交；
   - 把代码改好（或撤掉检查）apply 就恢复服务，不用 `--force`，也不用重启。真的 CUDA OOM（比如 `holder.mem_fraction` 调得太大）也一样：把配置改回来 apply；
   - apply 救不回来的：CUDA 上下文坏了（非法访存、device 端 assert）、进程死了、某一步卡住。这些要重启引擎；
   - 预防：可能失败的部分包在 `try/except` 里，只打印不抛。检查写在层或模型里时，录 graph 的引擎（`auto` / `required`）在 apply 时会重录 graph，先跑一步 eager 的 padding 行，检查的输出这时就会出现在日志里，可以先看它对不对，再发请求。写在 executor 里的检查要等第一个请求才会跑到。
4. **读张量的值要等设备**，重叠（`sched.overlap`）就没用了，吞吐会掉。带着这种检查量出来的时间不能用；量时间用 profiler，或者用不带检查的引擎。
5. **静态检查照常管着临时代码**：
   - 单元之间不能互相 import（`manifest.cross_unit_import`）。别的单元的东西通过服务拿，参照 kernel 通过 `kernels.catalog@1`；
   - 模块级不能放可变对象（`manifest.mutable_global`）。计数器、profiler 对象放在实例上（`self._probe_n`）。
6. **实例上的状态会清零**：单元被重载时清，它依赖的单元被重载时也清。例如重载 `core.plan` 会连带重建 `executors.pytorch`。
7. **有状态的 kernel 原地改状态池**，对照时别在真的池上再跑一遍，用拷贝。
8. **每次 apply 都要求引擎是空的**。临时代码和临时配置会改变引擎的身份，查完要改回去。
9. **这条路径不代替测试。** 能复现的问题最后写成 pytest（核心仓放 `tests/units/`，包内问题放对应包的 `tests/` 并用 `pkg verify --pytest` 跑），提交前照常跑 pyright 和 pytest。
10. 只试过 worker 里的单元（层、executor）。前端和调度宿主里没有这样试过。
11. **检查本身可能让问题消失**（2026-11-13）。
    - 检查写进哪个单元，apply 时那个单元和依赖它的单元就重载。
    - 热改时状态单元保留着上次建的东西，所以重载走的初始化顺序和冷启动不一样。
    - 例子：为了看验证步的 graph 有没有回放，我把打印写进了 `core.plan`。它重载时 batch 里投机用的表已经在了，重录的 graph 是好的，打印出来"在用"；冷启动时 graph 其实一直是过期的。
    - 所以查"冷启动以后是什么样"，检查要写在不会让被查的单元重载的地方，或者带着检查冷启动。

### 哪些是正常的，哪些可能是 bug

正常，按提示做就行：
- 引擎里有请求时被拒；
- worker 某一步出错：引擎里的请求立刻全部回错误，新请求回 400，直到下一次变更提交，之后照常服务；
- 引擎睡着（`holder.sleep`）时请求回 400，说引擎睡着了；
- 变更放不下（比如 OOM）：`aborted`，诊断最后是 "reload rolled back; the previous units are serving"，旧版本照常服务，不要求恢复；
- 改了框架本体（`engine/framework.toml` 列的模块）或控制面单元的原生扩展：`escalate.restart_engine`，只能重启引擎（AGENTS.md「框架改动」）；
- 改了原生扩展、拓扑、放置或平台：变更自动重启对应的进程；
- 改了权重存储 `core.state.weights` 的代码：在暂停期内从 checkpoint 重新读，大模型要几分钟；`refit` 换过的权重回到 checkpoint；
- 静态检查不过（`check` 或 `apply` 的诊断写明了哪条规则）；
- 改了 `kernels-cuda` 包里 `kernels.cuda` 的 C++ 源码（`<ws>/engine/kernels/cuda/kv_store_cu.py`）直接 apply：它的构建步骤（`[unit] build`）在准备阶段另起一个进程编译，4090 D 约 55 秒，SM100 / CUDA 13 约 123 秒；这段时间引擎照常服务，暂停期内的重载从缓存加载（2026-11-11 起，见 `doc/evaluations/build-steps-and-stream-liveness.md`）。准备阶段的时限是 `change.prepare_timeout_s`（默认 600 秒，`deploy/rsinfer.py` 设成 `--timeout`）。编译失败时变更在暂停之前就失败，诊断是 `change.build_failed`，编译器的输出在 worker 的日志里。

可能是更新机制的 bug，写报告：
- 提交了，可跑的还是旧代码，或者新旧代码混着跑；
- 提交以后请求出错、引擎停止服务，或者输出和用同一份代码冷启动的不一样；
- 计划不对：`--dry-run` 漏了该重载的单元、重载了不相干的、该要求重启的没要求（或反过来）；
- 撤回（`aborted` / `failed`）以后行为和变更之前不一样，或者引擎进入要求恢复的状态（怎么处理见上面「撤回没成功、引擎要求恢复的时候」）；
- 同一个改动 apply 两次结果不同，或者 `--dry-run` 的计划和实际执行的不一样；
- 进程、显存、文件句柄这类资源在多次 apply 之后一直涨。

### 踩过的坑

- 停引擎用 `$A stop --run <目录>`。别自己按命令行找进程杀：`pkill -f` 会匹配到发命令的 shell 自己；`ps | grep` 可能先匹配到外层启动 `serve` 的那个进程，杀了它，控制面和它起的进程都还在，显存也不放。`stop` 按进程参数精确地找：控制面的 `--state-dir <run>/control`，节点代理和进程宿主参数里 `<run>/host-a/` 下的路径（快照、spec）；运行目录下面另一个目录里的引擎不算它的。
- GPU 上的第一步可能很慢；超时都按 `--timeout` 放长了。
- `$A checkpoint` 生成的 checkpoint 很大（27B 结构的 4 层约 7.6 GiB），用完删掉；快照目录是只读的，删之前先 `chmod -R u+w`。另注：`$A checkpoint --config <目录>` 仅在源目录已有 tokenizer 文件时才会一并拷贝（缺失时不会报错提醒）；若源目录只有 `config.json`，`serve` 时需额外传 `--tokenizer <与词表匹配的 tokenizer 目录>`。

### Ascend 算子与系统调优资料

处理 Ascend 的 profiling、MoE、HCCL、量化、MTP、图回放和 PD 问题时，可先运行 `python doc/evaluations/ascend_knowledge.py --search <术语>`。结果提供固定版本来源、适用范围和对照实验。离线读取原文及回放接入方式见 `doc/ascend-bringup.md`。

**所有模型的移植与优化还必须遵守 `AGENTS.md` 的「模型优化的知识与证据闭环」**：先冻结基线和门禁，形成候选前检索知识并盘点工具，使用冻结契约和分层正确性证据，按 kernel / 步级 / 服务分别测量，增量保留与最终 SLO 分开，并把正负结果、来源和未验证边界回写。涉及新模型移植时同时遵循 `port-model-to-rsinfer` 的对应阶段要求。
