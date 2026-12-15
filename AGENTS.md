# AGENTS.md

给在本仓库工作的 agent：规矩、怎么验证。项目是什么见 [README.md](README.md)。

**动手前先读 [`.claude/skills/rsinfer/SKILL.md`](.claude/skills/rsinfer/SKILL.md)**：东西在哪（目录地图），以及怎么在跑着的引擎上热改（Claude Code 会把它当 skill 自动加载）。

**涉及模块化包管理（`core + packages`、工作区安装/校验/导出/发布、`pkg adapt` 跨硬件适配或自建仓库）时，读 [`.claude/skills/rsinfer-packages/SKILL.md`](.claude/skills/rsinfer-packages/SKILL.md)**。

**向 RSInfer 移植新模型架构（从 SGLang / vLLM 拆分四层单元包、精度对齐与性能追平基线）时，读 [`.claude/skills/port-model-to-rsinfer/SKILL.md`](.claude/skills/port-model-to-rsinfer/SKILL.md)**。

## 框架改动

- 做单元、模型、kernel、部署或文档任务时，优先在对应实现中完成。框架本体的边界以 `engine/framework.toml` 为准；不要顺手修改框架里的注释、诊断文案、格式或做无关重构。
- 确实需要修框架 bug 或补框架能力时，保持最小改动，在 PR 中说明具体故障、为何单元侧无法解决和验证结果。与当前任务无关的框架改进另开 PR，避免夹带。
- 框架改动会要求引擎重启，并触发框架测试；`tests/framework/`、共用测试设置、依赖和 CI 改动也会触发框架测试。

## 开发方式：在跑着的引擎上热改（2026-11-10）

**特性验证规则（Ascend）**：确认热切换安全的特性全部复用已部署的引擎，通过控制面热切换验证。存在风险、无法确认安全或要求重启的特性，使用独立部署验证。开发和 CPU 对拍可以并行，同组 NPU 上的性能测量串行进行。按 [Ascend 特性验证流程](doc/ascend-bringup.md#feature-validation) 检查重载范围、状态和图缓存，记录选择依据与实际生效证据。

- 默认这样开发：按这次需要把引擎拉起来，改完用 `apply` 生效，而不是每次改完都冷启动。开发本身也就是在测热更新机制（变更协议、单元运行时的重载、`core.deps` 的计划）。怎么起、怎么改、哪些行为是正常的，见 skill「在跑着的引擎上热改」。
- **每次起引擎或 `control apply` 后必须核查 CUDA Graph 是否真的生效（高危坑：静默回退 eager）**：`plan.cuda_graph = auto` 在图显存超限（`plan.graph_memory_bytes` 默认仅 `1 GiB`，例如 64 层 `Qwen3.8` 开 MTP 时 12 桶 `verify+draft` 图约需 `~1.12 GiB`，会直接放弃录图静默退回 eager，传 `--graph-memory-bytes 2147483648` 即可）、存在 `capturable=False` 算子、桶未覆盖当前 batch 或图过期（`StaleGraph`）时**不会报错，只会悄悄跑 eager**。启动后看 stderr 的 `CUDA Graph:` 摘要、热改后查 worker 日志（`<run>/host-a/snapshots/.run/worker-*/log`）最后一条 `core.plan:` JSON，确认 `cuda_graph.buckets` 非空且 `reason` 为空；做性能验证或确认录图时，用 `--cuda-graph required`（且 `--graph-buckets` 需覆盖 `--max-rows`）让任何回退或过期直接 fail-fast。
- 排查和验证也先在引擎上做（2026-11-11）：把检查临时写进单元的代码里（写在另一份工作区里，不写进仓库；对照参照 kernel、存 logits、包 profiler），apply，发请求，读 worker 的日志；查完去掉再 apply。不要一上来就在 pytest 里另搭一套 worker 栈。做法、好处和注意点见 skill「在引擎里做检查」；最后要留下来的回归测试仍然写成 pytest。
- 发现更新机制本身的问题（热改以后跑的不是新代码、计划不对、撤回不干净、热改和冷启动结果不同等），在 `doc/framework-bugs/` 写一份报告，格式见那里的 `README.md`。
- 实在绕不过去，就重启引擎，退回每次冷启动的开发方式，并在报告里写明。
- 热改不代替提交前的测试：pyright、pytest 和 formal 照下面「常用命令」跑。

## 目录结构规则（最重要）

- **如无必要，尽量不要新增、删除、重命名或移动顶层目录**（`engine/`、`tests/`、`doc/`、`.github/`），除非用户明确要求。
- **新增或移动任何目录之前，先判断它是不是某个已有目录的子集。** 是子集就放进那个目录，不要和它并列。
  - 例：formal 测试首先是测试，而且测的是框架本体，所以在 `tests/framework/formal/`，不是顶层的 `formal-tests/`。
  - 例：将来给单元写的测试是测试但不是框架本体的测试，所以放在 `tests/` 下、与 `tests/framework/` 并列（如 `tests/units/`），不要混进 `tests/framework/`。
- 优先使用已有目录；只有确认已有目录都不合适时才新建，并在说明里写清楚理由。
- 移动、重命名、拆分、合并目录前，先把方案告诉用户并得到确认。改完要同步：
  - 用 `git mv`，保留历史；
  - 绝对导入 `tests.framework.…`，包括写在字符串里的代码（toy unit 源码、子进程的 `python -c "..."`）；
  - 用 `Path(__file__).parents[n]` 算出的路径：`tests/framework/cluster/harness.py` 的 `REPO`、`ipc/test_shm_ring_wrap.py`、`ipc/test_location_transparency.py`、`formal/run.py` 和 `formal/test_*.py`；
  - `pyproject.toml`（`testpaths`、`addopts`、pyright `include`）和 `.github/workflows/ci.yml`；
  - `.claude/skills/rsinfer/SKILL.md` 的目录地图。其他文档不必逐个追改（见下一节）。

## 文档是开发笔记

- `doc/` 下的文档和各目录的 README 是带日期的开发笔记，记录的是写下当时的想法，不是必须一直保持正确的规范。
- 改代码时**不要**连带更新所有引用到它的文档，也不要为了让旧文档保持最新花大量精力。需要记录新的结论时，写一份带日期的新文档；新文档可以取代旧文档。
- 只有两类文档需要和代码保持一致：这次改动直接对应的文档（例如你正在写的设计或评估记录），以及本文件和 `.claude/skills/rsinfer/SKILL.md`（目录地图、热改的做法）。

## 常用命令

```sh
uv sync --python 3.12 --extra cpu    # CPU 版 torch（torch_eager 与核心测试用）；SM100 上用 --extra gpu，两者互斥
uv run pyright                       # strict；检查 engine/、deploy/ 和 tests/（含 formal）
uv run pytest                        # 默认测试；不收集 tests/framework/formal；串行
uv run pytest -n 8                   # 全量并行（pytest-xdist）
uv run pytest tests/framework/ipc -q # 只跑某个目录
# 装包、校验、起引擎、热改、停引擎：./deploy/bin/rsinfer pkg|serve|control|status|stop|sleep|wake ...
#   见 .claude/skills/rsinfer/SKILL.md、.claude/skills/rsinfer-packages/SKILL.md 和 deploy/README.md
# formal 全流程：需要 Java 11+；首次 --bootstrap 下载并校验 TLC 1.7.4
uv run python tests/framework/formal/run.py --bootstrap --replay [--java /path/to/java]
```

- 每次提交前跑 `uv run pyright` 和 `uv run pytest`（全量用 `-n 8` 并行；只跑一两个文件时别加 `-n`，起 worker 要 5 秒左右）。改了 `core.change`、`core.supervisor`、`core.nodeagent`、`unit.runtime.host` 或 `tests/framework/formal/` 时，也跑 formal 全流程。
- `uv run pytest` 跳过 formal 靠的是 `pyproject.toml` 里 `addopts` 的 `--ignore=tests/framework/formal`；显式给出路径（`uv run pytest tests/framework/formal`）不受影响。模型与算子包的 GPU/端到端测试随各自包托管，通过 `./deploy/bin/rsinfer pkg verify -w ./ws --pytest` 运行。
- `pyproject.toml` 的 `timeout = 120` 是 pytest-timeout 给**单个测试**的上限，不是整个套件的。不要给 pytest 或 CI job 加总时长上限。
- 生成物不进仓库：`tests/framework/formal/.tools/`、`.runs/` 已被忽略。

已知与环境有关的失败：`ipc/test_streams.py::test_slow_consumer_blocks_the_producer[tcp]` 在 macOS 上偶发失败，Linux 和 CI 上正常。

## 约定

- 文档用中文；代码、注释、docstring 用英文。
- 测试不用 `xfail`，也不按平台或缺少工具自动 `skip`。
- 测试用 `@pytest.mark.covers(edges=..., ladder=..., kinds=...)` 声明自己走到了哪些边、动作阶梯的哪几级、哪些模块种类，并在测试里断言；`tests/scenarios/test_coverage.py` 要求每一项至少有一个测试覆盖。
- 框架代码不写死本机地址、路径或 PID（P7）；超时、心跳之类的可调参数一律做成带默认值的配置项（`doc/specs/README.md`）。
- 框架本体对外返回 `Ok` / `Failed`，不靠异常跨进程边界。
- 改框架本体要克制，能不改就不改，只改注释也算改：改了框架本体的变更，`apply` 直接以 `escalate.restart_engine` 失败，只能重启引擎；CI 也会因此多跑一遍 `tests/framework/`。单元需要的说明写在单元自己的代码和文档里。
- 改 `engine/core/contracts/`（理由见 `doc/specs/stage2-contract.md` §3）：
  - 只共享真正跨单元、跨进程交接的数据和必要调用。内部对象字段、算法、队列和辅助类型留在实现里，现有多余定义也应收缩；
  - 同一个 RSI agent 可以同时修改接口与全部使用者。沿用交接方式的算法/kernel/策略改动直接改实现；交接内容或语义变化时才更新共享定义，需要旧新版本并存时才新增版本；
  - 原地改消息定义时，接收方必须兼容在途旧消息的格式和语义；否则先停止该流生产并排空，或使用新分段/版本。步循环的 `quiesce` 不替代前端流的处理；
  - 两位负责人审核仅为当前团队 PR 协作流程，不是运行时的人类审批要求；
  - 模块按实际交接边界隔离，只 import 所需定义；`__init__.py` 只留 docstring；
  - 新加模块或模块之间新加 import，要同时改 `tests/units/contracts/test_contracts.py` 的 `REACHES`。
## Ascend 迭代调优的并行派工

每轮由一个协调 agent 统一派工。用当前聊天提供的子 agent 工具，给每个已就绪、可独立验收的工作项分配独立 agent。已有 agent 优先续用。一个结果到达后立即释放占用并派发下一项。保持基线、模型适配、知识检索与 profiling 分析、候选实现、精度和服务压测中所有可并行的工作持续运行。

1. 先读取正在运行的作业和已落盘的结果。把目标拆为可验收任务，写入本轮运行目录的 JSON 数组。每项给出唯一 `id`、`state`（ready/running/done/failed）、`after`（前置任务 ID）、`exclusive`（互斥资源）、`brief`（任务、输入、交付物和验收条件）。按关键路径优先级排序。资源名由协调者统一，例如同一物理卡、服务实例、待修改的包或文件。不同 die 可能属于同一物理卡。
2. 执行 `python doc/evaluations/parallel_tuning.py <manifest> --slots <子agent总容量>`。给本轮每个 `launch` 项实际创建或续派子 agent，并将成功派发的项及 agent ID 记入运行目录。协调者是清单的唯一写入者。恢复时先核对实际 agent、设备和作业状态，避免重复执行。派工工具失败的项保持待派。每次接到产物，验证后标记完成并重新调度。没有子 agent 接口的运行环境须记录降级情况。
3. 同一序列的下一层基线依赖上一层已完整落盘的真实残差。该层候选验收可以与后续层基线并行。只读输入可共享，写入使用独立目录。算子开发、CI、分析和报告无需等空闲 NPU。独立性能作业使用可用的不同物理卡，核对显存和背景负载。跨卡作业申领所有参与卡；服务 A/B 两臂保持同一设备拓扑、输入和背景负载，交替计时。
4. 共用代码由指定 agent 写入，每项交付提交差异、测试记录和未验证边界。协调者合并并复测跨层组合，再用相同服务入口验证端到端指标和精度。单项失败只阻塞依赖项，其余独立任务继续执行。

## 模型优化的知识与证据闭环

以下要求适用于**后续所有模型的移植、调优和性能迭代**，不限于某个 checkpoint、硬件或一次实验。知识用于提出假设，测量用于裁决；两者不得互相替代。

1. **先冻结基线与验收口径，再改代码。** 记录模型/config/权重、镜像与依赖版本、源码 revision、硬件与 TP/DP/EP/PD 拓扑、真实业务输入、并发/到达率、预热和计时边界。性能报告必须区分未改动的原始基线与已优化的最佳参考，不能把历史数字或其他权重的结果冒充当前实测。精度指标、容差和最终 SLO 必须显式写出；证据不足时保持未验证，不得填成通过。
2. **形成候选前先检索知识并盘点工具。** 使用 `python doc/evaluations/ascend_knowledge.py --search <术语>` 查询内置索引；没有命中也要记录。按任务需要检查 CANNBot / cannbot-skills / cannbot-knowledge、msAgent、AKA、msprof/msopprof、编译器及算子源码的**实际路径、版本和适用范围**。不存在或未核实的工具写 `missing/unverified`，不得编造。外部知识库和 agent 只能提供策略与候选，不能直接给出有效性能结论。
3. **每个候选使用冻结、可复现的契约。** 保存真实 shape/dtype/layout、路由与缓存语义、当前实际实现作为 baseline，优先使用已有可用实现作为 seed；独立保存 reference、输入生成、数值验证和计时代码。记录知识卡片 ID、索引 SHA256、固定来源链接/ blob，以及外部工具版本。移植新模型时先满足 `port-model-to-rsinfer` 的数值对齐和基线追平门禁，再引入超越基线的优化。
4. **按层级建立正确性证据。** 依次验证独立算子、最小异构层集、单 rank、多 rank/通信、完整模型与业务服务；按模型实际语义检查 logits/输出、KV/recurrent/conv 状态、MTP 接受与回滚。合成张量、模拟后端和 fake 工具只能证明契约，不得冒充真实权重、真机或整模证据。
5. **性能证据分层且闭环。** 分开报告独立 kernel、进程内步级和 HTTP 服务结果，三者不得互相替代。profiling 与正式计时分窗；核对实际 solution、调用次数、图/回退状态和 MTP tokens-per-verify。候选与当前最佳基线使用同一拓扑、输入和背景负载，交替做 baseline→candidate→baseline 并重复测量；QPS 的物理卡/ die 分母不得在候选间改变。
6. **增量保留与最终 SLO 分开。** 有可复现收益、其他指标无不可接受回退且满足精度门槛的改动可以保留并继续叠加，不因最终 SLO 尚未达成而回退。最终 SLO 达标状态单独报告。噪声内、方向冲突或精度不满足门槛的候选不得冒充收益；负优化、无收益和失败同样保留证据与回退记录。
7. **结果回写形成新知识。** 每个候选在运行结果/报告中写入 `knowledge`、`tools`、`inputs`、`baseline`、`candidate`、`decision` 和 `unverified` 字段或等价结构。将实际命中、收益、精度、失败原因和适用边界回传给对应研究工具；可复用的通用结论另写带日期的开发记录，不改动旧记录来制造一致性。
8. **资源和凭据保持隔离。** 默认不全局安装或覆盖算子，不停止归属不明的作业，不与其他实验共享互斥 NPU。用户明确授权的资源操作也要先保存容器/进程/启动配置和恢复路径。密码只从指定环境变量读取，不写入仓库、target、状态、日志、报告或提交。
