# 部署与包管理：在一台机器上装包并跑引擎

`deploy/` 放的是不属于 pytest 的部署与包管理工具。用户同意为它新开这个顶层目录。

- `bin/rsinfer`：便捷入口脚本，按 `RSINFER_PYTHON` → `$VIRTUAL_ENV`/`$CONDA_PREFIX` → 仓库 `.venv` → `uv` → `python3` 自动选择 Python 3.12+ 并调用 `deploy/rsinfer.py`。
- `rsinfer.py`：主命令行。包含引擎生命周期（`serve` / `status` / `stop` / `sleep` / `wake`）、热改控制面（`control`）、请求（`chat` / `complete`）、随机权重（`checkpoint`）以及模块化包管理（`pkg`）。
- `pkg/`：模块化包管理器（`rsinfer pkg ...`）。裸核心仓库只包含域无关微内核与通用基础设施，模型、硬件算子库、状态/层单元和可选特性（如 `hicache`）均通过 `pkg install` 安装到独立工作区（`--workspace` / `-w`），再经 `serve <model> --workspace ./ws` 运行；安装/解析时会按包清单的 `compat.python_packages` 自动探测本机已装的 Python runtime。详细用法与 RSI 导出/发布流程见 [../.claude/skills/rsinfer-packages/SKILL.md](../.claude/skills/rsinfer-packages/SKILL.md)。
- `models/hf.py`：各模型包 `recipe.py` 共用的配置读取与截层工具；具体模型配方随模型包安装到 `<workspace>/.rsinfer/packages/<pkg>/recipe.py` 中，按模型目录 `config.json` 自动匹配。多模型工作区安装需显式传 `--allow-multiple-models`，启动时 `serve` 自动按目标模型配方过滤 `WORKER_ONLY` 单元。
- 引擎进程只从快照和当前 Python 环境 import（节点代理把每个进程的 `PYTHONPATH` 设成快照目录）。模型/算子包所需的第三方 GPU 算子库（如 FlashInfer、Triton、TileLang 或各算子包 `compat.python_packages` 声明的库）需装进跑引擎的 Python 环境。

## 包管理命令（`rsinfer pkg`）

常用子命令（`A="./deploy/bin/rsinfer"`）：

| 命令 | 做什么 |
|---|---|
| `$A pkg config set-registry <URL\|PATH>` | 设为默认包仓库（支持 GitHub Pages 静态仓库、HTTP 仓库或本地目录）；`add-registry` / `remove-registry` / `show` 管理多层仓库 |
| `$A pkg search [关键词]` / `$A pkg list [-w ./ws]` | 搜索仓库里的包 / 列出仓库包或工作区已安装包（本地修改过的包会标出 `[modified]`） |
| `$A pkg info <包名>[==版本]` | 查看包的元信息、版本、依赖与来源 |
| `$A pkg install <包...> -w ./ws [--mode copy\|symlink]` | 解析并安装包到工作区（`--no-recommends` 跳过推荐 GPU 算子包；`--allow-multiple-models` 允许同工作区装多个模型；`--base-workspace` 基于已有工作区增量构建；`--offline` 仅用本地与缓存） |
| `$A pkg remove <包...> -w ./ws` | 卸载包并清理不再被依赖的传递包 |
| `$A pkg verify -w ./ws [--pyright] [--pytest]` | 执行 Gate 0–3 校验（目录布局、静态清单/导入、pyright、包内测试） |
| `$A pkg status -w ./ws` | 对比当前工作区与安装快照，列出每个已安装包的新增/修改/删除文件 |
| `$A pkg export <包名> -w ./ws -o <目录> [--version V]` | 将工作区里对某包的 RSI 修改打包导出为可发布的源码包目录 |
| `$A pkg sync -w ./ws [--force-overwrite]` | 按 `rsinfer.lock.toml` 重新同步工作区（加 `--force-overwrite` 丢弃本地修改恢复锁版本） |
| `$A pkg adapt <包> --device cuda --arch <arch> --out <目录>` | 为目标硬件脚手架化跨硬件适配包与验证命令 |
| `$A pkg build-static <packages_dir> --out <dir> --public-url <url>` | 生成或增量合并（`--merge-index`）静态包仓库（适用于 GitHub Pages / Releases） |
| `$A pkg serve-registry` / `publish` / `yank` | 启动可变 HTTP 包仓库、发布包版本、撤回或撤销撤回（`--undo`） |

常用环境变量：`RSINFER_CONFIG`（配置文件路径）、`RSINFER_PKG_CACHE`（下载与解压缓存目录）、`RSINFER_REGISTRY`（前置额外仓库）、`RSINFER_PYTHON`（`deploy/bin/rsinfer` 优先使用的 Python 解释器）。

## 引擎生命周期命令

`A="./deploy/bin/rsinfer"`（或 `uv run python deploy/rsinfer.py` / `<venv>/bin/python deploy/rsinfer.py`）。

| 命令 | 做什么 |
|---|---|
| `$A serve <模型目录> --workspace ./ws` | 从已装包工作区起引擎：前端、调度宿主、一个或多个 worker。默认前台运行；`--detach` 后台运行；`--dry-run` 只写拓扑和配置 |
| `$A status` | 引擎在不在跑、URL、控制面地址、身份、各进程状态、`/health` |
| `$A stop` | 停引擎：给控制面发 SIGTERM 等进程退出，超时 `--timeout`（默认 60 秒）后强制 kill |
| `$A sleep` / `$A wake` | 让出显存 / 恢复权重与状态池（`holder.sleep`） |
| `$A control <命令> ...` | 控制面客户端（`python -m core.control.client`）：`check`、`apply`、`status`、`introspect`、`logs`；热改工作区时传 `--source ./ws` |
| `$A chat "..."` / `$A complete "..."` | 发一个请求（chat 或 completions），流式输出 |
| `$A checkpoint --workspace ./ws --config <目录> --out <目录>` | 按工作区里的模型配方生成随机权重，用于测试 |

**运行目录**（`--run`，默认 `run/rsinfer`）就是一个引擎：拓扑和配置（`topology.json`、`config.json`）、控制面的状态（`control/`）、快照和各进程的日志（`host-a/snapshots/`）、`engine.json`（控制面进程、URL、控制面地址），`--detach` 时还有 `engine.log`。每个命令都靠 `--run` 找到它的引擎；一个运行目录里同时只能有一个引擎，上一个引擎还有进程留着（比如控制面崩了，worker 还在）时 `serve` 也拒绝，先 `stop`。

```sh
uv sync --python 3.12 --extra gpu --extra frontend      # 没有 GPU 的机器用 --extra cpu

$A pkg config set-registry https://open-agent-infra.github.io/rsinfer-packages
$A pkg install qwen38 -w ./ws --mode copy
$A serve /path/to/Qwen3.8-27B --workspace ./ws --detach # 真权重（SM100，完整模型）
$A serve /path/to/Qwen3.8-27B --workspace ./ws --layers 8 --dummy  # 只要前 8 层，dummy 权重
$A status
$A chat "你好"
$A complete "The capital of France is"
$A control apply --source ./ws --dry-run                # 改了工作区：看计划
$A control apply --source ./ws --intent "为什么改"
$A stop
```

和 vLLM、SGLang 的对应：`serve` 的模型目录是位置参数（`vllm serve <model>`），`--served-model-name`、`--host`、`--port` 同名；`--mem-fraction` 是 SGLang 的 `--mem-fraction-static`，`--kv-dtype` 是 `--kv-cache-dtype`。改跑着的引擎是我们自己的事，放在 `control` 下面。

和 `qwen38.py` 比改了的：

- 模型目录从 `--model` 改成位置参数（`--model` 还认）；
- `--bind` 改叫 `--host`，`--name` 改叫 `--served-model-name`（旧名字还认）；`--host` 只管 HTTP（可以给 `0.0.0.0`），控制面和节点代理另由 `--control-host` 定，默认只在本机（2026-11-12：谁连得上控制面谁就能改引擎的代码）；
- `plan` 并进了 `serve --dry-run`，`chat --completion` 改成 `complete`；
- 新增 `--detach`、`--set 键=值`（任何配置键，值按 JSON 解析，解析不了当字符串）、`status`、`stop`、`sleep`、`wake`、`control`。

### 睡和醒（2026-11-11）

`sleep` 是一次变更，把 `holder.sleep` 设成 true：

- worker 把权重换成不占内存的 meta 张量，KV 和 GDN 状态池缩到每种一项，不录 graph；
- 调度器拒绝所有请求，回 400，说引擎睡着了。

`wake` 把它改回 false：从 checkpoint 重新读权重，重建状态池，重录 graph（和 vLLM 第 2 级的 sleep 一样不留权重的副本，`refit` 换过的权重回到 checkpoint）。

4090 D 上 4 层的引擎：21,482 MiB 降到 962 MiB，剩下的是 CUDA 上下文和 kernel 库的工作区。睡 2 秒，醒 3.6 秒，醒来输出和睡前逐字相同。睡着的时候 `tests/gpu/` 的八个文件都能在同一张卡上跑。记录见 [recovery-sleep-cli.md](../doc/evaluations/recovery-sleep-cli.md)。

- 和别的变更一样要求引擎是空的，`sleep` 收 `--wait-empty`、`--force`。
- 醒的时候读权重在暂停期里。执行时限原来是 30 秒，64 层模型在 SM100 上读权重加录 graph 就要 30 秒以上；2026-11-12 起是 `change.execute_timeout_s`（默认 3600 秒）。完整 64 层模型上还没试过。

## 几个参数

`serve` 的参数分组见 `$A serve --help`。


- `--layers N`：只保留模型配置里的前 N 层（具体截层行为由模型包 `recipe.py` / `deploy/models/hf.py` 决定），用于调试或显存不足场景。
- 权重：
  - 默认用模型目录里的 `*.safetensors`，也可以用 `--weights` 指定别的目录；
  - `--dummy`，或者目录里没有权重文件时，用 dummy 权重（`initialize_dummy_weights`）。
- `--tokenizer`：tokenizer 不在模型目录里时用。
- 显存：
  - 状态池由 `core.state.holder` 分：`--mem-fraction`（默认 0.85）；`--max-slots` 可直接指定自动分配 slot 池的槽位数（0 表示按 `holder.state_ratio` 自动分配）；`--kv-dtype` 仅在工作区状态单元声明了 `state.kv.dtype` 或显式传参时下发。
  - `--max-rows`：最多同时跑多少个请求（`batch.max_rows`，也是 `sched.max_batch`）。
  - `--max-context`：一个请求最长多少 token，prompt 加输出（`batch.max_context_len`）。
- `--timeout`（默认 3600 秒）：
  - 启动时等进程签到、等启动变更准备，各用这个时长。单元会在签到之前加载权重，大模型要几分钟。
  - 前端两次响应之间最长的沉默，也是这个时长。
  - 变更的执行时限（`change.execute_timeout_s`，默认 3600 秒）不会比它短：`wake` 在执行阶段重读权重，启动要多久它就可能要多久。给的值超过 3600 时，执行时限跟着放长。
- `--overlap`：一步重叠（`sched.overlap`）。
- `--speculative-algorithm <ALG>`：投机解码算法（`spec.algorithm`），支持内置链式 `eagle`（含 `nextn` 别名）以及由 `model.spec_plugin` 处理的自定义算法；`--speculative-num-steps`、`--speculative-eagle-topk`、`--speculative-num-draft-tokens` 默认 3、1、4。默认关。
- `--disable-radix-cache`：关掉前缀缓存（`alloc.radix_cache = false`）。默认开，同时支持纯 paged KV 模型与混合 slot 状态模型。
- `--gpus 0,1,2,3`：每张卡起一个 worker。每个 worker 跑自己的请求（一个调度域，`sched.domains`）；是否在 rank 之间分片权重与同步通信由模型配方决定。
- `--ranks N`：在一张卡（`--gpu`）或 CPU 上起 N 个 worker，本地试多 rank 用。同一张卡上的 worker 平分 `--mem-fraction`。
- `--gpu`：worker 用哪张卡（物理编号）。不给时取 `CUDA_VISIBLE_DEVICES` 的第一张，没设就是 0。节点代理只按拓扑设卡，所以靠 `CUDA_VISIBLE_DEVICES` 选卡时也是经这里生效。
- `--device cpu`：整个引擎跑在 CPU 上（配合 CPU 兼容的参照算子包与小模型）。
- `--set 键=值`：没有专门参数的配置键，可以重复。

## 历史验证记录（2026-11-09 开发笔记，当时入口为旧版 `deploy/qwen38.py`，模型/GPU 测试现已拆入各独立包）

### CUDA Graph 参数（2026-11-10）

默认 `--cuda-graph off`：worker 在 `torch_eager` 平台上，全部步都是 eager。`auto` 和 `required` 让 worker 用 `cuda_graph` 平台，给 decode 步录图；prefill 和 mixed 步仍然是 eager。

```sh
$A serve /path/to/model --cuda-graph auto
$A serve /path/to/model \
  --cuda-graph required --max-rows 16 --graph-buckets 1 2 4 8 16
```

- `auto`：能录就录；录不了（某个 decode kernel 不可捕获，或者图留下的显存超过 `--graph-memory-bytes`）就走 eager，原因在 worker 日志 `core.plan: {...}` 的 `cuda_graph.reason` 里。`required`：这些情况下启动失败，运行时没有图能装下的 decode 步也被拒绝。CPU 上 `auto` 是 eager，`required` 启动失败。
- `--graph-buckets`：每张图的行数，默认是不超过 `min(--max-rows, 8)` 的 2 的幂；行数更多的步走 eager。`required` 要求最大的桶等于 `--max-rows`，行数多于 8 时要显式列出。
  - 2026-11-11 起，回放的步用 paged attention 时（bf16 加 FlashInfer）默认值不同：SGLang 的档位 1、2、4、8、12，然后每 8 行一档，到 `min(--max-rows, 64)`，并包含这个上限本身。所以 `--max-rows` 不超过 64 时 `required` 不用再显式列桶；超过 64 时更多行的步走 eager，`required` 仍要显式列出包含 `--max-rows` 的桶。上面那条只适用于回放的步还在用固定容量 attention 的情况（fp32、KV 和模型 dtype 不同、没有 FlashInfer）。
- `--graph-memory-bytes`：全部图可以留下的设备显存，默认 1 GiB，来自 `--mem-fraction` 留给激活的那部分；状态池的大小与不开 graph 时相同。实际留下多少在日志的 `cuda_graph.kept_bytes`。
- 回放的 decode 步用的是固定容量的 attention（`kernels.torch_graph`），代价随 `--max-context` 增长而不是随序列的实际长度；4090 D 上 4 层模型，8 行在 4096 时比 eager 快 1.1–1.2 倍，在 16384 时比 eager 慢。eager 的 decode 步仍然用参照实现。数字见 [cuda-graph-review-fixes.md](../doc/evaluations/cuda-graph-review-fixes.md)，设计见 [cuda-graph.md](../doc/specs/cuda-graph.md)。完整 27B 上改过以后还没有重新验收。
- 2026-11-11：bf16 模型在装了 `gpu` extra 的机器上，attention 和 GDN 默认用真 kernel（FlashInfer、Triton），eager 和回放的步是同一套，回放的代价不再随 `--max-context` 增长；上一条只适用于 fp32 或没有 FlashInfer 的情况。FlashInfer 第一次 plan 要编译，`PATH` 上要有 `ninja` 和 CUDA 编译器：用 `uv run` 起，或者把环境的 `bin` 加进 `PATH`。见 [real-kernels-4090d.md](../doc/evaluations/real-kernels-4090d.md)。
- 2026-11-11：有 CUDA 设备时 worker 还会加载 `kernels.cuda`，它在加载时编译一个 C++/CUDA kernel（KV 写入）。一台机器上第一次启动因此多等约一到两分钟（4090 D 约 55 秒，SM100 / CUDA 13 约 123 秒），之后从 `~/.cache/torch_extensions` 加载；和 FlashInfer 一样要求 `PATH` 上有 `ninja` 和 CUDA 编译器。改了它的 C++ 源码以后直接 `control apply` 就行：编译在变更的准备阶段另起进程做，引擎照常服务（2026-11-11 起）。
- 改 `plan.*` 的配置或 kernel 单元的代码会在空引擎上重载 `core.plan` 并重录；范围以 `apply --dry-run` 为准。

### 原 eager 验证记录

- **CPU**（`tests/scenarios/test_m2a.py`，进 CI）：
  - 小随机模型，用 `checkpoint` 写成多模态布局；tokenizer 是 `tests/units/support/tokenizer.py` 生成的真 HF tokenizer。
  - `serve` 起整个引擎，completions、chat 和 `chat` 命令的流式输出，文本都和 HF 的贪心生成逐字相同，开、不开重叠都一样。
- **RTX 4090 D（24 GB），Qwen3.8-27B 的真实结构**，都是手动跑的 `tests/gpu/`：
  - **4 层，worker 栈对照 HF**（`test_qwen38_partial.py`）：用 `checkpoint` 生成的随机权重，7.6 GiB。
    - fp32：3 个 prompt 各贪心 12 个 token，和 HF 全部相同，prefill logits 误差在 1e-3 以内。
    - bf16：12 个 token 也全部相同，prefill logits 的余弦相似度 0.9996。
    - 两种精度下池子大小都由 holder 定。
  - **4 层，整个引擎对照 HF**（`test_qwen38_serve.py`）：
    - 用 Qwen3.6-27B 的真 tokenizer，`serve` 起引擎，经 HTTP 拿到的文本在 fp32 下和 HF 逐字相同，开、不开重叠都一样。
    - bf16 下有一个 prompt 第一个 token 就不同。fp32 下 HF 和我们给出同一个 token，所以这是两个候选 token 太接近、bf16 舍入不同造成的，不是 bug。
  - **8 层，dummy 权重**：用 `serve` 加 `chat`，chat 和 completions 都能跑通。
    - 1001 个 token 的 prefill 用 0.14 秒；
    - 单个请求 decode 每秒约 55 个 token（参照 kernel）；
    - 8 个请求并发（prompt 长度不同，贪心和采样混着）一起完成，共 2.2 秒。
  - **不重启，热加载改动**（RSI）：在跑着的引擎上改工作区，再用 `python -m core.control.client apply --source <工作区>`。
    - 2026-11-09 起，apply 时引擎必须是空的（[empty-apply.md](../doc/specs/empty-apply.md)）。默认有请求时被拒，提示里写着两条命令：`--wait-empty [秒]` 关门、等里面的请求跑完再 apply；`--force` 立刻结束它们再 apply。只改 live 键（如 `sched.overlap`）不受影响。apply 默认只打印摘要，`--json` 打印完整结果。下面"改动期间在跑的请求"的几条是这之前的记录。
    - 重载 `core.sched`、`layers.sampler`，以及改 `sched.overlap` 这个 live 配置：都在 2 秒内提交。改动期间在跑的长请求，输出和不改时逐字相同。
    - 重载 `frontend.detok`：提交成功，但正在进行的 HTTP 请求被断开，回了 500。原因是单元运行时会连同使用者（`frontend.http`）一起重载，HTTP 服务就跟着重启了。这是 `engine/frontend/README.md` 里"还没做"的那一条。
- **注意**：
  - 停引擎（Ctrl-C 或 SIGTERM）在 GPU 上要 60～90 秒，原因还没查。各进程是并行停的（`Supervisor.stop_all`），哪一段最费时，记录在 PR #32 的评论里。
  - 命令行退出时会带走引擎：起子进程时设了 `PR_SET_PDEATHSIG`，就算命令行被 SIGKILL，引擎也会收到 SIGTERM，不会留下占着显存的进程。
  - `checkpoint` 生成 4 层的随机权重要 7.6 GiB 磁盘，跑完记得删掉。
- **完整的 27B 模型**（真权重，SM100，TP1，参照 kernel，eager；2026-11-09，#37）：
  - `tests/gpu/test_qwen38_serve.py`：bf16 和 f32 各 2 passed（开、不开重叠）；f32 下经 HTTP 的文本和 HF 逐字相同。`test_qwen38_partial.py` 2 passed。
  - 常驻 `serve`（bf16，默认参数）：
    - 约 37 秒到 "engine up"（权重已在页缓存里；冷读 `/shared-fs` 会更慢）；
    - holder：`101.36 GiB for states: gdn.slots 334 (47.89 GiB), kv.paged 54753 (53.47 GiB)`，即约 87.6 万个 token 的 KV；GPU 上共用 155992 MiB；
    - `core.plan` 的记录：attention 和 GDN 都是 `reference`（fallback），KV bf16、页 16，conv bf16，temporal f32；
    - prefill 1081 个 token 0.564 秒（约 1900 tok/s）；单个请求 decode 11.9 tok/s（约 84 ms 一个 token）；8 个请求并发、各 128 个 token，一起在 18.0 秒完成，合计 56.9 tok/s。
  - 不停引擎热改（请求生成到一半时 `apply`）：改 `policies.fcfs` 的代码、改 `kernels.reference` 的 `ops.py`、改 `layers.attn` 的代码（连带重载模型、`core.plan`、executor、`core.worker`）、改 `attn.decode_backend`、改 live 键 `sched.overlap`，都在 1.2–1.8 秒内提交。暂停（pause）约 0.09 秒，请求看到的最大 token 间隔 0.21–0.23 秒（平时 0.09 秒），输出和不改时逐字相同。改 `kernels.reference` 以后，backend 在下一步重新解析了 kernel（worker 日志里的 `layers: kernels resolved again`）。改 `state.kv.dtype` 被拒，要求重启引擎。
  - 这次修掉的问题：
    - `--gpu` 不给时，worker 总在 GPU 0 上：节点代理只按拓扑给引擎进程设 `CUDA_VISIBLE_DEVICES`，调用方自己设的被丢掉，同一台机器起两个引擎就挤在同一张卡上。现在 `--gpu` 默认取调用方 `CUDA_VISIBLE_DEVICES` 的第一张卡（`worker_gpu`），没设才是 0。
    - 要求重启引擎时，诊断一律说 "the change touches the framework core"，连 `state.kv.dtype` 这种"会丢在途状态"的情况也这么说（真正的原因在同一个结果的 `plan.notes` 里）。改法要动框架本体（`core.change` 的协调者），另开 PR 到 master（#39），不在这里。
    - 调度宿主在没有请求时重启，引擎就一直不接活（Codex，#37）：worker 只在结果连接换了时补发 `Capacity`，而连接要在写消息时才发现换了，空闲的 worker 不写消息；新调度器等容量，worker 等计划。现在空闲的 worker 每 `worker.announce_every_s`（1 秒）补发一次 `Capacity`。
    - `--model A --tokenizer B` 时丢了模型的结束 token（Codex，#37）：结束 token 只从 tokenizer 目录 B 的配置里读，A 声明的（比如 `[0, 5]`）丢了，模型输出结束符以后还接着生成。现在照 SGLang 从模型目录读（`frontend.model_path`），再并上 tokenizer 自己的。
    - f32 和 HF 对比时，cuDNN 的卷积默认走 TF32，部分模型的首步 logits 差到 8e-3：GPU 测试现在关掉 TF32（`tests/gpu/support.py`）。
    - conv state 默认 bf16（照 SGLang，#35），f32 对比要加 `--conv-dtype f32`；`serve` 新增 `--kv-dtype`、`--ssm-dtype`、`--conv-dtype`。

## 离线 NPU Roofline 报告

`python deploy/rsinfer.py roofline PROFILE --out roofline.html` 接受 msprof 的 op_summary CSV、包含这些 CSV 的导出目录，或含 `groups` 数组的聚合 JSON。浏览器可离线打开 HTML，按算子名、形状、stream 和证据筛选，按单次可省耗时、实测耗时或倍数排序。展开行可查看来源和统计口径。CSV 按文件、设备、stream、算子实例与输入输出规格分组。

默认硬件情景为每 die HBM 1.6 TB/s、INT8 560 TOPS。可用 `--hardware hardware.json` 指定所测硬件，例如 `{"name":"实验配置","hbm_tb_s":1.6,"peak_tops":{"INT8":560}}`。带宽使用十进制单位，矩阵乘加计两个运算。每次调用下界取计算时间与 HBM 时间中的最大值，加速上限等于实测时间除以下界。缺少对应精度峰值时仅估算带宽约束。

聚合组至少包含 `op` 和 `mean_us`。BF16/FP16 MatMul 支持二维权重和可识别的 16×16 分块布局，可从 `input_shapes` 与 `input_types` 建模；也可为任意组提供 `ops`、`hbm_bytes`、`compute_dtype`（均对应一次调用）。融合和通信算子缺证据时保留实测耗时。可选 `--moe-replay DIR` 接受同一负载的 route-balance.json 与 comparison.json，结合 profiling 中的 INT8 专家权重形状，单列各层/行数的最慢 rank 基线中位数与理想下界。该模型只包含活跃专家冷读和专家矩阵乘。传入者需确认回放和 profiling 的模型、权重布局与并行策略一致。
