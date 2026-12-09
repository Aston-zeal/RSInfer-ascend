# RSInfer 快速上手、包管理与热更新实操指南

[English](quickstart.md) | [简体中文](quickstart_zh.md)

本文面向刚拿到仓库的开发者，演示如何基于裸核心 RSInfer 安装模块化模型/特性包、拉起 OpenAI 兼容服务、体验**不重启热改配置与单元代码**，并将 RSI 改动导出为新版包发布。完整命令参数见 [deploy/README.md](../deploy/README.md) 与 [.claude/skills/rsinfer-packages/SKILL.md](../.claude/skills/rsinfer-packages/SKILL.md)。

## 1. 环境与包仓库准备

激活 Python 3.12+ 环境（或运行 `uv sync --python 3.12 --extra cpu` / `--extra gpu`），然后配置包仓库地址：

```bash
source /path/to/venv/bin/activate

# 配置公开静态包仓库（或自建 HTTP / 本地目录仓库）
./deploy/bin/rsinfer pkg config set-registry https://open-agent-infra.github.io/rsinfer-packages

# 搜索可用模型、算子库、状态、层与特性包
./deploy/bin/rsinfer pkg search
./deploy/bin/rsinfer pkg info qwen38
```

`./deploy/bin/rsinfer` 会按 `RSINFER_PYTHON` → 当前 `$VIRTUAL_ENV`/`$CONDA_PREFIX` → 仓库 `.venv` → `uv` 顺序自动选择 Python（也可直接运行 `python deploy/rsinfer.py`）。

## 2. 安装包到工作区并校验

按需将模型包和可选特性（如 `hicache`）安装到工作区。若打算原地热改单元代码（RSI），请加 `--mode copy`；默认 `--mode symlink` 会以只读符号链接共享缓存。

```bash
# 单卡 Qwen3.8 + HiCache（自动解析并安装推荐 GPU 算子包）
./deploy/bin/rsinfer pkg install qwen38 hicache -w ./ws-qwen --mode copy

# 若在 CPU 环境或只用纯 PyTorch 参照实现（跳过推荐 GPU 算子包）：
# ./deploy/bin/rsinfer pkg install qwen38 -w ./ws-qwen-cpu --no-recommends --mode copy

# 若部署 4×SM100 DeepSeek-V4.1-Flash（DS1017）：
# ./deploy/bin/rsinfer pkg install ds1017 -w ./ws-ds --mode copy

# 运行 Gate 0–2 校验（目录布局、静态清单/导入规则、pyright）
./deploy/bin/rsinfer pkg verify -w ./ws-qwen --pyright
```

## 3. 启动服务与发送请求

```bash
# 后台启动（默认 GPU 0、端口 8000、运行目录 run/rsinfer）
./deploy/bin/rsinfer serve /path/to/Qwen3.8-27B \
  --workspace ./ws-qwen \
  --cuda-graph auto \
  --hicache-size 2 \
  --detach

# 4×SM100 DS1017（DP4/EP4）：
# ./deploy/bin/rsinfer serve /path/to/DeepSeek-V4.1-Flash-1017 \
#   --workspace ./ws-ds --gpus 0,1,2,3 --cuda-graph auto --detach

# 查看引擎进程、HTTP / 控制面地址、系统身份与健康状态
./deploy/bin/rsinfer status

# 流式对话与补全
./deploy/bin/rsinfer chat "用三句话介绍一下什么是推理引擎热更新。" --max-tokens 128
./deploy/bin/rsinfer complete "The capital of France is" --max-tokens 32
```

也可直接调用标准 OpenAI 兼容 HTTP API（`/v1/models`、`/v1/chat/completions`、`/v1/completions`）：

```bash
curl -s http://127.0.0.1:8000/v1/models

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"17 * 23 = ?"}],"max_tokens":32,"temperature":0}'
```

若需要生成小尺寸随机权重用于 CPU 或冒烟测试：

```bash
./deploy/bin/rsinfer checkpoint --workspace ./ws-qwen --config /path/to/config-dir --layers 2 --out ./rand-ckpt --device cpu
```

## 4. 在跑着的引擎上热变更（`control apply`）

修改 `./ws-qwen/engine/` 下的单元代码或配置时，控制面会自动推导最小影响面，只重载受影响单元，**无需重启进程，也不丢失权重与 KV 缓存**。

### 4.1 查看运行态拓扑与变更历史

```bash
./deploy/bin/rsinfer control status
./deploy/bin/rsinfer control logs
./deploy/bin/rsinfer control introspect | less
```

### 4.2 热改实时配置项

```bash
./deploy/bin/rsinfer control apply --config '{"sched.overlap": false}' --dry-run
./deploy/bin/rsinfer control apply --config '{"sched.overlap": false}' --intent "disable overlap"
./deploy/bin/rsinfer control apply --config '{"sched.overlap": true}' --intent "restore overlap"
```

### 4.3 热改调度策略代码并检查进程日志

调度策略单元（`./ws-qwen/engine/policies/fcfs/unit.py`）运行在 `sched-0` 进程里，热重载只需 1–2 秒，不影响 GPU worker 的权重与 CUDA Graph。

**第 1 步：给 `Fcfs.order` 加一行 stderr 日志**

```bash
python - <<'PY'
from pathlib import Path
p = Path("ws-qwen/engine/policies/fcfs/unit.py")
s = p.read_text()
s = s.replace(
    "class Fcfs:\n    def order(self, waiting: Sequence[Candidate]) -> list[int]:\n",
    "import sys\n\n\nclass Fcfs:\n    def order(self, waiting: Sequence[Candidate]) -> list[int]:\n"
    "        if waiting:\n"
    "            print(f'[hot-reload-demo] ordering {len(waiting)} req(s)', file=sys.stderr, flush=True)\n",
)
p.write_text(s)
PY
```

**第 2 步：静态检查 → 预演计划 → 热应用**

```bash
./deploy/bin/rsinfer control check --source ./ws-qwen
./deploy/bin/rsinfer control apply --source ./ws-qwen --dry-run
./deploy/bin/rsinfer control apply --source ./ws-qwen --intent "demo fcfs hot reload"
```

**第 3 步：发请求并核对日志**

进程日志位于 `<run>/host-a/snapshots/.run/<role>-<index>-<seq>/log`：

```bash
./deploy/bin/rsinfer chat "Hello!" --max-tokens 16
grep "hot-reload-demo" run/rsinfer/host-a/snapshots/.run/sched-0-*/log | tail -n 5
```

**第 4 步：查看本地修改、导出新版包或一键回退**

```bash
# 查看工作区里哪些已安装包被修改过
./deploy/bin/rsinfer pkg status -w ./ws-qwen

# 将修改后的包导出为独立版本目录，供后续 `pkg publish` 发布
./deploy/bin/rsinfer pkg export policy-fcfs -w ./ws-qwen -o ./dist/policy-fcfs-v2 --version 0.2.0

# 或者丢弃本地修改恢复到锁文件版本并热回退：
./deploy/bin/rsinfer pkg sync -w ./ws-qwen --force-overwrite
./deploy/bin/rsinfer control apply --source ./ws-qwen --intent "revert demo"
```

### 4.4 在途请求与框架边界

- 有在途请求时，除纯 live 配置键外默认拒绝 `apply`；可加 `--wait-empty [SECONDS]` 平滑排空或 `--force` 立即中止在途请求。
- 修改 [engine/framework.toml](../engine/framework.toml) 列出的框架核心模块会返回 `escalate.restart_engine`（需重启）；其余业务单元均支持热改。详见 [.claude/skills/rsinfer/SKILL.md](../.claude/skills/rsinfer/SKILL.md)。

## 5. 休眠、唤醒与停止

```bash
# 释放 GPU 显存，保留控制面
./deploy/bin/rsinfer sleep --wait-empty

# 重新装载权重并恢复服务
./deploy/bin/rsinfer wake

# 停止引擎及全部进程
./deploy/bin/rsinfer stop
```
