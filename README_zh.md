# RSInfer-Ascend

**基于 RSInfer 的昇腾推理引擎扩展，面向昇腾运行时、算子和模型接入。**

[English](README.md) · [上游 RSInfer](https://github.com/open-agent-infra/RSInfer) · [快速上手](doc/quickstart_zh.md) · [许可证](LICENSE)

RSInfer-Ascend 将 RSInfer 的模块化推理运行时适配到华为昇腾。仓库的 `engine/` 保留通用调度器、worker、executor 和 Unit 运行机制。昇腾执行能力由 eager 平台和 HCCL 通信适配提供。模型接入与设备算子作为独立包交付，避免把特定模型或硬件算子写进通用引擎核心。

## 仓库内容

- **通用运行时：** RSInfer 微内核、调度、worker、HTTP 前端、Unit 生命周期和在线变更协议。
- **昇腾运行支持：** NPU eager 执行后端与基于 HCCL 的分布式通信。
- **W8A8 MoE 算子包：** `deploy/packages/kernels-w8a8` 提供路由专家和共享专家路径，以及原生 grouped matmul 和 planned 路由实现。
- **Qwen 接入：** 包内提供 Qwen W8A8 模型 Unit 和 checkpoint 权重映射补丁。
- **RSI 评测工具：** checkpoint MoE 回放、算子 Roofline 分析、昇腾调优知识及候选生成来源记录。

算子后端支持显式选择。实验性路径在通过数值校验和代表性设备评测前保持可选。

## 当前验证范围

开发和设备验证面向安装了 CANN、PyTorch 和 `torch_npu` 的昇腾环境。实际兼容性取决于服务器的驱动、固件、CANN、PyTorch 和 `torch_npu` 版本。部署前需按目标环境安装彼此兼容的昇腾软件栈。

一次 A3 工程实测使用真实 checkpoint 权重，在两个 rank 和 HCCL 上验证了部分 W8A8 MoE 层，并对路由与 combine 候选进行了对照。另一次 RSInfer 服务测试使用单张物理卡和纯文本合成 Qwen fixture，输入 12K token、生成 700 token，每物理卡 0.2 请求/秒。这些数据用于研发，不代表多模态 Qwen3.8-Flash-Next 的完整生产性能，也不代表 PD 部署、GPQA 或 MME 结果。现有这些测试没有证明平均 TPOT 达到 9 ms 或 TTFT p50 低于 550 ms。

## 快速上手

使用 Python 3.12 或更新版本，并按所选运行环境安装项目依赖。昇腾环境需要根据服务器软件兼容矩阵单独安装 CANN、PyTorch 和 `torch_npu`。本仓库不会安装或替换系统昇腾驱动与 CANN。

配置包仓库并创建隔离工作区：

```bash
./deploy/bin/rsinfer pkg config set-registry https://open-agent-infra.github.io/rsinfer-packages
./deploy/bin/rsinfer pkg search
./deploy/bin/rsinfer pkg install qwen38 -w ./ws-qwen --mode copy
```

上游 `qwen38` 模型包与昇腾 W8A8 接入各自承担不同职责。按 `deploy/packages/kernels-w8a8/p71/qwen38-w8a8.patch` 中的说明应用模型接入补丁，将本地 `kernels-w8a8` 包安装到工作区，并在启动服务前校验工作区。完整包管理命令见[部署指南](deploy/README.md)和[快速上手指南](doc/quickstart_zh.md)。

使用准备好的模型工作区启动引擎：

```bash
./deploy/bin/rsinfer serve /path/to/model --workspace ./ws-qwen --device npu
./deploy/bin/rsinfer status
```

CPU 本地环境和通用 RSInfer 工作流见[快速上手](doc/quickstart_zh.md)。CUDA/GPU 安装指南不能代替昇腾软件栈安装说明。

## 验证

运行 CPU 侧 W8A8 worker 和候选契约测试：

```bash
.venv/bin/python -m pytest tests/units/pkg/test_w8a8_worker.py tests/units/pkg/test_p71_device_candidate.py
```

查看在昇腾 rank 上回放 checkpoint MoE 层的命令：

```bash
python doc/evaluations/checkpoint_moe_replay.py --help
```

回放使用 checkpoint 权重和按随机种子生成的合成激活，可验证层级行为和耗时，不能替代完整模型质量或端到端服务 SLO 评测。NPU 测试依赖昇腾运行时，只应在分配给实验的设备上执行。

## 目录结构

```text
engine/                         RSInfer 通用运行时与昇腾平台适配
deploy/packages/kernels-w8a8/   昇腾 W8A8 算子包及 Qwen 接入补丁
deploy/pkg/                     包和工作区管理
doc/evaluations/                回放、基准、Roofline 和分析工具
tests/                          CPU 契约与运行时测试
```

## 贡献指南

模型 checkpoint 语义放在模型包，可复用昇腾算子放在硬件算子包。新增快路径应明确支持的形状和 dtype，保留参考实现，并提供数值对照证据。层级算子数据和端到端服务数据应分别报告。

## 许可证

Apache-2.0，详见 [LICENSE](LICENSE)。
