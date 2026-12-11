# RSInfer-Ascend

**An Ascend-focused extension of [RSInfer](https://github.com/open-agent-infra/RSInfer), an RSI-native inference engine.**

[简体中文](README_zh.md) · [Upstream RSInfer](https://github.com/open-agent-infra/RSInfer) · [Quick start](doc/quickstart.md) · [License](LICENSE)

RSInfer-Ascend adapts RSInfer's modular inference runtime to Huawei Ascend. The repository keeps the generic scheduler, worker, executor, and unit runtime in `engine/`. Ascend execution support is provided through the eager platform and HCCL communication adapter. Model integration and device kernels are packaged separately, so hardware-specific code does not become a model-specific engine core.

## What is here

- **Generic runtime:** the RSInfer microkernel, scheduling, workers, HTTP frontend, unit lifecycle, and live change protocol.
- **Ascend runtime support:** eager NPU execution and distributed collectives through HCCL.
- **W8A8 MoE kernel package:** `deploy/packages/kernels-w8a8` implements routed and shared W8A8 expert paths, with native grouped matmul and planned routing options.
- **Qwen integration:** the package includes an integration patch for Qwen W8A8 model units and checkpoint weight mapping.
- **RSI evaluation utilities:** checkpoint MoE replay, operator roofline analysis, tuning knowledge, and generated candidate provenance.

The package uses explicit backend modes. Experimental paths remain opt-in until they pass correctness checks and representative device benchmarks.

## Status and benchmark scope

Development and validation target Ascend hardware with CANN, PyTorch, and `torch_npu`. Exact compatibility depends on the installed driver, firmware, CANN, PyTorch, and `torch_npu` versions. Install a mutually compatible Ascend software stack before running NPU tests.

An A3 engineering run validated selected W8A8 MoE layers using real checkpoint weights on two ranks and HCCL, then compared candidate routing and combine paths. A separate RSInfer service test on one physical card used a synthetic text-only Qwen fixture with a 12K-token prompt, 700 generated tokens, and 0.2 requests/s per physical card. These measurements are development evidence, not a production benchmark for multimodal Qwen3.8-Flash-Next, a PD deployment, GPQA, or MME. The 9 ms TPOT and 550 ms TTFT targets have not been demonstrated by those tests.

## Quick start

Use Python 3.12 or newer and install the project dependencies required by the selected runtime. On Ascend, follow the compatibility matrix for your host to install CANN, PyTorch, and `torch_npu`. This repository does not install or replace the system Ascend driver/CANN stack.

Configure the package registry and create an isolated workspace:

```bash
./deploy/bin/rsinfer pkg config set-registry https://open-agent-infra.github.io/rsinfer-packages
./deploy/bin/rsinfer pkg search
./deploy/bin/rsinfer pkg install qwen38 -w ./ws-qwen --mode copy
```

The upstream `qwen38` package and the Ascend W8A8 integration have separate roles. Apply the integration patch documented in `deploy/packages/kernels-w8a8/p71/qwen38-w8a8.patch`, install the local `kernels-w8a8` package into the workspace, and verify the workspace before serving. Package commands and workspace options are described in [the deployment guide](deploy/README.md) and [quick-start guide](doc/quickstart.md).

Start an engine using the prepared model workspace:

```bash
./deploy/bin/rsinfer serve /path/to/model --workspace ./ws-qwen --device npu
./deploy/bin/rsinfer status
```

For local CPU setup and general RSInfer workflows, see [Quick Start](doc/quickstart.md). Do not use a CUDA/GPU setup guide as an Ascend software installation guide.

## Validation

Run the CPU-side W8A8 worker and candidate contract tests:

```bash
.venv/bin/python -m pytest tests/units/pkg/test_w8a8_worker.py tests/units/pkg/test_p71_device_candidate.py
```

Replay selected indexed checkpoint MoE layers on Ascend ranks:

```bash
python doc/evaluations/checkpoint_moe_replay.py --help
```

The replay uses seeded synthetic activations with checkpoint weights. It validates layer-level behavior and timing, not full-model quality or end-to-end service SLOs. NPU tests require the Ascend runtime and should only be run on devices allocated for the experiment.

## Project layout

```text
engine/                         Generic RSInfer runtime and Ascend platform adapter
deploy/packages/kernels-w8a8/   Ascend W8A8 operator package and Qwen integration
deploy/pkg/                     Package and workspace management
doc/evaluations/                Replay, benchmarking, roofline, and analysis tools
tests/                          CPU contracts and runtime tests
```

## Contributing

Keep model-specific checkpoint semantics in model packages and reusable Ascend kernels in hardware packages. New fast paths should declare their supported shapes and dtypes, preserve a reference implementation, and include numerical comparison evidence. Report isolated operator measurements separately from end-to-end serving results.

## License

Apache-2.0. See [LICENSE](LICENSE).
