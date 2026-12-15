# Qwen3.8 W8A8 MTP 双并发实测 · DP79

2026-12-15 八卡，双 TP4、EP8，三枚草稿。两条独立请求 business-00000、business-00001 各 12000 输入、15 图、700 输出。同进程先串行、并发各预热 128 输出，再按下表顺序测试。客户端按首尾 token 间 699 个间隔计算 TPOT。

|轮次|A / B TPOT（ms/token）|A / B 首词（秒）|重叠步|整批秒|
|---|---|---|---:|---:|
|串行对照|10.118254 / 9.763253|14.520 / 14.133|0|42.553921|
|并发 1|10.047836 / 9.752297|22.845 / 22.319|248|29.870608|
|并发 2|10.027291 / 9.737518|22.858 / 22.332|248|29.869063|
|并发 3|10.028611 / 9.747651|22.814 / 22.288|248|29.825538|

并发均值 **9.890201 ms/token**，最慢 **10.047836**。三轮各 255/248 步，A 仍高于 10。两条正文分别与串行及 DUAL14 的 SHA-256 相同，无乱码或异常重复，未评估业务精度。初始 DUAL14 两轮均值 11.556，最慢 12.193。版本间负载相同，测试轮数不同。

## 复现

这是固定双请求场景的实验源码。以 [GT05](../qwen38-w8a8-gt05/) 已装工作区为起点，复制到独立目录，先确认 GT05 的 14 个文件，再按相对路径覆盖本目录 overlay 内的 9 个文件。不要叠加 GT05 下的 experiments。两个版本的锁文件相同。逐文件校验见 [sha256.json](sha256.json)，使用 LF。已验证重建后的 258 个引擎文件与 DP79 实测工作区逐字节一致。

调度器和执行器在独立分域前的预填阶段分别处理各请求的前 4096 个位置，再由两个 TP4 域各处理 512 的分块，尾块 224。各请求在所属域连续解码，专家通信覆盖八秩。优化包括草稿位置编码复用、页表与有限性检查合并、周期参考图、融合贪心接受判定和去除全真专家掩码。保留独立抽检，DP75 共 2304 项、DP71 和 TV40 各 168 项。

限固定请求、固定归属、无迁移、无取消、禁用前缀缓存。涉及状态、图和通信，须独立部署。实测环境已安装对应 NPU 算子、运行库与权重。模型探针以排他创建方式写入容器目录 `/run/rsinfer-tpot13/tune-1214/trace`，须预先提供空的可写目录。指定独立 WORKSPACE、MODEL 和 RUN_DIR 后，从仓库根目录运行以下命令。

```sh
python deploy/rsinfer.py serve "$MODEL" --workspace "$WORKSPACE" --device npu \
  --gpus 0,1,2,3,4,5,6,7 --host 127.0.0.1 --control-host 127.0.0.1 --port 28600 \
  --run "$RUN_DIR" --cuda-graph off --qwen-expert-parallel --disable-radix-cache \
  --max-slots 8 --mem-fraction 0.716 --set sched.token_budget=1024 \
  --set sched.overlap=true --set sched.max_batch=2 --proc-tunables '{"ipc.shm_capacity":268435456}' \
  --max-rows 8 --max-context 16384 --set qwen4exp.backend=auto \
  --set qwen4exp.qsa_native=true --set qwen4exp.qsa_batch_kernel=true \
  --set qsa.w8a8_projections=true --set qsa.packed_projections=false \
  --set w8a8.p71_mode=baseline --set w8a8.grouped_experts=true \
  --speculative-algorithm eagle --speculative-num-steps 3 --speculative-num-draft-tokens 4 \
  --set spec.multimodal=true --set sched.trace_acceptance=true --set gdn.aligned_verify=true \
  --set gdn.aligned_decode=true --set qwen4exp.qsa_metadata_fast=true \
  --set qwen4exp.qsa_gate_fused=true --detach
```

本地记录位于 `.runs/qwen38-w8a8-tpot13/profile-priority/tune-1214/next/`。运行产物不入库。

- dp79-workspace.tgz SHA-256 为 2212a978f9f009b78d545f8f224872cac1a2e8ee37fac369f73b2e8c6bbb2387
- dp79-evidence.tgz SHA-256 为 60408cba39d3b2eaa9b311108547506b977d93ec55d831e11e1afa44a41615a6
