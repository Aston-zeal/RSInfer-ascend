# Qwen4Exp 模型热更新后 PLE 重复声明，回滚未恢复服务

2026-12-12，Codex。状态为未修。复现于含本地变更的工作区，基线提交为 `3b80cb2`，变更前运行身份为 `f4e7615c3a1b203f`。

## 环境和复现

1. 使用含 PLE 的 48 层 Qwen4Exp W8A8 模型，在 Ascend eager 上启动 EP16，关闭 MTP，预热 8 token 后请求 32 token，确认完成原因是 length。实验使用 IDAR_ENABLED=1 和 IDAR_MIN_RATIO=0.3。
2. 在工作区副本中仅修改 `engine/models/qwen4exp/model.py`。在 `_all_weights` 权重代次改变时重置字典，在 `_mix` 中按层权重映射的身份和分支缓存 down、inject 两块权重的拼接结果。保持状态声明和配置不变。
3. 等待引擎空闲后执行第二条命令。

```bash
python deploy/rsinfer.py serve "$MODEL" --workspace "$WORKSPACE" --device npu \
  --gpus 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --run "$RUN" \
  --cuda-graph off --qwen-expert-parallel --disable-radix-cache --max-slots 32 \
  --mem-fraction 0.85 --proc-tunables '{"ipc.shm_capacity":268435456}' \
  --max-rows 32 --max-context 16384 --set qwen4exp.backend=auto \
  --set qwen4exp.qsa_native=true --set qwen4exp.qsa_batch_kernel=true \
  --set qsa.w8a8_projections=true --set qsa.packed_projections=false \
  --set w8a8.p71_mode=baseline --set w8a8.grouped_experts=true --detach
python deploy/rsinfer.py control apply --source "$CACHED" --run "$RUN" --wait-empty 600 --intent hc-B
```

## 现象和预期

控制器报告 `change.recovery_required`。回滚后 models.qwen4exp 仍为 FAILED，异常为 `ValueError: PLE slot declarations may only be installed once`。core.plan、core.worker、executors.pytorch 处于 PENDING。控制器要求重启。保留的错误尾部能确认回滚失败，不能确定首次更新失败的全部原因。

[模型初始化](../../deploy/packages/qwen4exp/units/models/qwen4exp/model.py#L150)会重新声明 PLE。[状态池](../../deploy/packages/qwen4exp/units/state/qwen4exp_ple.py#L31)在已有层时拒绝重复声明。预期不兼容的更新在改动运行状态前被拒绝，或失败时能恢复可服务的旧单元。建议回归覆盖无状态布局变更的模型重载、反向重载、不同布局拒绝和旧引擎后续请求。

## 绕行

停止专属实验进程并恢复参考服务。后续使用独立冷启动副本，在预填充阶段选择是否读取缓存，八次 32 token 请求均完成且输出一致。未再尝试热重载，尚未验证修复。
