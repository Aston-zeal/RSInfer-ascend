"""Qwen4Exp routed and shared MoE orchestration with explicit quantization boundaries."""

from __future__ import annotations

from typing import Any, Mapping

import torch


class MoeLayer:
    def __init__(self, catalog: Any, text: Any) -> None:
        self.catalog, self.text = catalog, text

    def forward(self, x: torch.Tensor, weights: Mapping[str, torch.Tensor], *, group: Any = None,
                expert_start: int = 0) -> torch.Tensor:
        text = self.text
        ids, probs = self.catalog.call(
            "qwen4exp.route@1", {"hidden": text.hidden, "experts": text.experts},
            x, weights["mlp.gate.weight"], text.top_k, text.norm_topk_prob,
        )
        gate_up, down = weights["mlp.experts.gate_up"], weights["mlp.experts.down"]
        if group is not None:
            local = ids - expert_start
            ids = torch.where((local >= 0) & (local < gate_up.shape[0]), local, -1)
        if gate_up.dtype == torch.int8:
            tokens, scales = self.catalog.call("qwen4exp.dynamic_quant@1", {"hidden": text.hidden}, x)
            banks = {
                "gate": gate_up[:, :text.expert_inner],
                "up": gate_up[:, text.expert_inner:],
                "down": down,
                **{name: weights["mlp.experts." + name] for name in ("gate_scales", "up_scales", "down_scales")},
            }
            active = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
            routed, _ = self.catalog.call(
                "moe.w8a8_experts@1", {"tokens": x.shape[0], "width": text.hidden},
                tokens, scales.flatten(), ids, probs, active, banks,
            )
        else:
            routed = self.catalog.call(
                "qwen4exp.float_moe@1", {"hidden": text.hidden, "experts": gate_up.shape[0]},
                x, gate_up, down, ids, probs,
            )
        if group is not None:
            routed = group.reduce(routed.float())
        shared = self.catalog.call(
            "qwen4exp.shared_float@1", {"hidden": text.hidden}, x,
            weights["mlp.shared_expert.gate_proj.weight"], weights["mlp.shared_expert.up_proj.weight"],
            weights["mlp.shared_expert.down_proj.weight"], weights["mlp.shared_expert_gate.weight"],
        )
        return (routed.float() + shared).to(x.dtype)
