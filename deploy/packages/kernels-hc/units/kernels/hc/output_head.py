"""Qwen4Exp final HC mixer over a materialized post-MLP residual."""

import torch
import torch.nn.functional as F


def output_logits(residual, norm, down, up, lm_head, streams, eps):
    grouped = residual.unflatten(-1, (streams, lm_head.shape[1])).float()
    normalized = grouped * (grouped.square().mean(-1, keepdim=True) + eps).rsqrt()
    x = (normalized.flatten(-2) * (1 + norm.float())).to(residual.dtype)
    low = F.silu(F.linear(x, down).float() / streams).to(x.dtype)
    gate = F.linear(low, up).float().sigmoid()
    hidden = (x.float() * gate).unflatten(-1, (streams, -1)).mean(-2).to(x.dtype)
    return F.linear(hidden, lm_head).float()
