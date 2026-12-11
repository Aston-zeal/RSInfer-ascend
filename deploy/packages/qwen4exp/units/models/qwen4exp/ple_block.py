"""Causal PLE residual injection before a Qwen4Exp decoder layer."""

import torch
import torch.nn.functional as F

from .ple_table import PLETable


class PLEBlock:
    def __init__(self, checkpoint, layer, text, read_weight):
        self.table = PLETable(checkpoint, layer)
        self.h = text["hidden_size"]
        self.hc = text["hc_count"]
        self.eps = text["rms_norm_eps"]
        self.weights = {
            name: read_weight("ple." + name + ".weight").bfloat16()
            for name in (
                "conv1d",
                "norm_key",
                "norm_query",
                "norm_conv",
                "value_proj",
                "key_proj",
            )
        }

    def initial_state(self):
        conv = self.weights["conv1d"]
        memory = conv.new_zeros(
            (1, self.h * self.hc, (conv.shape[-1] - 1) * self.table.order)
        )
        return (), memory

    def _normalize(self, x, weight):
        groups = x.reshape(1, self.hc, self.h).float()
        return (
            groups
            * (groups.square().mean(-1, keepdim=True) + self.eps).rsqrt()
            * (1 + weight.reshape(self.hc, self.h).float())
        ).to(x.dtype)

    def forward(self, residuals, tokens, state):
        """The suffix and dilated convolution buffer are owned by the incoming request."""
        if residuals.shape != (len(tokens), self.h * self.hc):
            raise ValueError("PLE residuals must contain one HC row per token")
        suffix, memory = state
        embeddings, next_suffix = self.table.lookup(tokens, suffix)
        w = self.weights
        rows = embeddings.to(residuals.device, residuals.dtype)
        output = []
        for row, residual in zip(rows.split(1), residuals.split(1), strict=True):
            k = self._normalize(F.linear(row, w["key_proj"]), w["norm_key"])
            q = self._normalize(residual, w["norm_query"])
            dot = (q * k).sum(-1, keepdim=True) / self.h**0.5
            gate = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()
            value = gate * F.linear(row, w["value_proj"]).unsqueeze(1)
            norm = self._normalize(value, w["norm_conv"]).reshape(1, -1, 1)
            window = torch.cat((memory, norm), dim=-1)
            out = F.silu(
                F.conv1d(
                    window,
                    w["conv1d"],
                    dilation=self.table.order,
                    groups=self.h * self.hc,
                )
            )
            memory = window[:, :, 1:]
            output.append(residual + (value.flatten(1) + out.flatten(1)))
        return torch.cat(output), (next_suffix, memory)
