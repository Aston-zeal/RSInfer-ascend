"""Single-request linear-attention decode over the post-PLE residual of a Qwen4Exp block."""

import torch
import torch.nn.functional as F


class ResidualBlock:
    def __init__(self, catalog, text, read_weight, experts):
        """read_weight resolves layer-relative checkpoint names; experts applies routed and shared MLP."""
        self.streams = text["hc_count"]
        self.eps = text["rms_norm_eps"]

        def reference(name):
            return catalog.resolve(catalog.select(name, {}, "reference").solution)

        self.mix = reference("hc.mix@1")
        self.combine = reference("hc.combine@1")
        self.experts = experts
        self.banks = []
        for branch in ("attn", "mlp"):
            prefix = branch + "_hyper_connection."
            norm, up, down, inject = [
                read_weight(prefix + name + ".weight").bfloat16()
                for name in (
                    "hc_norm",
                    "input_mix_weight_up",
                    "input_mix_weight_down",
                    "block_inject_weight",
                )
            ]
            self.banks.append((norm, up, torch.cat((down, inject))))

    def finish(self, residual, out, injection):
        combined = self.combine(residual, out, injection, self.streams)
        mlp, _, injection = self.mix(combined, *self.banks[1], self.streams, self.eps)
        return self.combine(
            combined, self.experts(mlp.float()).to(out.dtype), injection, self.streams
        )


class SparseDecodeBlock(ResidualBlock):
    def __init__(self, catalog, text, read_weight, experts, project=None):
        from .sparse_attention import SparseAttention

        super().__init__(catalog, text, read_weight, experts)
        self.attention = SparseAttention(text, read_weight, project)

    def initial_state(self, capacity):
        return self.attention.initial_state(capacity)

    def step(self, residual, state, position, reuse_groups=None):
        x, _, injection = self.mix(residual, *self.banks[0], self.streams, self.eps)
        out, groups = self.attention.step(x, position, state, reuse_groups=reuse_groups)
        return self.finish(residual, out, injection), groups


class LinearDecodeBlock(ResidualBlock):
    def __init__(self, catalog, text, read_weight, experts):
        super().__init__(catalog, text, read_weight, experts)
        self.v_heads = text["linear_num_value_heads"]
        self.dim = text["linear_key_head_dim"]
        if text["linear_value_head_dim"] != self.dim:
            raise ValueError(
                "this decode path requires equal key and value head widths"
            )

        self.recur = catalog.resolve(
            catalog.select("gdn.packed_decode@1", {}, "reference").solution
        )
        self.norm = catalog.resolve(
            catalog.select("norm.rms_gated@1", {}, "reference").solution
        )
        self.g = {
            name: read_weight("linear_attn." + name + ".weight").bfloat16()
            for name in (
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_a",
                "in_proj_b",
                "conv1d",
                "norm",
                "out_proj",
            )
        }
        self.log = read_weight("linear_attn.A_log").float()
        self.bias = read_weight("linear_attn.dt_bias").bfloat16()
        self.conv = self.g["conv1d"].squeeze(1)
        self.slot = torch.zeros(1, dtype=torch.long, device=self.conv.device)

    def initial_state(self):
        history = self.conv.new_zeros((1, self.conv.shape[0], self.conv.shape[1] - 1))
        recurrent = self.log.new_zeros((1, self.v_heads, self.dim, self.dim))
        return history, recurrent

    def step(self, residual, state):
        """The caller owns a separate convolution history and mutable recurrent state per request."""
        if residual.ndim != 2 or residual.shape[0] != 1:
            raise ValueError("expected one post-PLE token row")
        history, recurrent = state
        x, _, injection = self.mix(residual, *self.banks[0], self.streams, self.eps)
        qkv, z, a, b = (
            F.linear(x, self.g[key])
            for key in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")
        )
        window = torch.cat((history, qkv.unsqueeze(-1)), dim=-1)
        mixed = F.silu((window.float() * self.conv.float()).sum(-1)).to(x.dtype)
        rec = self.recur(
            mixed,
            a,
            b,
            self.log,
            self.bias,
            self.dim**-0.5,
            recurrent,
            self.slot,
            self.v_heads,
            self.dim,
        )
        normalized = self.norm(
            rec.reshape(-1, self.dim),
            self.g["norm"],
            None,
            z.reshape(-1, self.dim),
            self.eps,
        )
        out = F.linear(normalized.reshape(1, -1), self.g["out_proj"])
        return self.finish(residual, out, injection), (window[:, :, 1:], recurrent)
