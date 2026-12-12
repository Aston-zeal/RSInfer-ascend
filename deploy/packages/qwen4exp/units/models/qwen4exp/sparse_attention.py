"""Reference one-request QSA with bounded causal state and image-aware rotary positions."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .positions import apply_rotary, rotary_table


def checkpoint_projections(read_weight):
    """Bind symmetric checkpoint weights once for the NPU W8A8 decode path."""
    from importlib import import_module

    bank = {}
    for suffix in ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj"):
        name = "self_attn." + suffix
        weight = read_weight(name + ".weight")
        scale = read_weight(name + ".weight_scale").flatten().float()
        offset = read_weight(name + ".weight_offset")
        if (
            weight.dtype != torch.int8
            or scale.numel() != weight.shape[0]
            or offset.count_nonzero().item()
        ):
            raise ValueError(f"expected symmetric W8A8 projection {name}")
        bank[name] = weight.T.contiguous(), scale

    if bank["self_attn.q_proj"][0].device.type == "cpu":

        def cpu_project(name, x):
            values = x.float()
            scale = values.abs().amax(-1, keepdim=True) / 127
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            quant = (values / scale).round().clamp(-127, 127).int()
            matrix, weight_scale = bank[name]
            return ((quant @ matrix.int()).float() * scale * weight_scale).to(x.dtype)

        return cpu_project

    torch_npu = import_module("torch_npu")

    def project(name, x):
        q, step = torch_npu.npu_dynamic_quant(x)
        weight, scale = bank[name]
        return torch_npu.npu_quant_matmul(
            q, weight, scale, pertoken_scale=step, output_dtype=x.dtype
        )

    return project


@dataclass
class SparseState:
    key: torch.Tensor
    value: torch.Tensor
    raw_group: torch.Tensor
    compressed: torch.Tensor
    first_position: torch.Tensor
    length: int = 0


class SparseAttention:
    def __init__(self, text, read_weight, project=None):
        """project(name, x) applies the named checkpoint W8A8 projection to BF16 rows."""
        self.h = text["num_attention_heads"]
        self.kv = text["num_key_value_heads"]
        self.d = text["head_dim"]
        self.idim = text["indexer_head_dim"]
        self.ih = text["indexer_n_heads"]
        self.ratio = text["indexer_compress_ratio"]
        budget = text["indexer_budget"]
        if (
            self.ratio <= 0
            or text["indexer_kv_heads"] != 1
            or self.h % self.kv
            or budget < self.ratio
            or budget % self.ratio
        ):
            raise ValueError("unsupported grouped indexer or attention layout")
        self.max_groups = budget // self.ratio
        self.rope = text["rope_parameters"]
        self.eps = text["rms_norm_eps"]
        self.project = (
            project if project is not None else checkpoint_projections(read_weight)
        )
        self.qnorm, self.knorm, self.iqnorm, self.iknorm = [
            read_weight("self_attn." + k + ".weight")
            for k in ("q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm")
        ]

        # Checkpoint projections emit BF16 even when RMSNorm weights are FP32.
        self.cache_dtype = torch.bfloat16 if project is None else self.knorm.dtype

    def initial_state(self, capacity):
        if capacity < 1:
            raise ValueError("empty sequence capacity")
        key = self.knorm.new_empty((capacity, self.kv, self.d), dtype=self.cache_dtype)
        return SparseState(
            key,
            torch.empty_like(key),
            self.iknorm.new_empty((self.ratio, self.idim)),
            self.iknorm.new_empty((capacity // self.ratio, self.idim)),
            torch.empty((3, 1), dtype=torch.long, device=key.device),
        )

    def rotated(self, x, gamma, pos):
        v = x.float()
        normalized = (
            v
            * (v.square().mean(-1, keepdim=True) + self.eps).rsqrt()
            * (1 + gamma.float())
        ).to(x.dtype)
        return apply_rotary(normalized, rotary_table(pos, self.d, self.rope, x.dtype))

    def step(self, x, position, state, *, reuse_groups=None):
        n = state.length
        if (
            x.ndim != 2
            or x.shape[0] != 1
            or position.shape != (3, 1)
            or n >= len(state.key)
        ):
            raise ValueError("expected one token fitting request capacity")
        q, gate = (
            self.project("self_attn.q_proj", x)
            .reshape(1, self.h, 2 * self.d)
            .chunk(2, dim=-1)
        )
        q = self.rotated(q, self.qnorm, position)
        key = self.rotated(
            self.project("self_attn.k_proj", x).reshape(1, self.kv, self.d),
            self.knorm,
            position,
        )
        value = self.project("self_attn.v_proj", x).reshape(1, self.kv, self.d)
        iq, ik = self.project("self_attn.indexer.index_qk_proj", x).split(
            (self.ih * self.idim, self.idim), dim=-1
        )
        off = n % self.ratio
        if not off:
            state.first_position.copy_(position)
        state.raw_group[off].copy_(ik[0])
        full, tail = divmod(n + 1, self.ratio)
        if not tail:
            pooled = state.raw_group.float().mean(0).to(ik.dtype).reshape(1, 1, -1)
            state.compressed[full - 1].copy_(
                self.rotated(pooled, self.iknorm, state.first_position)[0, 0]
            )
        state.key[n].copy_(key[0])
        state.value[n].copy_(value[0])
        if reuse_groups is not None:
            if reuse_groups.ndim != 1 or reuse_groups.numel() != min(
                full, self.max_groups
            ):
                raise ValueError("reused group count mismatches causal budget")
            if (
                reuse_groups.dtype not in (torch.int32, torch.int64)
                or reuse_groups.device != x.device
            ):
                raise ValueError("invalid reused group indices")
            groups = reuse_groups.long().sort().values
            if groups.numel() and (
                groups[0].item() < 0
                or groups[-1].item() >= full
                or (groups[1:] == groups[:-1]).any().item()
            ):
                raise ValueError("duplicate or noncausal reused group")
        elif full <= self.max_groups:
            groups = torch.arange(full, device=x.device)
        else:
            iq = self.rotated(iq.reshape(1, self.ih, self.idim), self.iqnorm, position)
            scores = (
                (iq[0].float() @ state.compressed[:full].float().T).clamp_min(0).sum(0)
            )
            groups = scores.topk(self.max_groups).indices.sort().values
        rows = (
            groups[:, None] * self.ratio + torch.arange(self.ratio, device=x.device)
        ).flatten()
        if tail:
            rows = torch.cat(
                (rows, torch.arange(full * self.ratio, n + 1, device=x.device))
            )
        k = state.key.index_select(0, rows).transpose(0, 1)
        v = state.value.index_select(0, rows).transpose(0, 1)
        out = F.scaled_dot_product_attention(
            q.reshape(self.kv, -1, self.d), k, v
        ).reshape_as(gate)
        projected = self.project("self_attn.o_proj", (out * gate.sigmoid()).flatten(1))
        state.length = n + 1
        return projected, groups
