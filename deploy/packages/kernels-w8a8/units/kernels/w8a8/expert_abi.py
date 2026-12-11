"""Single-rank routed SwiGLU experts with dynamic symmetric activation quantization."""
import re

import torch

from core.contracts.model import WeightDecl


def declarations(cfg, dtype, prefix, local_experts=None):
    experts, hidden, inner = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
    result = [WeightDecl(prefix + "gate.weight", (experts, hidden), dtype)]
    banks = [("experts.", experts if local_experts is None else local_experts, inner)]
    if cfg.shared_expert_intermediate_size:
        result.append(WeightDecl(prefix + "shared_expert_gate.weight", (1, hidden), "f32" if cfg.shared_expert_fp32 else dtype))
        banks.append(("shared_expert.", 1, cfg.shared_expert_intermediate_size))
    for bank, count, width in banks:
        if bank == "experts.":
            result.append(WeightDecl(prefix + bank + "gate_up", (count, 2 * width, hidden), "i8"))
        for name, (out, inp) in {"gate": (width, hidden), "up": (width, hidden), "down": (hidden, width)}.items():
            if bank == "shared_expert." and cfg.shared_expert_fp32:
                result.append(WeightDecl(prefix + bank + name, (count, out, inp), "f32"))
                continue
            if bank != "experts." or name == "down":
                result.append(WeightDecl(prefix + bank + name, (count, out, inp), "i8"))
            result.append(WeightDecl(prefix + bank + name + "_scales", (count, out), "f32"))
    return result


EXPERT_KEY = re.compile(r"(.+\.mlp\.experts\.)(\d+)\.(gate|up|down)_proj\.(weight|weight_scale|weight_offset)")


def load_expert(name, value, tensors, slices, start=0):
    # Store the singleton shared bank with the same axes as the routed bank.
    shared = ".mlp.shared_expert." in name
    match = EXPERT_KEY.fullmatch(name.replace(".mlp.shared_expert.", ".mlp.experts.0.") if shared else name)
    if match is None:
        return False
    prefix, index, projection, kind = match.groups()
    if shared:
        prefix = prefix.replace(".mlp.experts.", ".mlp.shared_expert.")
    # Symmetric quantization allows omitted or zero offsets. Reject an incompatible
    # checkpoint at load time instead of silently running an incorrect projection.
    if kind == "weight_offset":
        scale_key = prefix + projection + "_scales"
        if scale_key not in tensors:
            if shared and prefix + projection in tensors:
                raise ValueError(f"unexpected quantization offset on floating shared expert: {name}")
            return False
        bank = tensors[scale_key]
        local = int(index) - (0 if shared else start)
        if not 0 <= local < len(bank):
            raise ValueError(f"expert index outside this rank: {name}")
        if value.numel() not in (1, bank.size(1)) or torch.count_nonzero(value).item():
            raise ValueError(f"expected zero symmetric W8A8 weight offset: {name}")
        return True
    key = prefix + projection + ("_scales" if kind == "weight_scale" else "")
    packed = not shared and projection in ("gate", "up") and kind == "weight"
    if packed:
        key = prefix + "gate_up"
    if key not in tensors:
        return False
    expert = int(index) - (0 if shared else start)
    if not 0 <= expert < len(tensors[key]):
        raise ValueError(f"expert index outside this rank: {name}")
    target = tensors[key][expert]
    slot = expert
    if packed:
        half = int(projection == "up")
        target = target.chunk(2, dim=0)[half]
        slot = 2 * expert + half
    if kind == "weight_scale" and value.shape == (*target.shape, 1):
        value = value.squeeze(-1)
    floating_shared = shared and target.dtype == torch.float32 and kind == "weight"
    if (target.shape != value.shape or
            (kind == "weight" and (not value.is_floating_point() if floating_shared else value.dtype != torch.int8)) or
            (kind == "weight_scale" and not value.is_floating_point())):
        raise ValueError(f"invalid W8A8 tensor {name}: {value.dtype} {value.shape}")
    seen = slices.setdefault(key, set())
    if slot in seen:
        raise ValueError(f"duplicate checkpoint tensor {name}")
    target.copy_(value)
    seen.add(slot)
    return True


def forward(catalog, cfg, x, weights, group=None, start=0):
    logits = torch.nn.functional.linear(x, weights["mlp.gate.weight"])
    probs, ids = logits.float().softmax(-1).topk(cfg.num_experts_per_tok, dim=-1)
    if cfg.norm_topk_prob:
        probs = probs / probs.sum(-1, keepdim=True)
    hidden = x.float()
    steps = hidden.abs().amax(-1, keepdim=True) / 127
    steps = torch.where(steps == 0, 1.0, steps)
    tokens = (hidden / steps).round().clamp(-127, 127).to(torch.int8)
    active = torch.ones(x.shape[0], device=x.device, dtype=torch.bool)
    experts = {k.removeprefix("mlp.experts."): v for k, v in weights.items() if k.startswith("mlp.experts.")}
    experts["gate"], experts["up"] = experts["gate_up"].chunk(2, dim=1)
    if group is not None:
        local = ids - start
        ids = torch.where((local >= 0) & (local < len(experts["gate"])), local, -1)
    output, _ = catalog.call("moe.w8a8_experts@1", {"tokens": len(x), "width": x.shape[-1]},
                             tokens, steps.flatten(), ids, probs, active, experts)
    if group is not None:
        output = group.reduce(output)
    if cfg.shared_expert_intermediate_size:
        shared = {k.removeprefix("mlp.shared_expert."): v for k, v in weights.items() if k.startswith("mlp.shared_expert.")}
        if cfg.shared_expert_fp32:
            linear = torch.nn.functional.linear
            gate = linear(hidden, weights["mlp.shared_expert_gate.weight"]).sigmoid()
            mid = torch.nn.functional.silu(linear(hidden, shared["gate"][0])) * linear(hidden, shared["up"][0])
            contribution = linear(mid, shared["down"][0]) * gate
        else:
            gate = torch.nn.functional.linear(x, weights["mlp.shared_expert_gate.weight"]).float().sigmoid()
            contribution, _ = catalog.call("moe.w8a8_shared@1", {"tokens": len(x), "width": x.shape[-1]},
                                           tokens, steps.flatten(), torch.zeros_like(ids[:, :1]), gate, active, shared)
        output = output + contribution
    return output.to(x.dtype)
