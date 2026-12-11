"""Replay one checkpoint MoE layer on synthetic decode inputs, optionally across EP ranks."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from safetensors import safe_open
import torch
import torch.distributed as dist


def load_layer(checkpoint, layer, cfg, start, count, device, model):
    indices = list(checkpoint.glob("*.safetensors.index.json"))
    if len(indices) != 1:
        raise ValueError("expected one indexed safetensors checkpoint")
    index = json.loads(indices[0].read_bytes())["weight_map"]
    choices = [f"model.language_model.layers.{layer}.mlp.", f"model.layers.{layer}.mlp."]
    prefix, = [p for p in choices if p + "gate.weight" in index]
    declarations = model.declarations(cfg, "f32", prefix, count)
    dtypes = {"f32": torch.float32, "i8": torch.int8}
    weights = {w.name: torch.empty(w.shape, dtype=dtypes[w.format], device=device) for w in declarations}
    slices, direct = {}, set()
    with ExitStack() as stack:
        shards = {}
        for name, filename in index.items():
            if not name.startswith(prefix):
                continue
            match = model.EXPERT_KEY.fullmatch(name)
            if match and not start <= int(match.group(2)) < start + count:
                continue
            if filename not in shards:
                path = (checkpoint / filename).resolve()
                if not path.is_relative_to(checkpoint.resolve()):
                    raise ValueError(f"shard outside checkpoint: {filename}")
                shards[filename] = stack.enter_context(safe_open(path, framework="pt"))
            value = shards[filename].get_tensor(name)
            if model.load_expert(name, value, weights, slices, start):
                continue
            if name in weights:
                if value.shape != weights[name].shape or not value.is_floating_point():
                    raise ValueError(f"invalid router weight: {name}")
                weights[name].copy_(value)
                direct.add(name)
    for key, seen in slices.items():
        expected = len(weights[key]) * (2 if key.endswith(".experts.gate_up") else 1)
        if len(seen) != expected:
            raise ValueError(f"incomplete expert bank: {key}")
    if missing := weights.keys() - direct - slices.keys():
        raise ValueError(f"missing checkpoint weights: {sorted(missing)}")
    return {"mlp." + k.removeprefix(prefix): v for k, v in weights.items()}


class Group:
    def reduce(self, tensor):
        dist.all_reduce(tensor)
        return tensor


class Catalog:
    def __init__(self, op):
        self.op = op

    def call(self, definition, shape, *args):
        if definition != "moe.w8a8_experts@1":
            raise ValueError(f"unexpected definition: {definition}")
        return self.op(*args)


@torch.inference_mode()
def replay(args, device, rank, size):
    from kernels.w8a8 import unit
    from models.qwen38 import w8a8

    raw = json.loads((args.checkpoint / "config.json").read_bytes())
    config = raw.get("text_config", raw)
    cfg = SimpleNamespace(**{k: config[k] for k in (
        "hidden_size", "num_experts", "moe_intermediate_size", "num_experts_per_tok",
        "shared_expert_intermediate_size")}, shared_expert_fp32=True,
        norm_topk_prob=config.get("norm_topk_prob", True))
    if size > cfg.num_experts:
        raise ValueError("EP world is larger than the expert bank")
    start = cfg.num_experts * rank // size
    count = cfg.num_experts * (rank + 1) // size - start
    weights = load_layer(args.checkpoint, args.layer, cfg, start, count, device, w8a8)
    group = Group() if size > 1 else None
    paired_weights = None
    fused_weights = None
    if device.type == "npu":
        ops = {"native": unit.native_experts, "grouped": unit.grouped_experts,
               "gmm": unit.gmm_experts, "planned": unit.planned_experts}
        if args.paired_scales:
            paired_weights = dict(weights)
            paired_weights["mlp.experts.gate_up_scales"] = torch.cat(
                [weights["mlp.experts.gate_scales"], weights["mlp.experts.up_scales"]], dim=1)
            ops["planned_paired_scales"] = unit.planned_paired_experts
        if args.fused_swiglu:
            import torch_npu
            torch.npu.config.allow_internal_format = True
            fused_weights = dict(weights)
            fused_weights["mlp.experts.gate_up_scales"] = torch.cat(
                [weights["mlp.experts.gate_scales"], weights["mlp.experts.up_scales"]], dim=1)
            fused_weights["mlp.experts.fused_gate_up_nz"] = torch_npu.npu_format_cast(
                weights["mlp.experts.gate_up"].transpose(1, 2).contiguous(), 29)
            ops["planned_fused_swiglu"] = unit.planned_fused_experts
        sync = torch.npu.synchronize
    else:
        ops = {"reference": unit.routed_experts}
        sync = lambda: None
    results = []
    for rows in args.rows:
        gen = torch.Generator().manual_seed(args.seed + rows)
        hidden = torch.randn(rows, cfg.hidden_size, generator=gen).to(device)
        expected = w8a8.forward(Catalog(next(iter(ops.values()))), cfg, hidden, weights, group, start).cpu()
        samples = {k: [] for k in ops}
        differences = {}
        for name in [*ops, *reversed(ops)] * args.rounds:
            catalog = Catalog(ops[name])
            bank = paired_weights if name == "planned_paired_scales" and paired_weights is not None else weights
            if name == "planned_fused_swiglu" and fused_weights is not None:
                bank = fused_weights
            actual = w8a8.forward(catalog, cfg, hidden, bank, group, start)
            observed = actual.cpu()
            if name == "planned_fused_swiglu":
                if observed.shape != expected.shape or not torch.isfinite(observed).all():
                    raise ValueError("invalid fused MoE output")
                mismatch = int((observed != expected).sum())
                bf16_mismatch = int((observed.bfloat16() != expected.bfloat16()).sum())
                prior = differences.get(name, {})
                differences[name] = {
                    "elements": expected.numel(),
                    "worst_fp32_mismatches": max(prior.get("worst_fp32_mismatches", 0), mismatch),
                    "worst_bf16_mismatches": max(prior.get("worst_bf16_mismatches", 0), bf16_mismatch),
                    "max_abs": max(prior.get("max_abs", 0), (observed - expected).abs().max().item()),
                }
            else:
                torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            if group:
                dist.barrier()
            sync()
            tick = time.perf_counter()
            for _ in range(args.repeats):
                w8a8.forward(catalog, cfg, hidden, bank, group, start)
                sync()
            samples[name].append((time.perf_counter() - tick) * 1000 / args.repeats)
        results.append({"rows": rows, "samples_ms": samples, "candidate_differences": differences})
    return {"input": "seeded_hidden", "seed": args.seed, "layer": args.layer,
            "rank": rank, "world_size": size, "local_experts": count, "results": results}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workspace", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--device", choices=("cpu", "npu"), default="npu")
    cli.add_argument("--paired-scales", action="store_true", help="compare packed gate/up dequantization on NPU")
    cli.add_argument("--fused-swiglu", action="store_true",
                     help="measure the experimental fused W8A8 gate/up path and report numerical differences")
    cli.add_argument("--layer", type=int, default=0)
    cli.add_argument("--rows", type=int, nargs="+", default=[1, 4, 14, 32])
    cli.add_argument("--seed", type=int, default=921)
    cli.add_argument("--rounds", type=int, default=2)
    cli.add_argument("--repeats", type=int, default=6)
    args = cli.parse_args()
    if (args.paired_scales or args.fused_swiglu) and args.device != "npu":
        cli.error("expert GMM comparisons require the NPU grouped matmul backend")
    if min(*args.rows, args.rounds, args.repeats) <= 0 or args.layer < 0:
        cli.error("positive batch sizes, rounds and repeats and a nonnegative layer are required")
    sys.path.insert(0, str(args.workspace.resolve() / "engine"))
    rank = int(os.getenv("RANK", "0"))
    size = int(os.getenv("WORLD_SIZE", "1"))
    if args.device == "npu":
        import torch_npu
        local = int(os.getenv("LOCAL_RANK", "0"))
        torch_npu.npu.set_device(local)
        device = torch.device("npu", local)
    else:
        device = torch.device("cpu")
    if size > 1:
        dist.init_process_group("hccl" if args.device == "npu" else "gloo")
    try:
        result = replay(args, device, rank, size)
        args.output.mkdir(exist_ok=True, parents=True)
        path = args.output / f"layer-{args.layer}-rank-{rank}.json"
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        if size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
