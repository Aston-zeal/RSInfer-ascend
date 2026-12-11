"""Replay the first attention HyperConnection from actual text token embeddings."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
import sys
import time
from types import SimpleNamespace

from safetensors import safe_open
import torch
import torch.nn.functional as F


def load_inputs(root, ids, device):
    config = json.loads((root / "config.json").read_bytes())
    if config.get("model_type") != "qwen4_exp":
        raise ValueError("expected a Qwen4Exp checkpoint")
    cfg = config["text_config"]
    index, = root.glob("*.safetensors.index.json")
    shards = json.loads(index.read_bytes())["weight_map"]
    with ExitStack() as stack:
        handles = {}

        def tensor(name):
            path = (root / shards[name]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError(f"shard outside checkpoint: {path}")
            if path not in handles:
                handles[path] = stack.enter_context(safe_open(path, framework="pt"))
            return handles[path].get_slice(name)

        embedding = tensor("model.language_model.embed_tokens.weight")
        if not ids or min(ids) < 0 or max(ids) >= embedding.get_shape()[0]:
            raise ValueError("token outside embedding table")
        streams = cfg["hc_count"]
        x = torch.cat([embedding[i:i+1] for i in ids]).to(device, torch.bfloat16).repeat(1, streams)
        prefix = "model.language_model.layers.0.attn_hyper_connection."
        weights = [tensor(prefix + name + ".weight")[:].to(device, torch.bfloat16) for name in (
            "hc_norm", "input_mix_weight_down", "block_inject_weight", "input_mix_weight_up")]
    return x, weights, streams, cfg["rms_norm_eps"]


def reference(x, weights, streams, eps):
    norm, down, inject, up = weights
    grouped = x.reshape(len(x), streams, -1).float()
    inv = (grouped.square().mean(-1, keepdim=True) + eps).rsqrt()
    xn = ((grouped * inv).flatten(1) * (1 + norm.float())).to(x.dtype)
    low = F.silu(F.linear(xn, down).float() / streams).to(x.dtype)
    gates = F.linear(low, up).float().sigmoid()
    block = (xn.float() * gates).reshape(len(x), streams, -1).mean(1).to(x.dtype)
    return block, x, F.linear(xn, inject)


@torch.inference_mode()
def replay(args):
    if args.workspace:
        sys.path.insert(0, str(args.workspace.resolve() / "engine"))
    else:
        repo = Path(__file__).resolve().parents[2]
        sys.path[:0] = [str(repo / "engine"), str(repo / "deploy/packages/kernels-hc/units")]
    from core.kernels.unit import KernelCatalog
    from kernels.hc.unit import Unit

    if args.device == "npu":
        import torch_npu
        torch_npu.npu.set_device(0)
    x, weights, streams, eps = load_inputs(args.checkpoint, args.tokens, args.device)
    expected = reference(x, weights, streams, eps)
    if not all(t.isfinite().all() for t in expected):
        raise ValueError("nonfinite reference")
    result = {"tokens": args.tokens, "streams": streams, "activation_dtype": str(x.dtype),
              "shapes": [list(t.shape) for t in expected],
              "reference_max_abs": [t.abs().max().item() for t in expected]}
    catalog = KernelCatalog([args.device])
    device_info = SimpleNamespace(capabilities=[args.device])
    ctx = SimpleNamespace(provide={}.__setitem__, platform=SimpleNamespace(devices=lambda: [device_info]),
                          register=lambda service, item: catalog.register(item))
    Unit(ctx, {"hc.cloud_mix": args.device == "npu"})
    norm, down, inject, up = weights
    merged = torch.cat((down, inject))
    shape = {"hidden": x.shape[-1] // streams, "streams": streams, "rank": up.shape[1],
             "bf16": int(x.dtype == torch.bfloat16)}
    name = "hc.mix@1"
    selected = catalog.select(name, shape).solution
    result["selected"] = selected
    args_mix = (x, norm, up, merged, streams, eps)
    backends = {s: catalog.resolve(s) for s in (catalog.definition(name).reference, selected)}
    result["differences"] = {}
    for solution, fn in backends.items():
        observed = fn(*args_mix)
        if len(observed) != len(expected):
            raise ValueError(f"unexpected outputs from {solution}")
        diffs = {}
        for name, a, b in zip(("block_input", "residual", "injection"), expected, observed, strict=True):
            if a.shape != b.shape or a.dtype != b.dtype or not b.isfinite().all():
                raise ValueError(f"invalid {name} output")
            diffs[name] = {"different": int((a != b).sum()), "elements": a.numel(),
                           "max_abs": (a.float() - b.float()).abs().max().item()}
        result["differences"][solution] = diffs
    if args.device == "npu":
        solutions = list(backends)
        samples = {sol: [] for sol in solutions}
        for sol in (solutions + solutions[::-1]) * 2:
            torch_npu.npu.synchronize()
            start = time.perf_counter()
            for _ in range(args.repeats):
                backends[sol](*args_mix)
            torch_npu.npu.synchronize()
            samples[sol].append((time.perf_counter() - start) * 1000 / args.repeats)
        result.update(samples_ms=samples,
                      median_ms={name: median(vals) for name, vals in samples.items()})
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    cli.add_argument("--workspace", type=Path, help="use kernels-hc from an installed RSInfer workspace")
    cli.add_argument("--tokens", type=int, nargs="+", required=True)
    cli.add_argument("--repeats", type=int, default=16)
    args = cli.parse_args()
    if args.repeats < 1:
        cli.error("--repeats must be positive")
    args.output.write_text(json.dumps(replay(args), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
