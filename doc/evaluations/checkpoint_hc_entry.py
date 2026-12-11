"""Replay the first attention HyperConnection from actual text token embeddings."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
import time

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
    if args.device == "npu":
        from cloud_ops_turbo import cloud_mix
        norm, down, inject, up = weights
        merged = torch.cat((down, inject))

        def candidate():
            return cloud_mix(x, norm, up, None, merged, True, streams, eps, weights_packed=0)

        observed = candidate()
        if len(observed) != len(expected):
            raise ValueError("unexpected cloud_mix outputs")
        diffs = {}
        for name, a, b in zip(("block_input", "residual", "injection"), expected, observed, strict=True):
            if a.shape != b.shape or a.dtype != b.dtype or not b.isfinite().all():
                raise ValueError(f"invalid {name} output")
            diffs[name] = {"different": int((a != b).sum()), "elements": a.numel(),
                           "max_abs": (a.float() - b.float()).abs().max().item()}
        samples = {"reference": [], "cloud_mix": []}
        for name in ("reference", "cloud_mix", "cloud_mix", "reference") * 2:
            fn = candidate if name == "cloud_mix" else lambda: reference(x, weights, streams, eps)
            torch_npu.npu.synchronize()
            start = time.perf_counter()
            for _ in range(args.repeats):
                fn()
            torch_npu.npu.synchronize()
            samples[name].append((time.perf_counter() - start) * 1000 / args.repeats)
        result.update(differences=diffs, samples_ms=samples,
                      median_ms={name: median(vals) for name, vals in samples.items()})
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    cli.add_argument("--tokens", type=int, nargs="+", required=True)
    cli.add_argument("--repeats", type=int, default=16)
    args = cli.parse_args()
    if args.repeats < 1:
        cli.error("--repeats must be positive")
    args.output.write_text(json.dumps(replay(args), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
