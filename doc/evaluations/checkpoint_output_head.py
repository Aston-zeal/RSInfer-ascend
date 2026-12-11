"""Evaluate Qwen4Exp target logits from selected rows of a complete native layer capture."""

import argparse
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open


@torch.inference_mode()
def evaluate(args):
    from kernels.hc.output_head import output_logits

    if args.device.startswith("npu"):
        __import__("torch_npu")
    cfg = json.loads((args.checkpoint / "config.json").read_bytes())["text_config"]
    capture = torch.load(args.residual, map_location="cpu", weights_only=True)
    if capture["layer"] != cfg["num_hidden_layers"] - 1:
        raise ValueError("final logits require the last layer's post-MLP residual")
    rows = torch.tensor(args.positions)
    if rows.min() < 0 or rows.max() >= len(capture["tokens"]):
        raise ValueError("row outside captured token sequence")
    residual = capture["output"]
    if residual.shape != (len(capture["tokens"]), cfg["hc_count"] * cfg["hidden_size"]):
        raise ValueError("unexpected post-MLP residual shape")
    (index,) = args.checkpoint.glob("*.safetensors.index.json")
    shards = json.loads(index.read_bytes())["weight_map"]

    def weight(name):
        path = (args.checkpoint / shards[name]).resolve()
        if not path.is_relative_to(args.checkpoint.resolve()):
            raise ValueError("shard outside checkpoint")
        with safe_open(path, framework="pt") as reader:
            w = reader.get_tensor(name)
        if w.dtype != torch.bfloat16:
            raise ValueError(f"unsupported {name} dtype {w.dtype}")
        return w.to(args.device)

    prefix = "model.language_model.hyper_connection_mixer."
    norm, down, up = [
        weight(prefix + n + ".weight")
        for n in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
    ]
    lm = weight("lm_head.weight")
    if lm.shape != (cfg["vocab_size"], cfg["hidden_size"]):
        raise ValueError("unexpected LM head shape")
    logits = output_logits(
        residual[rows].to(args.device),
        norm,
        down,
        up,
        lm,
        cfg["hc_count"],
        cfg["rms_norm_eps"],
    ).cpu()
    if not logits.isfinite().all():
        raise ValueError("nonfinite target logits")
    return {
        "positions": args.positions,
        "tokens": [capture["tokens"][i] for i in args.positions],
        "logits": logits,
        "next_token": logits.argmax(-1),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "residual", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--positions", required=True, type=int, nargs="+")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    sys.path.insert(0, str(args.workspace.resolve() / "engine"))
    torch.save(evaluate(args), args.output)
