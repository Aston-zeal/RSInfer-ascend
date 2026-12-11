"""Compare split and packed W8A8 attention projections at a real QSA call site."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics
import sys
import time

import torch


@torch.inference_mode()
def replay(args):
    import torch_npu
    from safetensors import safe_open
    from kernels.hc.unit import reference_mix

    prev = torch.load(args.inputs, weights_only=True, map_location="cpu")
    layer = prev["layer"] + 1
    cfg = json.loads((args.checkpoint / "config.json").read_bytes())["text_config"]
    if cfg["layer_types"][layer] != "full_attention":
        raise ValueError("expected a full-attention layer after the saved residual")
    shards = json.loads(
        next(args.checkpoint.glob("*.safetensors.index.json")).read_bytes()
    )["weight_map"]
    prefix = f"model.language_model.layers.{layer}."
    names = ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")
    with ExitStack() as stack:
        handles = {}

        def load(name):
            p = (args.checkpoint / shards[prefix + name]).resolve()
            if not p.is_relative_to(args.checkpoint.resolve()):
                raise ValueError("invalid shard path")
            if p not in handles:
                handles[p] = stack.enter_context(safe_open(p, framework="pt"))
            return handles[p].get_tensor(prefix + name).to("npu")

        norm, up, down, inj = [
            load("attn_hyper_connection." + k + ".weight").bfloat16()
            for k in (
                "hc_norm",
                "input_mix_weight_up",
                "input_mix_weight_down",
                "block_inject_weight",
            )
        ]
        residual = prev["output"].to("npu", torch.bfloat16)
        hidden = reference_mix(
            residual,
            norm,
            up,
            torch.cat((down, inj)),
            cfg["hc_count"],
            cfg["rms_norm_eps"],
        )[0]
        matrices = [load("self_attn." + n + ".weight") for n in names]
        scales = [
            load("self_attn." + n + ".weight_scale").flatten().float() for n in names
        ]
        if any(w.dtype != torch.int8 for w in matrices) or any(
            load("self_attn." + n + ".weight_offset").count_nonzero() for n in names
        ):
            raise ValueError("requires symmetric W8A8 checkpoint projections")
    separate = [(w.T.contiguous(), s) for w, s in zip(matrices, scales, strict=True)]
    packed = torch.cat(matrices).T.contiguous(), torch.cat(scales)
    sizes = [w.size(0) for w in matrices]
    from core.kernels.unit import KernelCatalog
    from kernels.w8a8.qsa import register_qsa

    catalog = KernelCatalog(["npu"])
    register_qsa(catalog.register)
    name = "qsa.w8a8_projections@1"
    shape = {"hidden": hidden.shape[-1], "bf16": int(hidden.dtype == torch.bfloat16)}
    split = catalog.resolve(catalog.select(name, shape, "reference").solution)
    selected = catalog.select(name, shape, "ascend").solution
    fused = catalog.resolve(selected)
    report = []
    for rows in args.rows:
        x = hidden[torch.arange(rows, device=hidden.device) % len(hidden)]

        def forward(fuse):
            return (fused if fuse else split)(x, separate, packed, sizes)

        baseline = forward(False)
        diffs = [
            int((a != b).sum()) for a, b in zip(baseline, forward(True), strict=True)
        ]
        samples = {"split": [], "packed": []}
        for label in ("split", "packed", "packed", "split") * 2:
            torch_npu.npu.synchronize()
            t = time.perf_counter()
            for _ in range(24):
                forward(label == "packed")
            torch_npu.npu.synchronize()
            samples[label].append((time.perf_counter() - t) * 1000 / 24)
        report.append(
            dict(
                rows=rows,
                selected=selected,
                mismatches=dict(zip(names, diffs)),
                samples_ms=samples,
                median_ms={k: statistics.median(v) for k, v in samples.items()},
            )
        )
    return dict(layer=layer, source_tokens=prev["tokens"], report=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 4, 9, 14, 32])
    args = p.parse_args()
    sys.path.insert(0, str(args.workspace.resolve() / "engine"))
    args.output.write_text(json.dumps(replay(args), indent=2) + "\n")
