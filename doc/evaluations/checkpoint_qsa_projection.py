"""Compare split and packed W8A8 attention projections at a real QSA call site."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics
import sys
import time

import torch


def replay_prefix(hidden, cfg, weights, split, fused, banks):
    """Text-only dense-prefix diagnostic; sparse index selection is exercised separately."""
    import torch_npu
    from kernels.reference.ops import attention_decode, fused_qk_gemma_rmsnorm_rope_gate

    n = len(hidden)
    if n > cfg["indexer_budget"]:
        raise ValueError("dense-prefix replay exceeds the indexer budget")
    qnorm, knorm, outw, outscale = weights
    heads, kv, dim = (
        cfg[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim")
    )
    rotary = cfg["rope_parameters"]
    width = int(dim * rotary["partial_rotary_factor"])
    pos = torch.arange(n, device=hidden.device)
    omega = rotary["rope_theta"] ** (
        -torch.arange(0, width, 2, device=hidden.device).float() / width
    )
    angles = pos[:, None] * omega
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(hidden.dtype)

    def sequence(proj, reverse):
        mapping = (pos.flip((0,)) if reverse else pos).unsqueeze(0)
        kstore = hidden.new_empty(n, kv, dim)
        vstore = torch.empty_like(kstore)
        outs, indexes = [], []
        for t in range(n):
            qg, k, v, index = proj(hidden[t : t + 1], *banks)
            q, k, gate = fused_qk_gemma_rmsnorm_rope_gate(
                qg,
                k,
                qnorm,
                knorm,
                cache,
                pos[t : t + 1],
                cfg["rms_norm_eps"],
                heads,
                kv,
                dim,
                width,
            )
            slot = mapping[0, t : t + 1]
            kstore.index_copy_(0, slot, k.reshape(1, kv, dim))
            vstore.index_copy_(0, slot, v.reshape(1, kv, dim))
            query = q.view(1, heads, dim)
            att = attention_decode(
                query,
                torch.empty_like(query),
                kstore,
                vstore,
                mapping,
                pos[:1],
                pos[t : t + 1] + 1,
                dim**-0.5,
                True,
            )
            gated = att.reshape(1, -1) * gate.sigmoid()
            quant, step = torch_npu.npu_dynamic_quant(gated)
            outs.append(
                torch_npu.npu_quant_matmul(
                    quant,
                    outw,
                    outscale,
                    pertoken_scale=step,
                    output_dtype=hidden.dtype,
                )
            )
            indexes.append(index)
        return (
            torch.cat(outs),
            kstore[mapping[0]],
            vstore[mapping[0]],
            torch.cat(indexes),
        )

    expected = sequence(split, False)
    if not all(x.isfinite().all() for x in expected):
        raise ValueError("nonfinite baseline")
    report = {}
    for label, op, reverse in (
        ("split_reversed", split, True),
        ("packed_reversed", fused, True),
    ):
        got = sequence(op, reverse)
        report[label] = {
            key: {"elements": a.numel(), "mismatches": int((a != b).sum())}
            for key, a, b in zip(
                ("output", "keys", "values", "index_projection"),
                expected,
                got,
                strict=True,
            )
        }
    return report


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
        if args.decode_prefix:
            if load("self_attn.o_proj.weight_offset").count_nonzero():
                raise ValueError("nonzero output projection offset")
            weights = (
                load("self_attn.q_norm.weight").bfloat16(),
                load("self_attn.k_norm.weight").bfloat16(),
                load("self_attn.o_proj.weight").T.contiguous(),
                load("self_attn.o_proj.weight_scale").flatten().float(),
            )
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
    result = dict(layer=layer, source_tokens=prev["tokens"], report=report)
    if args.decode_prefix:
        result["text_dense_prefix"] = replay_prefix(
            hidden, cfg, weights, split, fused, (separate, packed, sizes)
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 4, 9, 14, 32])
    p.add_argument("--decode-prefix", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, str(args.workspace.resolve() / "engine"))
    args.output.write_text(json.dumps(replay(args), indent=2) + "\n")
