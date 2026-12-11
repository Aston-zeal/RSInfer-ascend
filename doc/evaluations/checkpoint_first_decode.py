"""Replay the first linear-attention block using checkpoint embeddings and persistent decode state."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open


@torch.inference_mode()
def run(args):
    import torch_npu
    from core.kernels.unit import KernelCatalog
    from kernels.hc.unit import Unit as HCUnit
    from kernels.reference.ops import (
        fused_recurrent_gated_delta_rule_packed_decode,
        rms_norm_gated,
    )
    from kernels.w8a8.unit import aligned_gdn_decode

    device = torch.device("npu", 0)
    dtype = torch.bfloat16
    root = args.checkpoint
    (index,) = root.glob("*.safetensors.index.json")
    shards = json.loads(index.read_bytes())["weight_map"]
    cfg = json.loads((root / "config.json").read_bytes())["text_config"]
    hc, h, nk, nv, dim = (
        cfg[k]
        for k in (
            "hc_count",
            "hidden_size",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
        )
    )
    assert (
        dim == cfg["linear_value_head_dim"]
        and cfg["layer_types"][args.layer] == "linear_attention"
    )
    eps = cfg["rms_norm_eps"]
    prefix = f"model.language_model.layers.{args.layer}."
    with ExitStack() as stack:
        handles = {}

        def tensor(name):
            path = (root / shards[name]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("checkpoint path escapes model directory")
            if path not in handles:
                handles[path] = stack.enter_context(safe_open(path, framework="pt"))
            return handles[path].get_slice(name)

        embedding = tensor("model.language_model.embed_tokens.weight")
        if args.layer == 0:
            seq = [
                embedding[t : t + 1].to(device, dtype).repeat(1, hc)
                for t in args.tokens
            ]
        else:
            previous = torch.load(args.inputs, map_location="cpu", weights_only=True)
            if (
                previous["layer"] != args.layer - 1
                or previous["tokens"] != args.tokens
                or previous["output"].shape != (len(args.tokens), hc * h)
            ):
                raise ValueError(
                    "previous layer output does not match the current sequence"
                )
            seq = previous["output"].to(device, dtype).split(1)

        def weight(name, dt=dtype):
            return tensor(prefix + name)[:].to(device, dt)

        ple = None
        has_ple = prefix + "ple.key_proj.weight" in shards
        if has_ple != (args.layer + 1 in cfg.get("ple_layer_ids", [])):
            raise ValueError(
                "one-based PLE layer configuration disagrees with the checkpoint"
            )
        if has_ple:
            ple = {
                n: weight("ple." + n + ".weight")
                for n in (
                    "conv1d",
                    "norm_key",
                    "norm_query",
                    "norm_conv",
                    "value_proj",
                    "key_proj",
                )
            }
            ng = prefix + "ple.ple_embedding."
            mul, offsets, sizes = [
                tensor(ng + k)[:].long()
                for k in (
                    "layer_multipliers",
                    "ngram_heads_offsets",
                    "ngram_heads_vocab_sizes",
                )
            ]
            eos = cfg["eos_token_id"]
            heads = cfg["heads_per_ngram"]
            dilation = cfg["ngram_size"]
            bank = ng + "ngram_embedding.shard_"
            shard_rows = tensor(bank + "0.weight").get_shape()[0]
            ple_rows = []
            context = []
            for tok in args.tokens:
                window = [tok] + (context[::-1] + [eos] * dilation)[: dilation - 1]
                mixed = mul[0] * tok
                rows = []
                for j in range(1, dilation):
                    mixed = mixed.bitwise_xor(mul[j] * window[j])
                    part = slice((j - 1) * heads, j * heads)
                    rows.extend((mixed.remainder(sizes[part]) + offsets[part]).tolist())
                vecs = []
                for row in rows:
                    shard, offset = divmod(row, shard_rows)
                    vecs.append(
                        tensor(bank + str(shard) + ".weight")[offset : offset + 1]
                    )
                ple_rows.append(torch.cat(vecs, dim=1).to(device, dtype))
                context = [] if tok == eos else (context + [tok])[-(dilation - 1) :]
        mixers = []
        for branch in ("attn", "mlp"):
            key = branch + "_hyper_connection."
            norm, up, down, inject = [
                weight(key + k + ".weight")
                for k in (
                    "hc_norm",
                    "input_mix_weight_up",
                    "input_mix_weight_down",
                    "block_inject_weight",
                )
            ]
            mixers.append((norm, up, torch.cat((down, inject))))
        g = {
            key: weight("linear_attn." + key + ".weight")
            for key in (
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_a",
                "in_proj_b",
                "conv1d",
                "norm",
                "out_proj",
            )
        }
        log = weight("linear_attn.A_log", torch.float32)
        bias = weight("linear_attn.dt_bias")
    conv = g["conv1d"].squeeze(1)
    slots = torch.zeros(1, device=device, dtype=torch.long)
    ref = fused_recurrent_gated_delta_rule_packed_decode
    from types import SimpleNamespace
    from models.qwen38 import w8a8
    from checkpoint_moe_replay import Catalog, load_layer
    from kernels.w8a8.unit import native_experts, planned_experts

    model = SimpleNamespace(
        **{
            k: cfg[k]
            for k in (
                "hidden_size",
                "num_experts",
                "num_experts_per_tok",
                "moe_intermediate_size",
                "shared_expert_intermediate_size",
            )
        },
        norm_topk_prob=cfg.get("norm_topk_prob", True),
        shared_expert_fp32=True,
    )
    experts = (
        load_layer(root, args.layer, model, 0, cfg["num_experts"], device, w8a8)
        if args.moe
        else None
    )
    ba = qkvz = None
    if args.projections or args.search:
        ba = torch.cat((g["in_proj_b"], g["in_proj_a"]))
        qkvz = torch.cat((g["in_proj_qkv"], g["in_proj_z"]))
    catalog = KernelCatalog(["npu"])
    ctx = SimpleNamespace(
        platform=SimpleNamespace(
            devices=lambda: [SimpleNamespace(capabilities=["npu"])]
        ),
        provide={}.__setitem__,
        register=lambda name, item: catalog.register(item),
    )
    HCUnit(ctx, {"hc.cloud_mix": True, "hc.cloud_combine": True})
    shape = {"hidden": h, "streams": hc, "rank": cfg["hc_lowrank"], "bf16": 1}

    def resolve(name, backend):
        return catalog.resolve(catalog.select(name, shape, backend).solution)

    mix_ref, mix_fast_op = (
        resolve("hc.mix@1", backend) for backend in ("reference", "ascend")
    )
    combine_ref, combine_fast_op = (
        resolve("hc.combine@1", backend) for backend in ("reference", "ascend")
    )

    def sequence(
        entry,
        gdn_fast,
        combine_fast,
        mix_fast,
        grouped,
        pack_ba=False,
        pack_qkvz=False,
        tail_times=None,
        diagnostic=None,
    ):
        def mix(x, bank, fast):
            norm, up, merged = bank
            op = mix_fast_op if fast else mix_ref
            return op(x, norm, up, merged, hc, eps)

        state = torch.zeros(1, nv, dim, dim, device=device)
        history = torch.zeros(
            1, conv.shape[0], conv.shape[-1] - 1, device=device, dtype=dtype
        )
        outputs = []
        if ple is not None:
            taps = ple["conv1d"].shape[-1]
            memory = torch.zeros(
                1, hc * h, (taps - 1) * dilation, device=device, dtype=dtype
            )

            def normalize(t, w):
                v = t.reshape(1, hc, h).float()
                return (
                    v
                    * (v.square().mean(-1, keepdim=True) + eps).rsqrt()
                    * (1 + w.reshape(hc, h).float())
                ).to(dtype)

        markers = {}
        if diagnostic is not None:
            start = len(seq) - args.tail_tokens
            for t in range(max(0, start - 8), start):
                markers[t] = {
                    stage: tuple(
                        torch_npu.npu.Event(enable_timing=True) for _ in range(2)
                    )
                    for stage in diagnostic
                }
        for t, x in enumerate(seq):
            spans = markers.get(t)
            if tail_times is not None and t == len(seq) - args.tail_tokens:
                torch_npu.npu.synchronize()
                tail_start = time.perf_counter()
            if ple is not None:
                k = normalize(F.linear(ple_rows[t], ple["key_proj"]), ple["norm_key"])
                q = normalize(x, ple["norm_query"])
                dot = (q * k).sum(-1, keepdim=True) / h**0.5
                gate = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()
                value = gate * F.linear(ple_rows[t], ple["value_proj"]).unsqueeze(1)
                norm_value = normalize(value, ple["norm_conv"]).reshape(1, -1, 1)
                past = torch.cat((memory, norm_value), dim=-1)
                conv_out = F.silu(
                    F.conv1d(past, ple["conv1d"], dilation=dilation, groups=hc * h)
                ).reshape(1, -1)
                memory = past[:, :, 1:]
                x = x + (value.flatten(1) + conv_out)
            block, residual, injection = mix(x, mixers[0], entry)
            if pack_qkvz:
                qkv, z = F.linear(block, qkvz).split([conv.shape[0], nv * dim], dim=-1)
            else:
                qkv, z = (
                    F.linear(block, g["in_proj_qkv"]),
                    F.linear(block, g["in_proj_z"]),
                )
            if pack_ba:
                b, a = F.linear(block, ba).chunk(2, dim=-1)
            else:
                a, b = F.linear(block, g["in_proj_a"]), F.linear(block, g["in_proj_b"])
            window = torch.cat((history, qkv.unsqueeze(-1)), dim=-1)
            history = window[:, :, 1:]
            qkv = F.silu((window.float() * conv.float()).sum(-1)).to(dtype)
            base = (qkv, a, b, log, bias, dim**-0.5, state, slots)
            if spans and "recurrence" in spans:
                spans["recurrence"][0].record()
            rec = (
                aligned_gdn_decode(*base, nk, nv, dim)
                if gdn_fast
                else ref(*base, nv, dim)
            )
            if spans and "recurrence" in spans:
                spans["recurrence"][1].record()
            norm = rms_norm_gated(
                rec.reshape(-1, dim), g["norm"], None, z.reshape(-1, dim), eps
            )
            out = F.linear(norm.reshape(1, -1), g["out_proj"])
            combine = combine_fast_op if combine_fast else combine_ref
            if spans and "residual_combine" in spans:
                spans["residual_combine"][0].record()
            combined = combine(residual, out, injection, hc)
            if spans and "residual_combine" in spans:
                spans["residual_combine"][1].record()
            block, _, next_injection = mix(combined, mixers[1], mix_fast)
            if experts is not None:
                op = planned_experts if grouped else native_experts
                moe = w8a8.forward(Catalog(op), model, block.float(), experts).to(dtype)
                gate = 2 * (next_injection.float() / hc).sigmoid()
                block = (
                    (
                        combined.reshape(1, hc, h).float()
                        + gate[:, :, None] * moe.float()[:, None]
                    )
                    .reshape(1, -1)
                    .to(dtype)
                )
            outputs.append(block)
        if tail_times is not None:
            torch_npu.npu.synchronize()
            tail_times.append(
                (time.perf_counter() - tail_start) * 1000 / args.tail_tokens
            )
        if markers:
            for stage in diagnostic:
                times = [
                    v[stage][0].elapsed_time(v[stage][1]) for v in markers.values()
                ]
                diagnostic[stage].append(statistics.median(times))
        return torch.cat(outputs), state, history

    key = {
        "reference": (False, False, False, False, False),
        "entry_gdn": (True, True, False, False, False),
        "entry_gdn_combine": (True, True, True, False, False),
        "entry_gdn_mlp_mix": (True, True, False, True, False),
        "all_hc_gdn": (True, True, True, True, False),
    }
    if experts is not None:
        key["entry_gdn_grouped"] = (True, True, False, False, True)
    if args.projections:
        known = (True, True, False, False, True)
        key = {
            "reference": known,
            "combine": (True, True, True, False, True),
            "ba": (*known, True, False),
            "qkvz": (*known, False, True),
            "combined_projections": (*known, True, True),
            "combine_and_projections": (True, True, True, False, True, True, True),
        }
    if args.search:
        key = {
            "reference": (False, False, False, False, True),
            "packed_ba": (False, False, False, False, True, True, False),
            "packed_qkvz": (False, False, False, False, True, False, True),
            "gdn": (False, True, False, False, True),
            "combine": (False, False, True, False, True),
            "gdn_combine": (False, True, True, False, True),
            "entry_gdn_combine": (True, True, True, False, True),
        }
    if args.verify_candidate:
        candidate = args.verify_candidate
        if (
            not args.search
            or candidate == "reference"
            or candidate not in key
            or not 0 < args.tail_tokens <= len(seq)
        ):
            raise ValueError(
                "tail verification requires a search candidate and a valid tail length"
            )
        from ascend_knowledge import search

        query = "hc_combine" if candidate == "combine" else candidate
        stages = {c["stage"] for c in search(query) if "stage" in c}
        samples = {"reference": [], candidate: []}
        diagnostics = {arm: {stage: [] for stage in stages} for arm in samples}
        expected = None
        mismatches = []
        for name in ("reference", candidate, candidate, "reference"):
            got = sequence(
                *key[name],
                tail_times=samples[name],
                diagnostic=diagnostics[name] or None,
            )
            # Compare all outputs and both recurrent states outside the timed tail.
            host = tuple(t.cpu() for t in got)
            del got
            if expected is None:
                if not all(t.isfinite().all() for t in host):
                    raise ValueError("nonfinite reference outputs")
                expected = host
            mismatches.append(
                [int((a != b).sum()) for a, b in zip(host, expected, strict=True)]
            )
        gains = [
            a - b for a, b in zip(samples["reference"], samples[candidate], strict=True)
        ]
        return dict(
            layer=args.layer,
            candidate=candidate,
            tail_tokens=args.tail_tokens,
            prefix_tokens=len(seq) - args.tail_tokens,
            tail_ms_per_token=samples,
            mismatches=mismatches,
            paired_gain_ms=gains,
            diagnostic_spans_ms=diagnostics,
            diagnostic_prefix_samples=min(8, len(seq) - args.tail_tokens),
            decision="retain_for_service_trial"
            if all(g > 0 for g in gains) and not any(any(m) for m in mismatches)
            else "retain_reference",
        )
    if args.capture_only:
        output, _, _ = sequence(False, False, False, False, True)
        if not torch.isfinite(output).all():
            raise ValueError("nonfinite checkpoint residual")
        torch.save(
            {"layer": args.layer, "tokens": args.tokens, "output": output.cpu()},
            args.save_output,
        )
        return {
            "layer": args.layer,
            "captured_tokens": len(seq),
            "cached_ple_rows": has_ple,
        }
    base = sequence(False, False, False, False, False)
    if not all(torch.isfinite(t).all() for t in base):
        raise ValueError("nonfinite layer reference")
    if args.save_output:
        if experts is None:
            raise ValueError("saving residuals requires the complete MoE layer")
        torch.save(
            {"layer": args.layer, "tokens": args.tokens, "output": base[0].cpu()},
            args.save_output,
        )
    errors = {}
    for name, flags in key.items():
        got = sequence(*flags)
        errors[name] = [
            {
                "mismatches": int((a != b).sum()),
                "max_abs": (a.float() - b.float()).abs().max().item(),
            }
            for a, b in zip(base, got, strict=True)
        ]
    samples = {k: [] for k in key}
    for name in [*key, *reversed(key)] * 2:
        torch_npu.npu.synchronize()
        start = time.perf_counter()
        sequence(*key[name])
        torch_npu.npu.synchronize()
        samples[name].append(1000 * (time.perf_counter() - start) / len(seq))
    medians = {k: statistics.median(v) for k, v in samples.items()}
    eligible = [k for k in key if all(d["mismatches"] == 0 for d in errors[k])]
    winner = min(eligible, key=medians.get) if eligible else None
    return dict(
        layer=args.layer,
        cached_ple_rows=has_ple,
        token_ids=args.tokens,
        comparison=[
            "materialized_layer_output" if args.moe else "mlp_input",
            "final_ssm",
            "final_conv",
        ],
        errors=errors,
        samples_ms=samples,
        median_ms=medians,
        fastest_exact_in_replay=winner,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--save-output", type=Path)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument(
        "--projections",
        action="store_true",
        help="compare packed projections against the grouped-expert baseline",
    )
    p.add_argument("--moe", action="store_true")
    p.add_argument(
        "--search",
        action="store_true",
        help="compare grouped-expert combinations against the exact reference",
    )
    p.add_argument("--tokens", type=int, nargs="+", required=True)
    p.add_argument(
        "--capture-only",
        action="store_true",
        help="save one reference-arithmetic pass with grouped experts",
    )
    p.add_argument(
        "--verify-candidate",
        help="compare one shortlisted search candidate over the full trace in ABBA order",
    )
    p.add_argument("--tail-tokens", type=int, default=700)
    args = p.parse_args()
    if args.capture_only and (
        not args.save_output or not args.moe or args.search or args.projections
    ):
        p.error("--capture-only requires --moe and --save-output without a search")
    if args.layer < 0 or (args.layer > 0 and args.inputs is None):
        p.error("a later layer needs its predecessor's residual")
    if args.search and (not args.moe or args.projections):
        p.error("--search requires --moe and a separate run from --projections")
    sys.path.insert(0, str(args.workspace.resolve() / "engine"))
    args.output.write_text(json.dumps(run(args), indent=2) + "\n")
