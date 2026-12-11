"""Replay all QSA heads with checkpoint-derived sparse groups and permuted 128-token KV pages."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open


def compare(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    if a.shape != b.shape or not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError("nonfinite or incompatible attention results")
    return {
        "elements": a.numel(),
        "different": int((a != b).sum()),
        "max_abs": (a - b).abs().max().item(),
    }


@torch.inference_mode()
def replay(args):
    import torch_npu
    import cloud_ops_turbo as cot
    from kernels.hc.unit import reference_mix
    from kernels.reference.ops import fused_qk_gemma_rmsnorm_rope_gate

    prev = torch.load(args.residual, weights_only=True, map_location="cpu")
    cap = torch.load(args.index, weights_only=True, map_location="cpu")
    layer = cap["layer"]
    cfg = json.loads((args.checkpoint / "config.json").read_bytes())["text_config"]
    if (
        layer != prev["layer"] + 1
        or cap["tokens"] != prev["tokens"]
        or cap["ratio"] != 4
    ):
        raise ValueError("incompatible captures")
    if args.save_residual:
        args.lengths = range(1, len(cap["tokens"]) + 1)
    total = max(args.lengths)
    if min(args.lengths) < (1 if args.cold else 2048) or total > len(cap["tokens"]):
        raise ValueError("requested lengths outside replay range")
    shards = json.loads(
        next(args.checkpoint.glob("*.safetensors.index.json")).read_bytes()
    )["weight_map"]
    with ExitStack() as stack:
        handles = {}

        def load(key):
            key = f"model.language_model.layers.{layer}." + key
            p = (args.checkpoint / shards[key]).resolve()
            if not p.is_relative_to(args.checkpoint.resolve()):
                raise ValueError("shard outside checkpoint")
            if p not in handles:
                handles[p] = stack.enter_context(safe_open(p, framework="pt"))
            return handles[p].get_tensor(key).npu()

        norm, up, down, inj = [
            load("attn_hyper_connection." + k + ".weight").bfloat16()
            for k in (
                "hc_norm",
                "input_mix_weight_up",
                "input_mix_weight_down",
                "block_inject_weight",
            )
        ]
        merged = torch.cat((down, inj))

        def matrix(name):
            key = "self_attn." + name
            w = load(key + ".weight")
            if w.dtype != torch.int8 or load(key + ".weight_offset").count_nonzero():
                raise ValueError("expected symmetric W8A8")
            return w.T.contiguous(), load(key + ".weight_scale").flatten().float()

        if args.moe:
            mn, mu, md, mi = [
                load("mlp_hyper_connection." + k + ".weight").bfloat16()
                for k in (
                    "hc_norm",
                    "input_mix_weight_up",
                    "input_mix_weight_down",
                    "block_inject_weight",
                )
            ]
            mm = torch.cat((md, mi))
        qkv = [matrix(k + "_proj") for k in ("q", "k", "v")]
        outw, outs = matrix("o_proj")
        qn, kn = [
            load("self_attn." + k + "_norm.weight").bfloat16() for k in ("q", "k")
        ]
    h, kv, dim = (
        cfg[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim")
    )
    positions = torch.arange(total, device="npu")
    rp = cfg["rope_parameters"]
    width = int(dim * rp["partial_rotary_factor"])
    angles = positions[:, None] * rp["rope_theta"] ** (
        -torch.arange(0, width, 2, device="npu").float() / width
    )
    trig = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16()
    pages = (total + 127) // 128
    mapping = (
        torch.randperm(pages, generator=torch.Generator().manual_seed(871)).int().npu()
    )
    table = mapping.unsqueeze(0)
    kc = torch.empty((pages, 128, kv, dim), dtype=torch.bfloat16, device="npu")
    vc = torch.empty_like(kc)
    queries = {}
    gates = {}
    logical_k = []
    logical_v = []
    for start in range(0, total, 128):
        chunk = prev["output"][start : min(total, start + 128)].npu()
        block = reference_mix(
            chunk, norm, up, merged, cfg["hc_count"], cfg["rms_norm_eps"]
        )[0]
        a, step = torch_npu.npu_dynamic_quant(block)
        qg, k, v = [
            torch_npu.npu_quant_matmul(
                a, w, s, pertoken_scale=step, output_dtype=chunk.dtype
            )
            for w, s in qkv
        ]
        ps = positions[start : start + len(chunk)]
        q, k, gate = fused_qk_gemma_rmsnorm_rope_gate(
            qg, k, qn, kn, trig, ps, cfg["rms_norm_eps"], h, kv, dim, width
        )
        k, v = k.reshape(-1, kv, dim), v.reshape(-1, kv, dim)
        slots = mapping[ps // 128].long() * 128 + ps % 128
        kc.flatten(0, 1).index_copy_(0, slots, k)
        vc.flatten(0, 1).index_copy_(0, slots, v)
        logical_k.append(k.cpu())
        logical_v.append(v.cpu())
        for n in args.lengths:
            if start < n <= start + len(chunk):
                queries[n] = q[n - start - 1].reshape(1, h, dim).contiguous()
                gates[n] = gate[n - start - 1].reshape(1, -1).sigmoid()
    combined_cache = torch.stack((kc, vc), dim=2).reshape(-1, 4, 2, kv, dim)
    from core.kernels.unit import KernelCatalog
    from kernels.w8a8.qsa import register_group_attention

    catalog = KernelCatalog(["npu"])
    register_group_attention(catalog.register)
    desc = {"dim": dim, "page_size": 128, "heads": h, "kv_heads": kv, "bf16": 1}
    selected = catalog.select("qsa.group_attention@1", desc, "ascend").solution
    packed_attention = catalog.resolve(selected)
    packed_pages = combined_cache.reshape(pages, 128, 2, kv, dim)
    keys, values = torch.cat(logical_k), torch.cat(logical_v)
    if args.moe:
        from types import SimpleNamespace
        from models.qwen38 import w8a8
        from checkpoint_moe_replay import Catalog, load_layer
        from kernels.w8a8.unit import planned_experts
        from kernels.hc.unit import reference_combine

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
        experts = load_layer(
            args.checkpoint,
            layer,
            model,
            0,
            model.num_experts,
            torch.device("npu", 0),
            w8a8,
        )

        def complete(x, projected, injection):
            residual = reference_combine(x, projected, injection, cfg["hc_count"])
            block, _, injection2 = reference_mix(
                residual, mn, mu, mm, cfg["hc_count"], cfg["rms_norm_eps"]
            )
            moe = w8a8.forward(
                Catalog(planned_experts), model, block.float(), experts
            ).to(x.dtype)
            return reference_combine(residual, moe, injection2, cfg["hc_count"])

    if args.cold:
        from kernels.w8a8.qsa import PairedKVSequence

        # Poison uncommitted slots so an accidental read of an unwritten tail is visible.
        seq = PairedKVSequence(
            torch.full_like(packed_pages, float("nan")), mapping, packed_attention
        )
        checks = []
        output = torch.empty_like(prev["output"]) if args.save_residual else None
        for n in sorted(set(args.lengths)):
            if seq.length < n - 1:
                seq.append(
                    keys[seq.length : n - 1].npu(), values[seq.length : n - 1].npu()
                )
            seq.append(keys[n - 1 : n].npu(), values[n - 1 : n].npu())
            full, tail = divmod(n, 4)
            if full <= 512:
                group = torch.arange(full)
            else:
                scores = (
                    (
                        cap["query"][n - 1].float()
                        @ cap["compressed_keys"][:full].float().T
                    )
                    .clamp_min(0)
                    .sum(0)
                )
                group = scores.topk(512).indices
            ids = torch.cat(
                (
                    (group.sort().values[:, None] * 4 + torch.arange(4)).flatten(),
                    torch.arange(n - tail, n),
                )
            )
            q = queries[n]
            attn = seq.attend(q, group.int().npu())
            if output is not None:
                x = prev["output"][n - 1 : n].npu()
                _, _, injection = reference_mix(
                    x, norm, up, merged, cfg["hc_count"], cfg["rms_norm_eps"]
                )
                act, scale = torch_npu.npu_dynamic_quant(attn.reshape(1, -1) * gates[n])
                projected = torch_npu.npu_quant_matmul(
                    act, outw, outs, pertoken_scale=scale, output_dtype=q.dtype
                )
                output[n - 1 : n].copy_(complete(x, projected, injection).cpu())
                if n % 1024 == 0:
                    print(f"materialized {n}/{total}", flush=True)
                if n not in (1, 3, 4, 127, 128, 129, 2048, 2049, 12288, total):
                    continue
            expected = F.scaled_dot_product_attention(
                q.reshape(kv, h // kv, dim),
                keys[ids].npu().transpose(0, 1),
                values[ids].npu().transpose(0, 1),
                scale=dim**-0.5,
            ).reshape_as(q)
            diff = compare(attn, expected)
            checks.append({"length": n, **diff})
            if diff["different"]:
                raise ValueError(f"cold cache differs at {n}: {diff}")
        if output is not None:
            if not output.isfinite().all():
                raise ValueError("nonfinite QSA layer output")
            tmp = args.save_residual.with_suffix(".partial")
            torch.save(
                {"layer": layer, "tokens": prev["tokens"], "output": output}, tmp
            )
            tmp.replace(args.save_residual)
        return {
            "layer": layer,
            "selected": selected,
            "written_tokens": seq.length,
            "checks": checks,
        }
    report = []
    for n in args.lengths:
        score = (
            (cap["query"][n - 1].float() @ cap["compressed_keys"][: n // 4].float().T)
            .clamp_min(0)
            .sum(0)
        )
        group = score.topk(512).indices
        ids = (
            torch.cat(
                (
                    (group[:, None] * 4 + torch.arange(4)).flatten(),
                    torch.arange(n // 4 * 4, n),
                )
            )
            .sort()
            .values
        )
        q = queries[n]
        qcpu = q.cpu().squeeze(0).float().reshape(kv, h // kv, dim)
        logits = (
            qcpu @ keys[ids].transpose(0, 1).float().transpose(-1, -2)
        ) * dim**-0.5
        oracle = (
            (logits.softmax(-1) @ values[ids].transpose(0, 1).float())
            .reshape_as(q)
            .bfloat16()
        )
        idx = group.int().npu()[None, None, :].expand(kv, 1, -1).contiguous()
        counts = torch.full((kv, 1), 512, dtype=torch.int32, device="npu")
        lengths = torch.tensor([n], dtype=torch.int32, device="npu")
        cu = torch.tensor([0, 1], dtype=torch.int64, device="npu")
        logical = ids.npu()

        def eager(token_ids=logical):
            slots = mapping[token_ids // 128].long() * 128 + token_ids % 128
            k = kc.flatten(0, 1)[slots].transpose(0, 1)
            v = vc.flatten(0, 1)[slots].transpose(0, 1)
            return F.scaled_dot_product_attention(
                q.reshape(kv, h // kv, dim), k, v, scale=dim**-0.5
            ).reshape_as(q)

        ordered = group.sort().values
        if n % 4:
            ordered = torch.cat((ordered, torch.tensor([n // 4])))
        ordered = ordered.int().npu()

        def grouped(groups=ordered):
            return packed_attention(q, packed_pages, mapping, groups, len(ids))

        # Both steps start with device-resident group ids and the incoming KV row.
        slot = mapping[(n - 1) // 128].long().reshape(1) * 128 + (n - 1) % 128
        new_k = keys[n - 1 : n].npu()
        new_v = values[n - 1 : n].npu()
        raw_groups = group.int().npu()
        tail = torch.arange(n // 4 * 4, n, device="npu", dtype=torch.int32)
        tail_group = raw_groups.new_tensor([n // 4])
        offsets = torch.arange(4, device="npu", dtype=torch.int32)

        def separate_step():
            kc.flatten(0, 1).index_copy_(0, slot, new_k)
            vc.flatten(0, 1).index_copy_(0, slot, new_v)
            token_ids = (raw_groups.sort().values[:, None] * 4 + offsets).flatten()
            if n % 4:
                token_ids = torch.cat((token_ids, tail))
            return eager(token_ids)

        def paired_step():
            combined_cache.flatten(0, 1).index_copy_(
                0, slot, torch.stack((new_k, new_v), dim=1)
            )
            groups = raw_groups.sort().values
            if n % 4:
                groups = torch.cat((groups, tail_group))
            return grouped(groups)

        def fused():
            return cot.cloud_generic_block_sparse_attention(
                q,
                kc,
                vc,
                idx,
                counts,
                [1, 4],
                metadata=None,
                block_table=table,
                softmax_scale=dim**-0.5,
                cu_seqlens_q=cu,
                seqused_kv=lengths,
                layout_q="TND",
                layout_kv="PA_BBND",
                layout_sparse_pattern=4,
                mask_mode=1,
                quant_mode=0,
                softmax_precision=0,
                residual_block_mode=1,
                is_consistent_topk=False,
            )[0].reshape_as(q)

        def project(x):
            a, s = torch_npu.npu_dynamic_quant(x.reshape(1, -1) * gates[n])
            return torch_npu.npu_quant_matmul(
                a, outw, outs, pertoken_scale=s, output_dtype=q.dtype
            )

        e, f = eager(), fused()
        errors = {
            "eager_cpu": compare(e, oracle),
            "fused_cpu": compare(f, oracle),
            "fused_eager": compare(f, e),
            "projected_fused_eager": compare(project(f), project(e)),
            "projected_fused_cpu": compare(project(f), project(oracle.npu())),
        }
        g = grouped()
        errors["grouped_eager"] = compare(g, e)
        errors["projected_grouped_eager"] = compare(project(g), project(e))
        if args.moe:
            x = prev["output"][n - 1 : n].npu()
            _, _, injection = reference_mix(
                x, norm, up, merged, cfg["hc_count"], cfg["rms_norm_eps"]
            )

            gold = complete(x, project(e), injection)
            errors["layer_fused_eager"] = compare(
                complete(x, project(f), injection), gold
            )
            errors["layer_grouped_eager"] = compare(
                complete(x, project(g), injection), gold
            )
        errors["paired_step_separate_step"] = compare(paired_step(), separate_step())
        backends = {"eager": eager, "grouped": grouped, "fused": fused}
        backends.update(separate_step=separate_step, paired_step=paired_step)
        samples = {k: [] for k in backends}
        for name in [*backends, *reversed(backends)] * 2:
            fn = backends[name]
            torch_npu.npu.synchronize()
            start = time.perf_counter()
            for _ in range(args.repeats):
                fn()
            torch_npu.npu.synchronize()
            samples[name].append((time.perf_counter() - start) * 1000 / args.repeats)
        report.append(
            dict(
                length=n,
                tail=n % 4,
                errors=errors,
                samples_ms=samples,
                median_ms={k: median(v) for k, v in samples.items()},
            )
        )
    return {
        "layer": layer,
        "selected": selected,
        "heads": h,
        "kv_heads": kv,
        "oracle": "CPU FP32, shared top-k groups",
        "report": report,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "residual", "index", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument(
        "--lengths", type=int, nargs="+", default=[12288, 12289, 12290, 12291, 12987]
    )
    p.add_argument(
        "--moe",
        action="store_true",
        help="compare full residuals after the shared and routed experts",
    )
    p.add_argument(
        "--cold",
        action="store_true",
        help="incrementally append checkpoint KV and compare with chronological KV rows",
    )
    p.add_argument("--sweep", nargs=2, type=int, metavar=("FIRST", "LAST"))
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument(
        "--save-residual",
        type=Path,
        help="materialize the complete causal QSA/MoE layer for downstream replay",
    )
    args = p.parse_args()
    if args.save_residual:
        args.moe = args.cold = True
    if args.sweep:
        if args.sweep[1] < args.sweep[0]:
            p.error("empty sweep")
        args.lengths = range(args.sweep[0], args.sweep[1] + 1)
    if args.repeats < 1:
        p.error("repeats must be positive")
    sys.path.insert(0, str(args.workspace.resolve() / "engine"))
    args.output.write_text(json.dumps(replay(args), indent=2) + "\n")
