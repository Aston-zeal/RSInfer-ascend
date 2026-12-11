"""Build text QSA index queries and compressed keys from a checkpoint layer replay."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open


@torch.inference_mode()
def project(checkpoint, inputs):
    import torch_npu
    from kernels.hc.unit import reference_mix
    from kernels.reference.ops import gemma_rms_norm, rope

    previous = torch.load(inputs, map_location="cpu", weights_only=True)
    layer = previous["layer"] + 1
    cfg = json.loads((checkpoint / "config.json").read_bytes())["text_config"]
    if cfg["layer_types"][layer] != "full_attention":
        raise ValueError("expected full-attention weights")
    x = previous["output"]
    n = len(previous["tokens"])
    if x.shape != (n, cfg["hc_count"] * cfg["hidden_size"]):
        raise ValueError("residual shape does not match checkpoint")
    shards = json.loads(next(checkpoint.glob("*.safetensors.index.json")).read_bytes())[
        "weight_map"
    ]
    with ExitStack() as stack:
        handles = {}

        def load(name):
            key = f"model.language_model.layers.{layer}." + name
            path = (checkpoint / shards[key]).resolve()
            if not path.is_relative_to(checkpoint.resolve()):
                raise ValueError("checkpoint shard outside model directory")
            if path not in handles:
                handles[path] = stack.enter_context(safe_open(path, framework="pt"))
            return handles[path].get_tensor(key).npu()

        prefix = "self_attn.indexer."
        w = load(prefix + "index_qk_proj.weight").T.contiguous()
        scales = load(prefix + "index_qk_proj.weight_scale").flatten().float()
        if (
            w.dtype != torch.int8
            or load(prefix + "index_qk_proj.weight_offset").count_nonzero()
        ):
            raise ValueError("expected symmetric W8A8 projection")
        qnorm, knorm = [
            load(prefix + k + ".weight").bfloat16()
            for k in ("q_layernorm", "k_layernorm")
        ]
        norm, up, down, inject = [
            load("attn_hyper_connection." + k + ".weight").bfloat16()
            for k in (
                "hc_norm",
                "input_mix_weight_up",
                "input_mix_weight_down",
                "block_inject_weight",
            )
        ]
        # First query head uses the first KV head under grouped-query attention.
        hdim = cfg["head_dim"]
        head_weights = []
        head_scales = []
        for projection in ("q_proj", "k_proj", "v_proj"):
            key = "self_attn." + projection
            if load(key + ".weight_offset")[:hdim].count_nonzero():
                raise ValueError("expected symmetric attention projection")
            head_weights.append(load(key + ".weight")[:hdim])
            head_scales.append(load(key + ".weight_scale")[:hdim].flatten().float())
        head_norms = [
            load("self_attn." + key + ".weight").bfloat16()
            for key in ("q_norm", "k_norm")
        ]
    head_weight = torch.cat(head_weights).T.contiguous()
    head_scale = torch.cat(head_scales)
    head_projections = []
    merged = torch.cat((down, inject))
    projected = []
    for chunk in x.split(128):
        block = reference_mix(
            chunk.npu(), norm, up, merged, cfg["hc_count"], cfg["rms_norm_eps"]
        )[0]
        a, step = torch_npu.npu_dynamic_quant(block)
        head_projections.append(
            torch_npu.npu_quant_matmul(
                a,
                head_weight,
                head_scale,
                pertoken_scale=step,
                output_dtype=torch.bfloat16,
            )
        )
        projected.append(
            torch_npu.npu_quant_matmul(
                a, w, scales, pertoken_scale=step, output_dtype=torch.bfloat16
            )
        )
    dim = cfg["indexer_head_dim"]
    nq = cfg["indexer_n_heads"]
    if cfg["indexer_kv_heads"] != 1:
        raise ValueError("expected a single index KV head")
    q, k = torch.cat(projected).split((dim * nq, dim), dim=-1)
    ratio = cfg["indexer_compress_ratio"]
    count = n // ratio
    pooled = k[: count * ratio].reshape(count, ratio, dim).float().mean(1).to(k.dtype)
    pos = torch.arange(n, device=k.device)
    params = cfg["rope_parameters"]
    # The indexer reuses the main attention's rotary embedding, including its width.
    width = int(cfg["head_dim"] * params["partial_rotary_factor"])
    freq = params["rope_theta"] ** (
        -torch.arange(0, width, 2, device=k.device).float() / width
    )
    angles = pos[:, None] * freq
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(k.dtype)

    def normalized_rotary(t, gamma, positions):
        normed = gemma_rms_norm(
            t.reshape(-1, t.shape[-1]), gamma, cfg["rms_norm_eps"]
        ).reshape_as(t)
        return rope(positions, normed, normed, t.shape[-1], width, cache)[0]

    query = normalized_rotary(q.reshape(n, nq, dim), qnorm, pos)
    keys = normalized_rotary(pooled, knorm, pos[: count * ratio : ratio])
    if not (query.isfinite().all() and keys.isfinite().all()):
        raise ValueError("nonfinite index projection")
    hq, hk, hv = torch.cat(head_projections).split(hdim, dim=-1)
    hq = normalized_rotary(hq, head_norms[0], pos)
    hk = normalized_rotary(hk, head_norms[1], pos)
    if not all(v.isfinite().all() for v in (hq, hk, hv)):
        raise ValueError("nonfinite diagnostic attention head")
    return {
        "head_query": hq.cpu(),
        "head_key": hk.cpu(),
        "head_value": hv.cpu(),
        "query": query.cpu(),
        "compressed_keys": keys.cpu(),
        "layer": layer,
        "tokens": previous["tokens"],
        "ratio": ratio,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workspace", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.workspace.resolve() / "engine"))
    torch.save(project(args.checkpoint, args.inputs), args.output)
