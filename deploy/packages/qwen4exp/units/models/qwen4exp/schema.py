"""Checkpoint-to-worker weight schema, kept independent of torch for inventory audits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .config import Qwen4ExpConfig, TextConfig

MAIN = "model.language_model"
MTP = "mtp"


@dataclass(frozen=True)
class WeightSpec:
    name: str
    shape: tuple[int, ...]
    format: str
    source: str = ""


def _w(name: str, shape: Iterable[int], fmt: str, source: str = "") -> WeightSpec:
    return WeightSpec(name, tuple(shape), fmt, source or name)


def _hc_bank(prefix: str, fmt: str, text: TextConfig) -> list[WeightSpec]:
    width, rank = text.residual_width, text.hc_rank
    return [
        _w(prefix + "hc_norm.weight", (width,), fmt),
        _w(prefix + "input_mix_weight_down.weight", (rank, width), fmt),
        _w(prefix + "input_mix_weight_up.weight", (width, rank), fmt),
    ]


def _layer_hc(prefix: str, text: TextConfig, dtype: str) -> list[WeightSpec]:
    out: list[WeightSpec] = []
    for branch in ("attn", "mlp"):
        base = f"{prefix}{branch}_hyper_connection."
        out += _hc_bank(base, dtype, text)
        out.append(_w(base + "block_inject_weight.weight", (text.hc_streams, text.residual_width), dtype))
    return out


def _attention(prefix: str, text: TextConfig, fmt: str, dtype: str) -> list[WeightSpec]:
    quantized = fmt == "i8"
    out: list[WeightSpec] = []
    projections = {
        "q_proj": (text.q_projection_width, text.hidden),
        "k_proj": (text.kv_projection_width, text.hidden),
        "v_proj": (text.kv_projection_width, text.hidden),
        "o_proj": (text.hidden, text.heads * text.head_dim),
        "indexer.index_qk_proj": (text.indexer_projection_width, text.hidden),
    }
    for name, shape in projections.items():
        base = f"{prefix}self_attn.{name}."
        out.append(_w(base + "weight", shape, fmt))
        if quantized:
            out.append(_w(base + "weight_scale", (shape[0],), "f32"))
    out += [
        _w(prefix + "self_attn.q_norm.weight", (text.head_dim,), dtype),
        _w(prefix + "self_attn.k_norm.weight", (text.head_dim,), dtype),
        _w(prefix + "self_attn.indexer.q_layernorm.weight", (text.indexer_dim,), dtype),
        _w(prefix + "self_attn.indexer.k_layernorm.weight", (text.indexer_dim,), dtype),
    ]
    return out


def _gdn(prefix: str, text: TextConfig, dtype: str) -> list[WeightSpec]:
    base = prefix + "linear_attn."
    out = [
        WeightSpec(base + "in_proj_qkvz.weight", (text.gdn_qkv_width + text.gdn_value_width, text.hidden), dtype),
        WeightSpec(base + "in_proj_ba.weight", (2 * text.linear_value_heads, text.hidden), dtype),
    ]
    shapes = {
        "conv1d.weight": (text.gdn_qkv_width, 1, text.linear_conv),
        "norm.weight": (text.linear_value_dim,),
        "out_proj.weight": (text.hidden, text.gdn_value_width),
        "dt_bias": (text.linear_value_heads,),
    }
    out += [_w(base + name, shape, dtype) for name, shape in shapes.items()]
    out.append(_w(base + "A_log", (text.linear_value_heads,), "f32"))
    return out


def _ple(prefix: str, text: TextConfig, shard_rows: int, dtype: str, *, host_ple: bool) -> list[WeightSpec]:
    if shard_rows < 1:
        raise ValueError("PLE shard rows must be positive")
    base = prefix + "ple."
    out = [
        _w(base + "conv1d.weight", (text.residual_width, 1, text.ple_conv), dtype),
        _w(base + "key_proj.weight", (text.residual_width, text.hidden), dtype),
        _w(base + "value_proj.weight", (text.hidden, text.hidden), dtype),
        _w(base + "norm_conv.weight", (text.residual_width,), dtype),
        _w(base + "norm_key.weight", (text.residual_width,), dtype),
        _w(base + "norm_query.weight", (text.residual_width,), dtype),
    ]
    embedding = base + "ple_embedding."
    head_count = text.ple_heads
    out += [
        _w(embedding + "layer_multipliers", (text.ngram,), "i64"),
        _w(embedding + "ngram_heads_offsets", (head_count,), "i64"),
        _w(embedding + "ngram_heads_vocab_sizes", (head_count,), "i64"),
    ]
    if text.ple_head_width * head_count != text.hidden:
        raise ValueError("PLE embedding heads do not divide hidden size")
    if not host_ple:
        out += [
            _w(embedding + f"ngram_embedding.shard_{shard}.weight", (shard_rows, text.ple_head_width), dtype)
            for shard in range(text.ngram_parts)
        ]
    return out


def ple_shard_specs(config: Qwen4ExpConfig, *, ple_shard_rows: int | None = None,
                    dtype: str = "bf16") -> list[WeightSpec]:
    """The ngram embedding shards: host memory, gathered per token, never device weights."""
    text = config.text
    rows = text.ple_shard_rows if ple_shard_rows is None else ple_shard_rows
    if rows < 1:
        raise ValueError("PLE shard rows must be positive")
    out: list[WeightSpec] = []
    for layer in text.ple_layer_ids:
        base = f"{MAIN}.layers.{layer - 1}.ple.ple_embedding.ngram_embedding."
        out += [_w(base + f"shard_{shard}.weight", (rows, text.ple_head_width), dtype)
                for shard in range(text.ngram_parts)]
    return out


def _moe(prefix: str, text: TextConfig, fmt: str, expert_start: int, expert_count: int, dtype: str) -> list[WeightSpec]:
    base = prefix + "mlp."
    out = [_w(base + "gate.weight", (text.experts, text.hidden), dtype)]
    # Individual checkpoint experts become contiguous local banks. Gate/up share one bank
    # so both W8A8 and floating MTP use the same model-side contract.
    out += [
        WeightSpec(base + "experts.gate_up", (expert_count, 2 * text.expert_inner, text.hidden), fmt),
        WeightSpec(base + "experts.down", (expert_count, text.hidden, text.expert_inner), fmt),
    ]
    if fmt == "i8":
        for name, width in (("gate", text.expert_inner), ("up", text.expert_inner), ("down", text.hidden)):
            out.append(WeightSpec(base + f"experts.{name}_scales", (expert_count, width), "f32"))
    for name, shape in {
        "shared_expert.gate_proj.weight": (text.shared_inner, text.hidden),
        "shared_expert.up_proj.weight": (text.shared_inner, text.hidden),
        "shared_expert.down_proj.weight": (text.hidden, text.shared_inner),
        "shared_expert_gate.weight": (1, text.hidden),
    }.items():
        out.append(_w(base + name, shape, "f32"))
    return out


def _validate_expert_range(text: TextConfig, start: int, count: int | None) -> int:
    count = text.experts - start if count is None else count
    if start < 0 or count < 1 or start + count > text.experts:
        raise ValueError("invalid local routed-expert interval")
    return count


def weight_specs(
    config: Qwen4ExpConfig,
    *,
    expert_start: int = 0,
    expert_count: int | None = None,
    include_mtp: bool = True,
    ple_shard_rows: int | None = None,
    dtype: str = "bf16",
    host_ple: bool = True,
) -> list[WeightSpec]:
    """Declare every language-model tensor; the separately loaded vision tower is excluded.

    ``host_ple`` (the default) keeps the ngram embedding shards out of the device weights: the
    table lives in host memory and only gathered rows reach the device (see ``PleHostTable``;
    the reference deployment runs the engram embedding with ``cpu_offload``). ``ple_shard_rows``
    overrides the layout derived from the config's ngram vocabulary; tests and random
    checkpoints use it to keep the table small.
    """
    text = config.text
    local = _validate_expert_range(text, expert_start, expert_count)
    shard_rows = text.ple_shard_rows if ple_shard_rows is None else ple_shard_rows
    out = [
        _w(MAIN + ".embed_tokens.weight", (text.vocab, text.hidden), dtype),
        _w("lm_head.weight", (text.vocab, text.hidden), dtype),
        *_hc_bank(MAIN + ".hyper_connection_mixer.", dtype, text),
    ]
    for layer, kind in enumerate(text.layer_types):
        prefix = f"{MAIN}.layers.{layer}."
        out += _layer_hc(prefix, text, dtype)
        out += _gdn(prefix, text, dtype) if kind == "linear_attention" else _attention(prefix, text, "i8", dtype)
        out += _moe(prefix, text, "i8", expert_start, local, dtype)
        if layer + 1 in text.ple_layer_ids:
            out += _ple(prefix, text, shard_rows, dtype, host_ple=host_ple)
    if include_mtp:
        if text.mtp.layers != 1:
            raise ValueError("the current weight mapper supports the target's single MTP layer")
        out += [
            _w(MTP + ".fc_embedding.weight", (text.hidden, text.hidden), dtype),
            _w(MTP + ".fc_hidden.weight", (text.hidden, text.hidden), dtype),
            _w(MTP + ".pre_fc_norm_embedding.weight", (text.hidden,), dtype),
            _w(MTP + ".pre_fc_norm_hidden.weight", (text.residual_width,), dtype),
            *_hc_bank(MTP + ".hyper_connection_mixer.", dtype, text),
        ]
        for layer in range(text.mtp.layers):
            prefix = f"{MTP}.layers.{layer}."
            out += _layer_hc(prefix, text, dtype)
            out += _attention(prefix, text, dtype, dtype)
            out += _moe(prefix, text, dtype, expert_start, local, dtype)
    names = [item.name for item in out]
    if len(names) != len(set(names)):
        raise AssertionError("duplicate internal Qwen4Exp weight declaration")
    return out
