"""Qwen4Exp's strict configuration boundary, torch-free and shared across the package's units.

Kept outside the ``models.qwen4exp`` unit directory so the layer unit can parse the served
config without importing another unit's code; ``models.qwen4exp.config`` re-exports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


def _positive(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _is_prime(value: int) -> bool:
    """Miller-Rabin for the 64-bit range the ngram vocabulary uses."""
    if value < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if value % small == 0:
            return value == small
    exponent, shifts = value - 1, 0
    while exponent % 2 == 0:
        exponent, shifts = exponent // 2, shifts + 1
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if base % value == 0:
            continue
        witness = pow(base, exponent, value)
        if witness in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            witness = pow(witness, 2, value)
            if witness == value - 1:
                break
        else:
            return False
    return True


def _nth_prime_after(start: int, count: int) -> int:
    """The ``count``-th prime strictly greater than ``start`` (upstream's vocabulary layout)."""
    prime = int(start)
    for _ in range(count):
        candidate = prime + 1
        if candidate <= 2:
            prime = 2
            continue
        if candidate % 2 == 0:
            candidate += 1
        while not _is_prime(candidate):
            candidate += 2
        prime = candidate
    return prime


def ple_vocab_sizes(vocab_base: int, heads: int) -> list[int]:
    """The per-head ngram vocabulary sizes of the upstream layout, from the config alone."""
    return [_nth_prime_after(vocab_base - 1, head + 1) for head in range(heads)]


def ple_shard_rows(vocab_base: int, heads: int, multiple: int, parts: int) -> int:
    """Rows in each ngram-embedding shard, from the upstream layout, without the checkpoint.

    Every head gets its own prime-size vocabulary, the sum is padded to ``multiple`` and split
    into ``parts`` equal shards; the real checkpoint's 128 shards of 2500012 rows follow from
    the target config alone, which is what lets the weights be declared before any file is read.
    """
    total = sum(ple_vocab_sizes(vocab_base, heads))
    padded = (total + multiple - 1) // multiple * multiple
    return (padded + parts - 1) // parts


@dataclass(frozen=True)
class RopeConfig:
    theta: float
    partial_factor: float
    mrope_section: tuple[int, int, int]
    interleaved: bool

    @staticmethod
    def from_hf(raw: Mapping[str, Any], text: Mapping[str, Any]) -> RopeConfig:
        source = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
        result = RopeConfig(
            float(source.get("rope_theta", raw.get("rope_theta", 0.0))),
            float(source.get("partial_rotary_factor", raw.get("partial_rotary_factor", 1.0))),
            tuple(source.get("mrope_section", ())),
            bool(source.get("mrope_interleaved", False)),
        )
        if result.theta <= 0 or not 0 < result.partial_factor <= 1:
            raise ValueError("invalid Qwen4Exp rotary theta or partial factor")
        if len(result.mrope_section) != 3 or any(_positive(v, "mrope_section") < 1 for v in result.mrope_section):
            raise ValueError("Qwen4Exp needs three non-empty mRoPE sections")
        if not result.interleaved:
            raise ValueError("the Qwen4Exp reference path requires interleaved mRoPE")
        width = _positive(text.get("head_dim"), "head_dim") * result.partial_factor
        if width != int(width) or int(width) % 2 or sum(result.mrope_section) * 2 != int(width):
            raise ValueError("mRoPE sections do not cover the partial rotary width")
        return result


@dataclass(frozen=True)
class MtpConfig:
    layers: int
    layer_types: tuple[str, ...]
    hybrid: bool
    dedicated_embeddings: bool
    hidden_source_layer: int | None
    rope_theta: float

    @staticmethod
    def from_hf(text: Mapping[str, Any]) -> MtpConfig:
        raw = text.get("mtp") or {}
        count = _positive(text.get("mtp_num_hidden_layers", raw.get("num_hidden_layers", 1)), "mtp layers")
        kinds = tuple(raw.get("layer_types") or ("full_attention",) * count)
        result = MtpConfig(
            count,
            kinds,
            bool(raw.get("hybrid", True)),
            bool(text.get("mtp_use_dedicated_embeddings", False)),
            raw.get("mtp_use_hidden_state_from_layer"),
            float(raw.get("rope_theta", (text.get("rope_parameters") or {}).get("rope_theta", 0.0))),
        )
        if len(kinds) != count or set(kinds) != {"full_attention"}:
            raise ValueError("this adaptation requires full-attention-only MTP layers")
        if not result.hybrid or result.dedicated_embeddings:
            raise ValueError("MTP must be hybrid and share the target embeddings")
        if result.hidden_source_layer is not None:
            raise ValueError("an explicit MTP hidden-source layer needs a different state handoff")
        if result.rope_theta <= 0:
            raise ValueError("invalid MTP rotary theta")
        return result


def assert_ple_layer_subset(text: "TextConfig") -> None:
    """Fail closed when a declared PLE layer is outside the served decoder layers.

    The engine's ``--layers N`` cut is generic (it shortens ``num_hidden_layers``/
    ``layer_types`` without knowing model-specific layer ids), so the parser drops PLE layer
    numbers past the cut; this assertion is the second, runtime-side guard for any config that
    reaches the model with a PLE layer the subset does not contain.
    """
    beyond = [layer for layer in text.ple_layer_ids if not 1 <= layer <= text.layers]
    if beyond:
        raise ValueError(
            f"declared PLE layers {beyond} are outside the served decoder layers 1..{text.layers}: "
            "a layer subset without the PLE layer must not declare it")


@dataclass(frozen=True)
class TextConfig:
    """The text tower. ``ple_layer_ids`` are 1-based decoder layer numbers (config convention)."""
    hidden: int
    vocab: int
    eos: int
    layers: int
    layer_types: tuple[str, ...]
    full_attention_interval: int
    heads: int
    kv_heads: int
    head_dim: int
    linear_key_heads: int
    linear_value_heads: int
    linear_key_dim: int
    linear_value_dim: int
    linear_conv: int
    experts: int
    top_k: int
    expert_inner: int
    shared_inner: int
    norm_topk_prob: bool
    output_gate: str
    hc_streams: int
    hc_rank: int
    eps: float
    indexer_heads: int
    indexer_kv_heads: int
    indexer_dim: int
    indexer_budget: int
    indexer_compress: int
    ngram: int
    ngram_vocab_base: int
    ngram_parts: int
    heads_per_ngram: int
    ngram_multiple: int
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv: int
    ple_shard_rows: int
    max_positions: int
    mamba_ssm_dtype: str
    mtp: MtpConfig
    rope: RopeConfig

    @staticmethod
    def from_hf(raw: Mapping[str, Any]) -> TextConfig:
        kinds = tuple(raw.get("layer_types") or ())
        layers = _positive(raw.get("num_hidden_layers"), "num_hidden_layers")
        if len(kinds) != layers or not set(kinds) <= {"linear_attention", "full_attention"}:
            raise ValueError("layer_types must describe every linear/full decoder layer")
        interval = _positive(raw.get("full_attention_interval"), "full_attention_interval")
        expected_full = {i for i in range(layers) if (i + 1) % interval == 0}
        if {i for i, kind in enumerate(kinds) if kind == "full_attention"} != expected_full:
            raise ValueError("full-attention layers disagree with full_attention_interval")
        experts = _positive(raw.get("num_experts"), "num_experts")
        top_k = _positive(raw.get("num_experts_per_tok"), "num_experts_per_tok")
        if top_k > experts:
            raise ValueError("num_experts_per_tok exceeds the routed expert count")
        heads = _positive(raw.get("num_attention_heads"), "num_attention_heads")
        kv_heads = _positive(raw.get("num_key_value_heads"), "num_key_value_heads")
        if heads % kv_heads:
            raise ValueError("attention heads must be divisible by KV heads")
        key_heads = _positive(raw.get("linear_num_key_heads"), "linear_num_key_heads")
        value_heads = _positive(raw.get("linear_num_value_heads"), "linear_num_value_heads")
        if value_heads % key_heads:
            raise ValueError("GDN value heads must be divisible by key heads")
        eps = float(raw.get("rms_norm_eps", 0.0))
        if eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        rope = RopeConfig.from_hf(raw, raw)
        ple_ids = tuple(_positive(v, "ple_layer_ids") for v in raw.get("ple_layer_ids", ()))
        # ``rsinfer serve --layers N`` cuts ``num_hidden_layers``/``layer_types`` generically and
        # cannot know this family's model-specific ``ple_layer_ids``; an id past the cut names a
        # layer that is not served, so drop it instead of leaving a PLE layer in the config that
        # no layer of the subset uses.
        ple_ids = tuple(layer for layer in ple_ids if layer <= layers)
        ngram = _positive(raw.get("ngram_size"), "ngram_size")
        heads_per_ngram = _positive(raw.get("heads_per_ngram"), "heads_per_ngram")
        ngram_parts = _positive(raw.get("split_ngram_parts"), "split_ngram_parts")
        ngram_multiple = _positive(raw.get("make_ngram_vocab_size_divisible_by"), "ngram vocabulary multiple")
        ngram_heads = (ngram - 1) * heads_per_ngram
        override = raw.get("ple_shard_rows")
        shard_rows = (ple_shard_rows(_positive(raw.get("ngram_vocab_size_base"), "ngram_vocab_size_base"),
                                     ngram_heads, ngram_multiple, ngram_parts)
                      if override is None else _positive(override, "ple_shard_rows"))
        result = TextConfig(
            hidden=_positive(raw.get("hidden_size"), "hidden_size"),
            vocab=_positive(raw.get("vocab_size"), "vocab_size"),
            eos=_nonnegative(raw.get("eos_token_id"), "eos_token_id"),
            layers=layers,
            layer_types=kinds,
            full_attention_interval=interval,
            heads=heads,
            kv_heads=kv_heads,
            head_dim=_positive(raw.get("head_dim"), "head_dim"),
            linear_key_heads=key_heads,
            linear_value_heads=value_heads,
            linear_key_dim=_positive(raw.get("linear_key_head_dim"), "linear_key_head_dim"),
            linear_value_dim=_positive(raw.get("linear_value_head_dim"), "linear_value_head_dim"),
            linear_conv=_positive(raw.get("linear_conv_kernel_dim"), "linear_conv_kernel_dim"),
            experts=experts,
            top_k=top_k,
            expert_inner=_positive(raw.get("moe_intermediate_size"), "moe_intermediate_size"),
            shared_inner=_positive(raw.get("shared_expert_intermediate_size"), "shared_expert_intermediate_size"),
            norm_topk_prob=bool(raw.get("norm_topk_prob", True)),
            output_gate=str(raw.get("output_gate_type", "sigmoid")),
            hc_streams=_positive(raw.get("hc_count"), "hc_count"),
            hc_rank=_positive(raw.get("hc_lowrank"), "hc_lowrank"),
            eps=eps,
            indexer_heads=_positive(raw.get("indexer_n_heads"), "indexer_n_heads"),
            indexer_kv_heads=_positive(raw.get("indexer_kv_heads"), "indexer_kv_heads"),
            indexer_dim=_positive(raw.get("indexer_head_dim"), "indexer_head_dim"),
            # Isolated Qwen3.8 experiment. Internally QSA consumes counts of full groups.
            indexer_budget=(512 if raw.get("indexer_budget")==2048 and raw.get("indexer_compress_ratio")==4
                            else _positive(raw.get("indexer_budget"), "indexer_budget")),
            indexer_compress=_positive(raw.get("indexer_compress_ratio"), "indexer_compress_ratio"),
            ngram=ngram,
            ngram_vocab_base=_positive(raw.get("ngram_vocab_size_base"), "ngram_vocab_size_base"),
            ngram_parts=ngram_parts,
            heads_per_ngram=heads_per_ngram,
            ngram_multiple=ngram_multiple,
            ple_layer_ids=ple_ids,
            ple_embed_dim=_positive(raw.get("ple_embed_dim"), "ple_embed_dim"),
            ple_conv=_positive(raw.get("ple_conv_kernel_size"), "ple_conv_kernel_size"),
            ple_shard_rows=shard_rows,
            max_positions=_positive(raw.get("max_position_embeddings"), "max_position_embeddings"),
            mamba_ssm_dtype=str(raw.get("mamba_ssm_dtype", "float32")),
            mtp=MtpConfig.from_hf(raw),
            rope=rope,
        )
        if result.output_gate != "sigmoid":
            raise ValueError("only the sigmoid QSA output gate is supported")
        if result.ple_embed_dim != result.hidden or result.ngram != 3 or result.indexer_compress != 4:
            raise ValueError("unsupported PLE width/ngram or QSA compression ratio")
        if result.mamba_ssm_dtype != "float32":
            raise ValueError("the target GDN recurrent state must remain FP32")
        if len(result.ple_layer_ids) > 1:
            raise ValueError("this adaptation expects at most one PLE layer")
        assert_ple_layer_subset(result)
        if result.ple_layer_ids and result.ple_shard_rows * result.ngram_parts < result.ple_heads:
            raise ValueError("the PLE table cannot give every ngram head a row")
        return result

    @property
    def residual_width(self) -> int:
        return self.hidden * self.hc_streams

    @property
    def ple_heads(self) -> int:
        """Ngram head count: one group per ngram size above one, times the heads of each."""
        return (self.ngram - 1) * self.heads_per_ngram

    @property
    def ple_head_width(self) -> int:
        return self.ple_embed_dim // self.ple_heads

    @property
    def q_projection_width(self) -> int:
        # Qwen4Exp QSA q_proj carries the sigmoid output gate in its second half.
        return 2 * self.heads * self.head_dim

    @property
    def kv_projection_width(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def indexer_projection_width(self) -> int:
        return (self.indexer_heads + self.indexer_kv_heads) * self.indexer_dim

    @property
    def gdn_qkv_width(self) -> int:
        return self.linear_key_heads * self.linear_key_dim * 2 + self.linear_value_heads * self.linear_value_dim

    @property
    def gdn_value_width(self) -> int:
        return self.linear_value_heads * self.linear_value_dim


@dataclass(frozen=True)
class VisionConfig:
    depth: int
    hidden: int
    intermediate: int
    heads: int
    output: int
    patch: int
    temporal_patch: int
    merge: int
    positions: int
    deepstack: tuple[int, ...]

    @staticmethod
    def from_hf(raw: Mapping[str, Any], text: TextConfig) -> VisionConfig:
        result = VisionConfig(
            _positive(raw.get("depth"), "vision depth"),
            _positive(raw.get("hidden_size"), "vision hidden_size"),
            _positive(raw.get("intermediate_size"), "vision intermediate_size"),
            _positive(raw.get("num_heads"), "vision num_heads"),
            _positive(raw.get("out_hidden_size"), "vision out_hidden_size"),
            _positive(raw.get("patch_size"), "vision patch_size"),
            _positive(raw.get("temporal_patch_size"), "vision temporal_patch_size"),
            _positive(raw.get("spatial_merge_size"), "vision spatial_merge_size"),
            _positive(raw.get("num_position_embeddings"), "vision num_position_embeddings"),
            tuple(raw.get("deepstack_visual_indexes") or ()),
        )
        if result.output != text.hidden or result.hidden % result.heads:
            raise ValueError("incompatible vision projection or head layout")
        if result.deepstack:
            raise ValueError("deepstack visual injections need a separate residual path")
        return result


@dataclass(frozen=True)
class Qwen4ExpConfig:
    text: TextConfig
    vision: VisionConfig | None
    image_token: int
    video_token: int
    language_model_only: bool

    @staticmethod
    def from_hf(raw: Mapping[str, Any]) -> Qwen4ExpConfig:
        if raw.get("model_type") != "qwen4_exp" or "Qwen4ExpForConditionalGeneration" not in raw.get("architectures", ()):
            raise ValueError("expected Qwen4ExpForConditionalGeneration with model_type=qwen4_exp")
        text = TextConfig.from_hf(raw.get("text_config") or {})
        language_only = bool(raw.get("language_model_only", False))
        vision_raw = raw.get("vision_config")
        if not language_only and not isinstance(vision_raw, Mapping):
            raise ValueError("a multimodal Qwen4Exp checkpoint needs vision_config")
        return Qwen4ExpConfig(
            text,
            VisionConfig.from_hf(vision_raw or {}, text) if vision_raw is not None else None,
            _nonnegative(raw.get("image_token_id"), "image_token_id"),
            _nonnegative(raw.get("video_token_id"), "video_token_id"),
            language_only,
        )

    @staticmethod
    def from_json(text: str) -> Qwen4ExpConfig:
        import json

        raw = json.loads(text)
        if not isinstance(raw, dict):
            raise ValueError("Qwen4Exp config.json must contain an object")
        return Qwen4ExpConfig.from_hf(raw)


def hf_config(path: str, inline: Mapping[str, Any]) -> Mapping[str, Any]:
    """The served config: the deploy-time resolved ``model.hf_config``, else ``config.json``.

    The deploy layer resolves the checkpoint config and applies ``--layers`` to it (it shortens
    ``num_hidden_layers``/``layer_types``), then publishes the result as ``model.hf_config``
    while ``model.path`` keeps pointing at the complete checkpoint. Reading ``config.json``
    unconditionally would silently serve the uncut model: the mapper would declare every layer's
    weights and the worker would allocate the full checkpoint on one card. So the inline config
    wins whenever it is present, and the directory is only a fallback for callers that have none.
    """
    if inline:
        return dict(inline)
    if path:
        import json
        import os

        with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            raise ValueError("Qwen4Exp config.json must contain an object")
        return raw
    raise ValueError("a Qwen4Exp unit needs model.path or model.hf_config")
