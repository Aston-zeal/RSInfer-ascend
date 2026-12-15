"""Configuration and real-key mapping tests; these do not require device torch operators."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
import sys
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "units"))

Qwen4ExpConfig = import_module("models.qwen4exp.config").Qwen4ExpConfig
CheckpointMapper = import_module("models.qwen4exp.weights").CheckpointMapper
PleHostTable = import_module("models.qwen4exp.weights").PleHostTable
ple_shard_specs = import_module("models.qwen4exp.schema").ple_shard_specs
weight_specs = import_module("models.qwen4exp.schema").weight_specs


def fixture() -> dict[str, Any]:
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "language_model_only": False,
        "image_token_id": 90,
        "video_token_id": 91,
        "text_config": {
            "hidden_size": 8,
            "vocab_size": 96,
            "eos_token_id": 95,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "full_attention_interval": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 12,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 3,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 6,
            "shared_expert_intermediate_size": 5,
            "hc_count": 2,
            "hc_lowrank": 3,
            "rms_norm_eps": 1e-6,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 4,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "ngram_vocab_size_base": 1000,
            "split_ngram_parts": 4,
            "heads_per_ngram": 2,
            "make_ngram_vocab_size_divisible_by": 8,
            "ple_layer_ids": [2],
            "ple_embed_dim": 8,
            "ple_conv_kernel_size": 3,
            "max_position_embeddings": 128,
            "mamba_ssm_dtype": "float32",
            "output_gate_type": "sigmoid",
            "rope_parameters": {
                "rope_theta": 10000,
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 1],
                "mrope_interleaved": True,
            },
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "mtp": {
                "hybrid": True,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "rope_theta": 10000,
                "mtp_use_hidden_state_from_layer": None,
            },
        },
        "vision_config": {
            "depth": 2,
            "hidden_size": 4,
            "intermediate_size": 8,
            "num_heads": 2,
            "out_hidden_size": 8,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 1,
            "num_position_embeddings": 4,
            "deepstack_visual_indexes": [],
        },
    }


def test_actual_shape_identities_and_quantization_boundaries():
    cfg = Qwen4ExpConfig.from_hf(fixture())
    text = cfg.text
    assert text.residual_width == 16
    assert text.q_projection_width == 48
    assert text.kv_projection_width == 12
    assert text.indexer_projection_width == 12
    assert text.gdn_qkv_width == 16
    assert text.gdn_value_width == 8
    mapper = CheckpointMapper(cfg, expert_start=1, expert_count=2, ple_shard_rows=32)
    tensors = mapper.by_name
    assert tensors["model.language_model.layers.0.linear_attn.in_proj_qkvz.weight"].shape == (24, 8)
    assert tensors["model.language_model.layers.0.linear_attn.in_proj_qkvz.weight"].format == "bf16"
    assert tensors["model.language_model.layers.0.mlp.experts.gate_up"].shape == (2, 12, 8)
    assert tensors["model.language_model.layers.0.mlp.experts.gate_up"].format == "i8"
    assert tensors["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"].format == "f32"
    assert tensors["model.language_model.layers.3.self_attn.q_proj.weight"].format == "i8"
    assert tensors["model.language_model.layers.3.self_attn.o_proj.weight"].shape == (8, 24)
    assert tensors["mtp.layers.0.mlp.experts.gate_up"].format == "bf16"
    assert tensors["mtp.layers.0.self_attn.q_proj.weight"].format == "bf16"
    assert tensors["mtp.fc_hidden.weight"].shape == (8, 8)
    assert tensors["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"].shape == (32, 2)
    assert "model.language_model.layers.0.ple.key_proj.weight" not in tensors
    assert not any("weight_offset" in name for name in tensors)


def inventory(cfg: Any) -> list[str]:
    mapper = CheckpointMapper(cfg, ple_shard_rows=32)
    keys = [item.source for item in mapper.specs if item.source]
    for prefix, count in (("model.language_model", cfg.text.layers), ("mtp", cfg.text.mtp.layers)):
        for layer in range(count):
            for expert in range(cfg.text.experts):
                base = f"{prefix}.layers.{layer}.mlp.experts.{expert}"
                for projection in ("gate", "up", "down"):
                    keys.append(f"{base}.{projection}_proj.weight")
                    if prefix == "model.language_model":
                        keys.append(f"{base}.{projection}_proj.weight_scale")
                        keys.append(f"{base}.{projection}_proj.weight_offset")
    for layer, kind in enumerate(cfg.text.layer_types):
        if kind == "linear_attention":
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
                keys.append(f"model.language_model.layers.{layer}.linear_attn.{name}.weight")
        if kind == "full_attention":
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj"):
                keys.append(f"model.language_model.layers.{layer}.self_attn.{name}.weight_offset")
    keys.append("model.visual.patch_embed.proj.weight")
    return keys


def test_inventory_audit_covers_every_key_and_local_expert_interval():
    cfg = Qwen4ExpConfig.from_hf(fixture())
    keys = inventory(cfg)
    report = CheckpointMapper(cfg, ple_shard_rows=32).audit_keys(keys)
    assert report["ok"], report
    assert report["vision_tensors_excluded"] == 1
    local = CheckpointMapper(cfg, expert_start=1, expert_count=2, ple_shard_rows=32).audit_keys(keys)
    assert local["ok"], local
    assert local["nonlocal_expert_tensors_excluded"] == 2 * (4 * 9 + 1 * 3)
    assert CheckpointMapper(cfg, ple_shard_rows=32).audit_keys([*keys, "mtp.layers.0.mlp.experts.0.gate_proj.weight_scale"])["unknown"]


def test_tensor_loader_packs_gdn_and_experts_and_accepts_float_conversion():
    import torch

    cfg = Qwen4ExpConfig.from_hf(fixture())
    mapper = CheckpointMapper(cfg, expert_start=1, expert_count=2, ple_shard_rows=32)
    dtypes = {"bf16": torch.bfloat16, "f32": torch.float32, "i8": torch.int8, "i64": torch.int64}
    tensors = {name: torch.empty(spec.shape, dtype=dtypes[spec.format]) for name, spec in mapper.by_name.items()}

    def values():
        for name in inventory(cfg):
            if name.startswith("model.visual."):
                continue
            if name.endswith("weight_offset") or name.endswith("weight_scale"):
                match = __import__("re").search(r"experts\.(\d+)\.(gate|up|down)_proj", name)
                if match is not None:
                    # Routed scales/offsets are packed per expert; their width is the output width.
                    width = cfg.text.hidden if match.group(2) == "down" else cfg.text.expert_inner
                else:
                    width = mapper.direct[name.removesuffix("_offset").removesuffix("_scale")].shape[0]
                yield name, torch.zeros((width, 1), dtype=torch.float32)
            elif "ngram_heads_" in name or name.endswith("layer_multipliers"):
                yield name, torch.zeros(1, dtype=torch.int64).expand(
                    mapper.direct[name].shape
                )
            else:
                spec = mapper.direct.get(name)
                dtype: Any = torch.float32
                if spec is not None:
                    shape = spec.shape
                    dtype = torch.int8 if spec.format == "i8" else torch.float32
                elif ".linear_attn.in_proj_" in name:
                    shape = (cfg.text.gdn_value_width if name.endswith("in_proj_z.weight") else
                             cfg.text.linear_value_heads if name.endswith(("in_proj_a.weight", "in_proj_b.weight")) else
                             cfg.text.gdn_qkv_width, cfg.text.hidden)
                    # GDN projections are FLOAT in the checkpoint even though the packed banks
                    # are declared in the activation dtype: loading converts them.
                elif ".mlp.experts." in name:
                    match = __import__("re").search(r"experts\.(\d+)\.(gate|up|down)_proj", name)
                    assert match is not None
                    shape = ((cfg.text.hidden, cfg.text.expert_inner) if match.group(2) == "down" else
                             (cfg.text.expert_inner, cfg.text.hidden))
                    # MTP experts are FLOAT in the checkpoint, the target's routed ones I8.
                    bank = mapper.by_name[name.split("mlp.experts.")[0] + "mlp.experts.gate_up"]
                    dtype = torch.int8 if bank.format == "i8" else torch.float32
                else:
                    raise AssertionError(name)
                yield name, torch.zeros(shape, dtype=dtype)

    loaded = mapper.load(values(), tensors)
    assert set(mapper.by_name) == loaded
    with pytest.raises(ValueError, match="zero symmetric"):
        mapper.load([("model.language_model.layers.3.self_attn.q_proj.weight_offset",
                      torch.ones(cfg.text.q_projection_width, 1))], tensors)


def test_ple_shards_are_host_resident_and_recognized_in_an_inventory():
    cfg = Qwen4ExpConfig.from_hf(fixture())
    device = weight_specs(cfg, ple_shard_rows=32)
    assert not any("ngram_embedding.shard_" in spec.name for spec in device)
    shards = ple_shard_specs(cfg, ple_shard_rows=32)
    assert len(shards) == cfg.text.ngram_parts
    assert {tuple(spec.shape) for spec in shards} == {(32, cfg.text.ple_head_width)}
    table = PleHostTable(shards)
    assert table.bytes() == cfg.text.ngram_parts * 32 * cfg.text.ple_head_width * 2
    mapper = CheckpointMapper(cfg, ple_shard_rows=32, host_ple=table)
    keys = [spec.source for spec in shards]
    report = mapper.audit_keys(keys)
    assert report["host_ple_shards"] == cfg.text.ngram_parts
    assert not report["unknown"], report
    assert not any("ngram_embedding.shard_" in name for name in mapper.by_name)


def test_a_layer_subset_may_omit_the_ple_layer():
    raw = fixture()
    raw["text_config"].update(num_hidden_layers=1, layer_types=["linear_attention"], ple_layer_ids=[])
    cfg = Qwen4ExpConfig.from_hf(raw)
    assert cfg.text.ple_layer_ids == ()
    assert not any(".ple." in spec.name for spec in weight_specs(cfg))
    assert ple_shard_specs(cfg) == []
    mapper = CheckpointMapper(cfg, include_mtp=False, host_ple=PleHostTable([]))
    assert not any(".ple." in name for name in mapper.by_name)
    keys = [spec.source for spec in weight_specs(cfg, include_mtp=False) if spec.source]
    assert mapper.audit_keys(keys)["ok"]


def test_hf_config_prefers_the_deploy_time_cut_over_the_checkpoint_file(tmp_path):
    """``serve --layers N`` publishes the cut config as ``model.hf_config`` while ``model.path``
    keeps pointing at the complete checkpoint; the unit must serve the cut, else every layer's
    weights are declared and the worker allocates the whole checkpoint on one card."""
    hf_config = import_module("models.qwen4exp.config").hf_config
    full = fixture()
    (tmp_path / "config.json").write_text(json.dumps(full), encoding="utf-8")
    cut_inline = json.loads(json.dumps(full))
    cut_inline["text_config"]["num_hidden_layers"] = 2
    cut_inline["text_config"]["layer_types"] = ["linear_attention", "linear_attention"]
    served = Qwen4ExpConfig.from_hf(hf_config(str(tmp_path), cut_inline))
    assert served.text.layers == 2 and len(served.text.layer_types) == 2
    names = {spec.name for spec in weight_specs(served)}
    assert not any(name.startswith(("layers.2.", "layers.3.")) for name in names)
    complete = Qwen4ExpConfig.from_hf(hf_config(str(tmp_path), {}))
    assert complete.text.layers == 4
    assert len(weight_specs(complete)) > len(names)
    # The inline config alone is enough; no path and no config.json is the fail-closed case.
    assert Qwen4ExpConfig.from_hf(hf_config("", cut_inline)).text.layers == 2
    with pytest.raises(ValueError, match="needs model.path or model.hf_config"):
        hf_config("", {})


def test_the_generic_layer_cut_drops_a_ple_layer_past_it():
    # ``rsinfer serve --layers N`` shortens num_hidden_layers/layer_types generically and leaves
    # model-specific ple_layer_ids alone; a PLE layer past the cut must disappear from the config.
    raw = fixture()
    raw["text_config"].update(num_hidden_layers=1, layer_types=["linear_attention"])
    assert raw["text_config"]["ple_layer_ids"] == [2]
    cut = Qwen4ExpConfig.from_hf(raw)
    assert cut.text.layers == 1 and cut.text.ple_layer_ids == ()
    assert not any(".ple." in spec.name for spec in weight_specs(cut, include_mtp=False))
    # A subset that still contains the PLE layer keeps it (here layer 1, id 2 with 4 layers).
    kept = Qwen4ExpConfig.from_hf(fixture())
    assert kept.text.layers == 4 and kept.text.ple_layer_ids == (2,)
    assert any(".ple.ple_embedding" in spec.name for spec in ple_shard_specs(kept))


def test_states_fail_closed_when_a_ple_layer_is_outside_the_subset():
    from dataclasses import replace

    states = import_module("models.qwen4exp.model").states
    cfg = Qwen4ExpConfig.from_hf(fixture())
    broken = replace(cfg, text=replace(cfg.text, layers=1, layer_types=("linear_attention",),
                                       ple_layer_ids=(2,)))
    with pytest.raises(ValueError, match="outside the served"):
        states(broken, "bf16", 8)
    # The same config with the PLE layer inside the subset passes.
    ok = replace(cfg, text=replace(cfg.text, layers=4))
    assert any(decl.kind == "qwen4exp.ple" for decl in states(ok, "bf16", 8))


@pytest.mark.parametrize(
    "path,value",
    [
        (("model_type",), "qwen3"),
        (("text_config", "full_attention_interval"), 3),
        (("text_config", "num_experts_per_tok"), 5),
        (("text_config", "mamba_ssm_dtype"), "bfloat16"),
        (("text_config", "mtp_use_dedicated_embeddings"), True),
        (("vision_config", "deepstack_visual_indexes"), [1]),
    ],
)
def test_invalid_or_unsupported_configs_fail_closed(path, value):
    raw = fixture()
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        Qwen4ExpConfig.from_json(json.dumps(raw))
