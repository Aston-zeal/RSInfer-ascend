"""Check indexed decoder assembly independent of the operator numerics tests."""

import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
from safetensors.torch import save_file


def test_checkpoint_decoder_assembly(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).resolve().parents[3]
            / "deploy/packages/qwen4exp/units/models"
        )
    )
    build = import_module("qwen4exp.decoder").load_decoder
    seen = []

    def experts(catalog, text, names, read, **placement):
        assert "mlp.gate.weight" in names and placement["device"] == "cpu"
        return read("mlp.gate.weight")

    monkeypatch.setitem(
        sys.modules, "qwen4exp.experts", SimpleNamespace(W8A8Experts=experts)
    )

    def block(text, read, mlp):
        seen.append(mlp.item())
        return mlp

    service = SimpleNamespace(
        catalog=object(),
        linear_decode_block=block,
        sparse_decode_block=block,
        ple_block=lambda path, i, text, read: read("ple.key_proj.weight"),
    )
    hf = dict(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config=dict(
            hidden_size=2,
            hc_count=2,
            hc_lowrank=1,
            vocab_size=4,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            ple_layer_ids=[2],
        ),
        vision_config=dict(out_hidden_size=2, spatial_merge_size=2),
        image_token_id=10,
    )
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(hf))
    p = "model.language_model."
    mixer = p + "hyper_connection_mixer."
    shapes = {
        p + "embed_tokens.weight": (4, 2),
        mixer + "hc_norm.weight": (4,),
        mixer + "input_mix_weight_down.weight": (1, 4),
        mixer + "input_mix_weight_up.weight": (4, 1),
        "lm_head.weight": (4, 2),
    }
    weights = {
        k: torch.zeros(shape, dtype=torch.bfloat16) for k, shape in shapes.items()
    }
    for i in range(2):
        weights[p + f"layers.{i}.mlp.gate.weight"] = torch.tensor([i])
    weights[p + "layers.1.ple.key_proj.weight"] = torch.tensor([10])
    save_file(weights, str(tmp_path / "target.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(dict(weight_map={k: "target.safetensors" for k in weights}))
    )
    decoder = build(service, tmp_path, "cpu")
    assert seen == [0, 1] and decoder.ples[1].item() == 10
    assert [kind for kind, _ in decoder.blocks] == hf["text_config"]["layer_types"]
    assert [tuple(w.shape) for w in decoder.output_weights] == [
        (4,),
        (1, 4),
        (4, 1),
        (4, 2),
    ]
    hf["text_config"]["layer_types"] = ["linear_attention"]
    cfg.write_text(json.dumps(hf))
    with pytest.raises(ValueError, match="layer types or count"):
        build(service, tmp_path, "cpu")


def test_cpu_checkpoint_qsa_projection(monkeypatch):
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).resolve().parents[3]
            / "deploy/packages/qwen4exp/units/models"
        )
    )
    factory = import_module("qwen4exp.sparse_attention").checkpoint_projections
    bank = {
        "weight": torch.tensor([[1, -1], [3, 2]], dtype=torch.int8),
        "weight_offset": torch.tensor([0, 0]),
        "weight_scale": torch.tensor([1.0, 0.5]),
    }
    kernel = factory(lambda key: bank[key.rsplit(".", 1)[1]])
    x = torch.tensor([[127.0, 1.0], [0.0, 0.0]], dtype=torch.bfloat16)
    expected = torch.tensor([[126.0, 191.5], [0.0, 0.0]], dtype=torch.bfloat16)
    actual = kernel("self_attn.q_proj", x)
    assert actual.dtype == expected.dtype and torch.equal(actual, expected)
