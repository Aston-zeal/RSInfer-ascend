"""Target weight lookup across multiple shards without loading unrelated tensors."""

import json
from importlib import import_module
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file


def test_indexed_target_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).resolve().parents[3]
            / "deploy/packages/qwen4exp/units/models/qwen4exp"
        )
    )
    reader = import_module("weights").CheckpointWeights
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                architectures=["Qwen4ExpForConditionalGeneration"],
                text_config=dict(num_hidden_layers=2),
            )
        )
    )
    prefix = "model.language_model.layers."
    a, b = prefix + "0.mlp.proj.weight", prefix + "1.mlp.proj.weight"
    x = torch.arange(12, dtype=torch.int8).view(3, 4)
    y = x.to(torch.bfloat16)
    save_file({a: x}, str(tmp_path / "a.safetensors"))
    save_file({b: y, "lm_head.weight": y.clone()}, str(tmp_path / "b.safetensors"))
    index = tmp_path / "model.safetensors.index.json"
    mapping = {
        a: "a.safetensors",
        b: "b.safetensors",
        "lm_head.weight": "b.safetensors",
        "mtp.layers.0.extra": "absent.safetensors",
    }
    index.write_text(json.dumps(dict(weight_map=mapping)))
    with reader(tmp_path) as weights:
        assert weights.layer_names(0) == ("mlp.proj.weight",)
        for actual, expected in (
            (weights.read_layer(0, "mlp.proj.weight"), x),
            (weights.read_rows(b, 1, 3), y[1:3]),
            (weights.read("lm_head.weight"), y),
        ):
            assert actual.dtype == expected.dtype and torch.equal(actual, expected)
        with pytest.raises(IndexError):
            weights.read_layer(-1, "mlp.proj.weight")
        with pytest.raises(KeyError):
            weights.read("mtp.layers.0.extra")
        with pytest.raises(ValueError):
            weights.read_rows(b, 0, 4)
    with pytest.raises(RuntimeError, match="closed"):
        weights.read(a)
    for invalid in ("../outside.safetensors", "C:/outside.safetensors"):
        index.write_text(json.dumps(dict(weight_map={a: invalid})))
        with pytest.raises(ValueError, match="shard"):
            reader(tmp_path)
