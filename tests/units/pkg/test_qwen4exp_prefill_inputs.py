from pathlib import Path
from importlib import import_module

import pytest
import torch


def test_qwen4exp_prefill_entrance(monkeypatch):
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).resolve().parents[3]
            / "deploy/packages/qwen4exp/units/models/qwen4exp"
        )
    )
    layout = import_module("inputs").PrefillLayout.from_config(
        dict(
            architectures=["Qwen4ExpForConditionalGeneration"],
            text_config=dict(hidden_size=3, hc_count=2),
            vision_config=dict(out_hidden_size=3, spatial_merge_size=2),
            image_token_id=99,
        )
    )
    emb = torch.arange(18, dtype=torch.bfloat16).reshape(6, 3)
    ids = torch.tensor([2, 99, 99, 4, 99])
    images = [(1, (1, 2, 4), emb[:2]), (4, (1, 2, 2), emb[5:])]
    actual = layout.residual(ids, emb, images)
    assert torch.equal(actual, emb[[2, 0, 1, 4, 5]].repeat(1, 2))
    assert torch.equal(
        layout.residual(ids[[0, 3]], emb), emb[[2, 4]].repeat(1, 2)
    )
    with pytest.raises(ValueError, match="spans"):
        layout.residual(ids, emb, images[:1])
    with pytest.raises(ValueError, match="grid"):
        layout.residual(ids, emb, [(1, (1, 3, 4), emb[:2])])
