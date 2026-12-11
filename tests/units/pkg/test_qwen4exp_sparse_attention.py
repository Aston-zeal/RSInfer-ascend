from importlib import import_module
from pathlib import Path

import torch


def test_group_selection_and_partial_tail(monkeypatch):
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).resolve().parents[3]
            / "deploy/packages/qwen4exp/units/models"
        )
    )
    sparse = import_module("qwen4exp.sparse_attention")
    cfg = dict(
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        indexer_head_dim=4,
        indexer_n_heads=1,
        indexer_compress_ratio=2,
        indexer_budget=2,
        indexer_kv_heads=1,
        rms_norm_eps=1e-6,
        rope_parameters=dict(
            partial_rotary_factor=1,
            mrope_interleaved=True,
            mrope_section=[1, 1, 0],
            rope_theta=10000,
        ),
    )

    def project(name, x):
        if name.endswith("index_qk_proj"):
            return torch.cat((torch.ones_like(x), x[:, 0:1].expand_as(x)), dim=1)
        if name.endswith("q_proj"):
            return x.new_zeros(1, 16)
        if name.endswith("k_proj"):
            return torch.zeros_like(x)
        return x if name.endswith("o_proj") else x[:, 1:2].expand_as(x)

    layer = sparse.SparseAttention(cfg, lambda _: torch.zeros(4), project)
    state = layer.initial_state(5)
    for i, wanted in enumerate((0, 0.25, 0.5, 0.25, 5 / 6)):
        row = torch.tensor([[1 if i < 2 else -1, float(i), 0, 0]])
        out, groups = layer.step(row, torch.zeros(3, 1, dtype=torch.long), state)
        assert torch.allclose(out, torch.full_like(out, wanted))
        if i >= 1:
            assert groups.tolist() == [0]
    assert state.length == 5
