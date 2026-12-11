"""CPU acceptance for materialized target logits with the independent HC branch equations."""

import importlib.util
from pathlib import Path

import torch


def test_target_logits_matches_explicit_branch_mixture():
    path = (
        Path(__file__).resolve().parents[3]
        / "deploy/packages/kernels-hc/units/kernels/hc/output_head.py"
    )
    spec = importlib.util.spec_from_file_location("output_head", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generator = torch.Generator().manual_seed(573)

    def weight(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator).bfloat16()

    streams, hidden = 4, 16
    x, norm, down, up, head = (
        weight(3, 64),
        weight(64),
        weight(7, 64),
        weight(64, 7),
        weight(30, 16),
    )
    groups = x.float().reshape(-1, streams, hidden)
    scale = 1 + norm.float().reshape(streams, hidden)
    z = (
        (torch.nn.functional.rms_norm(groups, (hidden,), eps=1e-6) * scale)
        .flatten(1)
        .bfloat16()
    )
    gate = (
        (torch.nn.functional.silu((z @ down.T).float() / streams).bfloat16() @ up.T)
        .float()
        .sigmoid()
    )
    hidden_rows = (torch.stack((z.float() * gate).split(hidden, dim=-1)).sum(0) / streams).bfloat16()
    expected = (hidden_rows @ head.T).float()
    actual = module.output_logits(x, norm, down, up, head, streams, 1e-6)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
