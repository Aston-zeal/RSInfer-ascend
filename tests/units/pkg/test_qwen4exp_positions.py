"""Image position deltas continue through decode and RoPE leaves the unrotated suffix intact."""

from importlib import import_module
from pathlib import Path

import pytest
import torch


def test_two_images_and_decode_transition(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    # The model unit imports the shared mRoPE library as ``models.qwen4exp_positions``.
    monkeypatch.syspath_prepend(str(root / "deploy/packages/qwen4exp/units"))
    mod = import_module("models.qwen4exp.positions")
    ids, nxt = mod.prompt_positions(13, [(1, (1, 4, 4)), (7, (1, 2, 6))], 2)
    assert ids.tolist() == [
        [0, 1, 1, 1, 1, 3, 4, 5, 5, 5, 8, 9, 10],
        [0, 1, 1, 2, 2, 3, 4, 5, 5, 5, 8, 9, 10],
        [0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    ]
    assert nxt == 11
    with pytest.raises(ValueError):
        mod.prompt_positions(10, [(1, (1, 4, 4)), (3, (1, 2, 4))], 2)
    rope = dict(
        mrope_interleaved=True,
        mrope_section=[2, 1, 1],
        partial_rotary_factor=0.5,
        rope_theta=10000,
    )
    cos, sin = mod.rotary_table(ids, 16, rope, torch.float32)
    x = torch.arange(13 * 2 * 16).reshape(13, 2, 16).float()
    actual = mod.apply_rotary(x, (cos, sin))
    assert torch.equal(actual[..., 8:], x[..., 8:])
    for i, axis in enumerate((0, 1, 2, 0)):
        angle = ids[axis].float() * 10000 ** (-i / 4)
        assert torch.allclose(
            actual[:, :, i],
            x[:, :, i] * angle.cos()[:, None] - x[:, :, 4 + i] * angle.sin()[:, None],
            atol=1e-4,
        )
