"""Compare candidate states with repeated single-token updates, including lane remapping."""
from importlib import import_module

import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("steps,normalize", [(2, True), (3, False), (3, True)])
@pytest.mark.parametrize("pool", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hk,hv,kdim,vdim", [(2, 4, 32, 16), (4, 12, 128, 128)])
def test_aligned_verify(dtype, steps, normalize, pool, hk, hv, kdim, vdim):
    decode = import_module("kernels.reference.ops").fused_sigmoid_gating_delta_rule_update
    verify = import_module("kernels.w8a8.unit").aligned_gdn_verify
    generator = torch.Generator().manual_seed(135)

    def sample(*shape):
        return torch.randn(*shape, generator=generator, dtype=dtype)

    slots, lanes = torch.tensor([3, 1]), torch.tensor([2, 0])
    q, k, v = sample(2, steps, hk, kdim), sample(2, steps, hk, kdim), sample(2, steps, hv, vdim)
    a, b = sample(2, steps, hv), sample(2, steps, hv)
    log, bias = sample(hv).float(), sample(hv).float()
    live = sample(5, hv, vdim, kdim).to(pool)
    initial = live.clone()
    candidates = torch.zeros(3, steps, hv, vdim, kdim, dtype=pool)
    actual = verify(log, bias, q.flatten(0, 1)[None], k.flatten(0, 1)[None], v.flatten(0, 1)[None],
                    a.flatten(0, 1), b.flatten(0, 1), live, slots, candidates, lanes, steps, normalize)
    assert torch.equal(initial, live)
    assert not candidates[1].count_nonzero()
    for i in range(steps):
        expected = decode(log, bias, q[:, i][None], k[:, i][None], v[:, i][None], a[:, i], b[:, i],
                          initial, slots, torch.arange(3), normalize)
        assert torch.equal(expected[0], actual.view_as(v)[:, i])
        assert torch.equal(initial[slots], candidates[lanes, i])
