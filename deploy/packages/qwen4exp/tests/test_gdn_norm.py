"""The GDN output gate is the checkpoint's ``output_gate_type`` (sigmoid), not silu."""

from __future__ import annotations

import pytest
import torch

from kernels.qwen4exp import ops


def _reference(x: torch.Tensor, weight: torch.Tensor, z: torch.Tensor, eps: float,
               activation: str) -> torch.Tensor:
    """``RMSNormGated(activation=..., norm_before_gate=True)``: norm, weight, then the gate."""
    dtype = x.dtype
    xf = x.float()
    zf = z.float()
    out = xf * (xf.square().mean(-1, keepdim=True) + eps).rsqrt() * weight.float()
    gate = torch.sigmoid(zf) if activation == "sigmoid" else torch.nn.functional.silu(zf)
    return (out * gate).to(dtype)


@pytest.fixture()
def tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(6, 8, generator=generator, dtype=torch.float32).to(torch.bfloat16)
    weight = torch.randn(8, generator=generator, dtype=torch.float32)
    z = torch.randn(6, 8, generator=generator, dtype=torch.float32).to(torch.bfloat16)
    return x, weight, z


def test_sigmoid_matches_the_reference_norm_gated(tensors) -> None:
    """The deployment's ``RMSNormGated(activation='sigmoid')``, element for element."""
    x, weight, z = tensors
    got = ops.gdn_norm(x, weight, z, 1e-6, "sigmoid")
    assert torch.equal(got, _reference(x, weight, z, 1e-6, "sigmoid"))


def test_silu_branch_matches_the_registry_semantics(tensors) -> None:
    """The registry kernel hardcodes silu; the silu branch still reproduces it."""
    x, weight, z = tensors
    got = ops.gdn_norm(x, weight, z, 1e-6, "silu")
    assert torch.equal(got, _reference(x, weight, z, 1e-6, "silu"))


def test_the_two_activations_differ(tensors) -> None:
    x, weight, z = tensors
    sigmoid = ops.gdn_norm(x, weight, z, 1e-6, "sigmoid").float()
    silu = ops.gdn_norm(x, weight, z, 1e-6, "silu").float()
    assert not torch.allclose(sigmoid, silu, rtol=1e-3, atol=1e-3)


def test_the_gate_is_applied_after_the_weight(tensors) -> None:
    """``norm_before_gate=True``: dropping the weight changes the result, so it is inside."""
    x, weight, z = tensors
    got = ops.gdn_norm(x, weight, z, 1e-6, "sigmoid").float()
    normed = x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    without_weight = (normed * torch.sigmoid(z.float())).to(torch.bfloat16).float()
    assert not torch.allclose(got, without_weight)


def test_z_can_arrive_heads_wide(tensors) -> None:
    x, weight, _ = tensors
    z = torch.randn(3, 2, 8, generator=torch.Generator().manual_seed(11))
    got = ops.gdn_norm(x, weight, z, 1e-6, "sigmoid")
    assert torch.equal(got, ops.gdn_norm(x, weight, z.reshape(6, 8), 1e-6, "sigmoid"))


def test_unknown_activation_fails_closed(tensors) -> None:
    x, weight, z = tensors
    with pytest.raises(ValueError, match="unsupported GDN output gate activation"):
        ops.gdn_norm(x, weight, z, 1e-6, "gelu")
