"""Run with the reference, HC and Qwen4Exp units available on PYTHONPATH."""

from importlib import import_module
from types import SimpleNamespace

import torch

from core.kernels.unit import KernelCatalog
HC = import_module('kernels.hc.unit').Unit
Reference = import_module('kernels.reference.unit').Unit
LinearDecodeBlock = import_module('models.qwen4exp.baseline_layers').LinearDecodeBlock


def test_two_requests_keep_separate_states():
    rng = torch.Generator().manual_seed(34)

    def bf(*shape):
        return torch.randn(*shape, generator=rng).bfloat16()

    hidden, streams, dim = 4, 2, 2
    weights = {}
    for branch in ("attn", "mlp"):
        for name, shape in (
            ("hc_norm", (8,)),
            ("input_mix_weight_up", (8, 3)),
            ("input_mix_weight_down", (3, 8)),
            ("block_inject_weight", (2, 8)),
        ):
            weights[f"{branch}_hyper_connection.{name}.weight"] = bf(*shape)
    for name, shape in dict(
        in_proj_qkv=(6, 4),
        in_proj_z=(2, 4),
        in_proj_a=(1, 4),
        in_proj_b=(1, 4),
        conv1d=(6, 1, 3),
        norm=(2,),
        out_proj=(4, 2),
    ).items():
        weights[f"linear_attn.{name}.weight"] = bf(*shape)
    weights["linear_attn.A_log"] = bf(1).float()
    weights["linear_attn.dt_bias"] = bf(1)
    catalog = KernelCatalog([])
    ctx = SimpleNamespace(
        register=lambda _, item, **kw: catalog.register(item),
        provide={}.__setitem__,
        platform=SimpleNamespace(devices=lambda: []),
    )
    HC(ctx, {"hc.cloud_mix": False})
    Reference(ctx, {})
    # Two routed experts with distinct weights; exercise batch-one routing through the block.
    experts = bf(2, hidden, hidden).float()

    def mlp(x):
        return x @ experts[x[0, :2].argmax()].T

    layer = LinearDecodeBlock(
        catalog,
        dict(
            hc_count=streams,
            rms_norm_eps=1e-6,
            linear_num_value_heads=1,
            linear_key_head_dim=dim,
            linear_value_head_dim=dim,
        ),
        weights.__getitem__,
        mlp,
    )
    a, b = bf(1, 8), bf(1, 8)
    state = layer.initial_state()
    _, state = layer.step(a, state)
    lone, _ = layer.step(b, layer.initial_state())
    sequential, state = layer.step(b, state)
    other = layer.initial_state()
    _, other = layer.step(a, other)
    repeated, other = layer.step(b, other)
    torch.testing.assert_close(repeated, sequential, rtol=0, atol=0)
    torch.testing.assert_close(other[1], state[1], rtol=0, atol=0)
    assert torch.count_nonzero(state[1])
    assert not torch.equal(lone, sequential)
