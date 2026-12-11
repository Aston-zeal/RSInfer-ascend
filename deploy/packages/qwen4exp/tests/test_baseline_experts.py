"""CPU validation against a single active channel and a floating shared expert."""

import pytest
import torch
from importlib import import_module

W8A8Experts = import_module("models.qwen4exp.experts").W8A8Experts
routed_experts = import_module("kernels.w8a8.unit").routed_experts


class Catalog:
    def call(self, name, shape, *args):
        assert name == "moe.w8a8_experts@1"
        return routed_experts(*args)


def test_weight_mapping_routing_and_shared_contribution():
    source = {
        "mlp.gate.weight": torch.tensor([[1.0, 0.0], [-1.0, 0.0]]),
        "mlp.shared_expert_gate.weight": torch.zeros(1, 2),
    }
    for i in range(2):
        for proj, array in (
            ("gate", [[1, 0]]),
            ("up", [[1, 0]]),
            ("down", [[1 + i], [0]]),
        ):
            w = torch.tensor(array, dtype=torch.int8)
            key = f"mlp.experts.{i}.{proj}_proj."
            source[key + "weight"] = w
            source[key + "weight_scale"] = torch.ones(w.shape[0], 1)
            source[key + "weight_offset"] = torch.zeros(w.shape[0], 1)
            if not i:
                source[f"mlp.shared_expert.{proj}_proj.weight"] = w.float()
    text = dict(
        hidden_size=2,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=1,
        shared_expert_intermediate_size=1,
    )

    def bind():
        return W8A8Experts(
            Catalog(), text, source.keys(), source.__getitem__, device="cpu"
        )

    model = bind()
    x = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    out = model(x)
    contribution = torch.nn.functional.silu(x[:, 0]) * x[:, 0]
    torch.testing.assert_close(out[:, 0], contribution * torch.tensor([1.5, 2.5]))
    assert torch.count_nonzero(out[:, 1]) == 0
    source["mlp.experts.0.gate_proj.weight_offset"].fill_(1)
    with pytest.raises(ValueError, match="zero symmetric"):
        bind()
    source.pop("mlp.experts.0.gate_proj.weight_offset")
    source.pop("mlp.experts.1.up_proj.weight")
    with pytest.raises(ValueError, match="incomplete"):
        bind()
