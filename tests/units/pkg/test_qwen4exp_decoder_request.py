from importlib import import_module
from pathlib import Path

import pytest
import torch


def test_request_state_isolated_and_causal(monkeypatch):
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).resolve().parents[3]
            / "deploy/packages/qwen4exp/units/models"
        )
    )
    decoder = import_module("qwen4exp.decoder_request").Decoder

    class Boundaries:
        def prefill(self, hf, ids, embedding, images=()):
            return embedding[ids]

        def prompt_positions(self, hf, ids, grid, starts):
            return torch.arange(len(ids)).expand(3, -1), len(ids)

        def logits(self, hf, residual):
            return residual

    class Linear:
        def initial_state(self):
            return 0

        def step(self, row, state):
            return row + state, state + 1

    class Sparse:
        def initial_state(self, capacity):
            return []

        def step(self, row, state, position):
            assert position[:, 0].tolist() == [len(state)] * 3
            state.append(int(row.item()))
            return row + sum(state), None

    class Ple:
        def initial_state(self):
            return ()

        def forward(self, rows, tokens, suffix):
            result = rows.clone()
            for i, token in enumerate(tokens):
                result[i] += sum(suffix)
                suffix = (token,)
            return result, suffix

    model = decoder(
        Boundaries(),
        {},
        torch.arange(10).view(-1, 1),
        [("linear_attention", Linear()), ("full_attention", Sparse())],
        {0: Ple()},
        (),
    )
    _, a = model.prefill(torch.tensor([1, 2]), 3)
    _, b = model.prefill(torch.tensor([5]), 3)
    actual = model.decode(4, a)
    expected, _ = model.prefill(torch.tensor([1, 2, 4]), 3)
    assert torch.equal(actual, expected)
    assert b.layers[1] == [5]
    assert a.length == a.next_position == 3
    with pytest.raises(ValueError, match="full"):
        model.decode(4, a)
