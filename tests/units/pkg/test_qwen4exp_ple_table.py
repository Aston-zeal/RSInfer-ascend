import json
from pathlib import Path
from importlib import import_module

import torch
from safetensors.torch import save_file


def test_sparse_ple_lookup_preserves_causal_context(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).resolve().parents[3]
            / "deploy/packages/qwen4exp/units/models/qwen4exp"
        )
    )
    table_type = import_module("ple_table").PLETable
    text = dict(
        num_hidden_layers=2,
        heads_per_ngram=2,
        ngram_size=3,
        eos_token_id=9,
        ple_layer_ids=[2],
    )
    (tmp_path / "config.json").write_text(json.dumps(dict(text_config=text)))
    prefix = "model.language_model.layers.1.ple.ple_embedding."
    data = {
        "layer_multipliers": torch.tensor([3, 5, 7]),
        "ngram_heads_vocab_sizes": torch.tensor([3, 4, 3, 2]),
        "ngram_heads_offsets": torch.tensor([0, 3, 7, 10]),
    }
    rows = torch.arange(24, dtype=torch.bfloat16).reshape(12, 2)
    data.update(
        {
            f"ngram_embedding.shard_{i}.weight": part
            for i, part in enumerate(rows.split(5))
        }
    )
    weights = {prefix + k: v for k, v in data.items()}
    save_file(weights, str(tmp_path / "test.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(dict(weight_map={k: "test.safetensors" for k in weights}))
    )
    table = table_type(tmp_path, 1)
    ids = [1, 4, 9, 7, 4, 1]
    got, ctx = table.lookup(ids)
    last = prev = 9
    expected = []
    for token in ids:
        a = 3 * token ^ 5 * last
        b = a ^ 7 * prev
        expected.append(rows[[a % 3, 3 + a % 4, 7 + b % 3, 10 + b % 2]].flatten())
        last, prev = (9, 9) if token == 9 else (token, last)
    assert torch.equal(got, torch.stack(expected))
    first, memory = table.lookup(ids[:2])
    second, suffix = table.lookup(ids[2:], memory)
    assert torch.equal(got, torch.cat((first, second))) and ctx == suffix == (4, 1)

    # Exercise the worker factory with known gates (zero query) and a delayed-only tap.
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "deploy/packages/qwen4exp/units")
    )
    entry = import_module("models.qwen4exp.unit").Boundaries(None, None)
    shape = dict(hidden_size=2, hc_count=2, rms_norm_eps=1e-6)
    conv = torch.zeros(4, 1, 2, dtype=torch.bfloat16)
    conv[:, :, 0] = 1
    w = {
        "ple.conv1d.weight": conv,
        "ple.value_proj.weight": torch.eye(2, 8, dtype=torch.bfloat16),
        "ple.key_proj.weight": torch.zeros(4, 8, dtype=torch.bfloat16),
        **{
            "ple." + name + ".weight": torch.zeros(4, dtype=torch.bfloat16)
            for name in ("norm_key", "norm_query", "norm_conv")
        },
    }
    block = entry.ple_block(tmp_path, 1, shape, w.__getitem__)
    residual = got.new_zeros(len(ids), 4)
    result, state = block.forward(residual, ids, block.initial_state())
    value = (got[:, :2] * 0.5).repeat(1, 2)
    normalized = (
        torch.nn.functional.rms_norm(value.view(-1, 2, 2).float(), (2,), eps=1e-6)
        .flatten(1)
        .bfloat16()
    )
    delayed = torch.cat((value.new_zeros(3, 4), normalized[:-3]))
    torch.testing.assert_close(
        result, value + torch.nn.functional.silu(delayed), rtol=0, atol=0
    )
    a, request_state = block.forward(residual[:2], ids[:2], block.initial_state())
    b, next_state = block.forward(residual[2:], ids[2:], request_state)
    assert torch.equal(torch.cat((a, b)), result)
    assert state[0] == next_state[0] and torch.equal(state[1], next_state[1])
