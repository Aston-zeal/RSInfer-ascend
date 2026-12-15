"""Merged vision chunks, request-local mRoPE offsets and QSA cache-position semantics."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "units"))

from core.contracts.columns import Column
from core.contracts.multimodal import VisionImage, VisionRequest
from core.contracts.records import BatchPlan
from kernels.qwen4exp import ops
from models.qwen4exp.inputs import PrefillLayout
from models.qwen4exp.model import MAIN, Qwen4ExpModel


def _hf():
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": {"hidden_size": 2, "hc_count": 1},
        "vision_config": {"out_hidden_size": 2, "spatial_merge_size": 2},
        "image_token_id": 99,
    }


def _image():
    return VisionImage(1, (1, 4, 4), (16, 2), "f32", torch.arange(32, dtype=torch.float32).numpy().tobytes())


def _plan(phase, rows, counts, starts, prompt_lengths, request_ids, vision=()):
    return BatchPlan(
        Column.of("i32", rows), Column.of("i32", counts), Column.of("i32", starts),
        Column.of("i64", list(range(sum(counts)))), Column.of("u8", [0] * len(rows)), phase, 0,
        prompt_lengths=Column.of("i32", prompt_lengths), request_ids=Column.of("i64", request_ids),
        vision=list(vision),
    )


def test_residual_intersects_cross_chunk_image_rows():
    layout = PrefillLayout.from_config(_hf())
    embedding = torch.arange(20, dtype=torch.bfloat16).reshape(10, 2)
    rows = torch.tensor([[10, 11], [12, 13], [14, 15], [16, 17]], dtype=torch.bfloat16)
    first = layout.residual(torch.tensor([2, 99, 99]), embedding, [(1, (1, 4, 4), rows)],
                            prompt_offset=0, prompt_length=6)
    second = layout.residual(torch.tensor([99, 99, 4]), embedding, [(1, (1, 4, 4), rows)],
                             prompt_offset=3, prompt_length=6)
    assert torch.equal(first[:3, :2], torch.stack([embedding[2], rows[0], rows[1]]))
    assert torch.equal(second[:3, :2], torch.stack([rows[2], rows[3], embedding[4]]))


def _vision_model():
    model = Qwen4ExpModel.__new__(Qwen4ExpModel)
    model.hf = _hf()
    model.text = SimpleNamespace(layers=0, hidden=2)
    model._vision_layout = None
    model._vision_inputs = {}
    model._rope_offsets = {}
    model._vision_owners = {}
    model.checkpoint = ""
    embedding = torch.arange(20, dtype=torch.bfloat16).reshape(10, 2)
    model._all_weights = lambda: [{MAIN + ".embed_tokens.weight": embedding}]
    tower_rows = torch.tensor([[10, 11], [12, 13], [14, 15], [16, 17]], dtype=torch.bfloat16)

    class Tower:
        calls = 0

        def __call__(self, pixels, grid):
            self.calls += 1
            assert pixels.shape == (16, 2) and grid.tolist() == [[1, 4, 4]]
            return tower_rows

    tower = Tower()
    model._vision_tower = tower
    return model, tower, tower_rows, embedding


def test_hidden_prefill_and_multi_token_verify_preserve_logical_positions():
    model, tower, tower_rows, embedding = _vision_model()
    seen = []

    def target(ids, rope, merged):
        seen.append(rope.clone())
        return embedding[ids] if merged is None else merged

    model._target = target
    model._logits = lambda h, weights: h + 1
    payload = [VisionRequest(0, 42, [_image()])]
    for start, values in [(0, [2, 99, 99]), (3, [99, 99, 4])]:
        plan = _plan("prefill", [0], [3], [start], [6], [42], payload if not start else ())
        logits, hidden = model.forward_multimodal_hidden(
            torch.tensor(values), torch.arange(start, start + 3), torch.tensor([2]), plan)
        assert torch.equal(hidden[1:] if not start else hidden[:2], tower_rows[:2] if not start else tower_rows[2:])
        assert torch.equal(logits, hidden[2:] + 1)
    assert tower.calls == 1 and not model._vision_inputs
    verify = _plan("decode", [1, 0], [3, 3], [1, 6], [], [7, 42])
    logical = torch.tensor([1, 2, 3, 6, 7, 8])
    ids = torch.arange(6)
    logits, hidden = model.forward_multimodal_hidden(ids, logical, ids, verify)
    assert torch.equal(seen[-1], torch.tensor([[1, 2, 3, 4, 5, 6]]).expand(3, -1))
    assert logical.tolist() == [1, 2, 3, 6, 7, 8]
    assert torch.equal(hidden, embedding[ids]) and torch.equal(logits, hidden + 1)
    assert tower.calls == 1


def test_model_cached_merged_prefill_and_signed_decode_offset():
    model, tower, tower_rows, embedding = _vision_model()
    merged_calls = []
    decode_calls = []

    def merged(ids, positions, last_index, embeddings):
        merged_calls.append((ids.clone(), positions.clone(), embeddings.clone()))
        return embeddings

    def decode(ids, positions, last_index):
        decode_calls.append((ids.clone(), positions.clone()))
        return ids

    model.forward_merged = merged
    model.forward = decode
    payload = [VisionRequest(0, 42, [_image()])]
    first = _plan("prefill", [0, 1], [3, 1], [0, 0], [6, 1], [42, 7], payload)
    model.forward_multimodal(torch.tensor([2, 99, 99, 8]), torch.zeros(4, dtype=torch.long),
                             torch.tensor([2, 3]), first)
    assert tower.calls == 1 and 42 in model._vision_inputs
    first_merged = merged_calls[-1][2]
    assert torch.equal(first_merged[1:3], tower_rows[:2])
    second = _plan("prefill", [0], [3], [3], [6], [42])
    model.forward_multimodal(torch.tensor([99, 99, 4]), torch.tensor([3, 4, 5]), torch.tensor([2]), second)
    assert tower.calls == 1 and 42 not in model._vision_inputs
    assert torch.equal(merged_calls[-1][2][:2], tower_rows[2:])
    assert model._rope_offsets[42] == -2
    decode_plan = _plan("decode", [0, 1], [1, 1], [6, 1], [], [42, 7])
    model.forward_multimodal(torch.tensor([7, 9]), torch.tensor([6, 1]), torch.tensor([0, 1]), decode_plan)
    assert torch.equal(decode_calls[-1][1], torch.tensor([[4, 1], [4, 1], [4, 1]]))
    mixed = _plan("mixed", [1, 0], [3, 1], [0, 7], [6, 6], [123, 42], [VisionRequest(1, 123, [_image()])])
    model.forward_multimodal(torch.tensor([2, 99, 99, 7]), torch.tensor([0, 1, 2, 7]), torch.tensor([2, 3]), mixed)
    assert torch.equal(merged_calls[-1][1][:, -1], torch.tensor([5, 5, 5]))
    assert torch.equal(merged_calls[-1][2][-1], embedding[7])
    assert tower.calls == 2
    reused = _plan("prefill", [1], [3], [0], [6], [124], [VisionRequest(1, 124, [_image()])])
    model.forward_multimodal(torch.tensor([2, 99, 99]), torch.arange(3), torch.tensor([2]), reused)
    assert 123 not in model._vision_inputs and set(model._rope_offsets) == {42, 124}


def test_qsa_group_positions_do_not_cross_request_boundaries():
    positions = torch.tensor([[1, 2, 3, 4, 20], [5, 6, 7, 8, 21], [9, 10, 11, 12, 22]])
    layout = ({"start": 0, "tokens": 4}, {"start": 7, "tokens": 1})
    assert ops._logical_positions(positions, layout, positions.device).tolist() == [0, 1, 2, 3, 7]
    result = ops._group_rope_positions(positions, torch.tensor([3, 4]), 4, torch.tensor([1, 1, 1, 1, 2]))
    assert torch.equal(result, torch.stack([positions[:, 0], positions[:, 4] - 3], dim=1))


def test_qsa_group_rope_uses_canonical_group_start_and_logical_layout(monkeypatch):
    positions = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]])
    ends = torch.tensor([3])
    assert torch.equal(ops._group_rope_positions(positions, ends, 4), positions[:, :1])
    assert torch.equal(ops._group_rope_positions(positions[:, :1], torch.tensor([0]), 4),
                       positions[:, :1] - 3)
    seen = {}
    original = ops.rotary_table

    def spy(values, *args):
        seen["positions"] = values.clone()
        return original(values, *args)

    monkeypatch.setattr(ops, "rotary_table", spy)
    q = torch.zeros((1, 24, 256), dtype=torch.bfloat16)
    k = torch.zeros((1, 2, 256), dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    iq = torch.zeros((1, 4, 128), dtype=torch.bfloat16)
    ik = torch.zeros((1, 128), dtype=torch.bfloat16)
    pools = [torch.zeros((4, 2, 256), dtype=torch.bfloat16), torch.zeros((4, 2, 256), dtype=torch.bfloat16),
             torch.zeros((4, 128), dtype=torch.bfloat16), torch.zeros((1, 128), dtype=torch.bfloat16)]
    current = torch.tensor([[13], [23], [33]])
    ops.qsa_cache_update(
        q, k, v, iq, ik, pools, torch.tensor([[0, 0, 0, 0], [0, 1, 2, 3]]), torch.tensor([3]),
        torch.tensor([1]), current, index_q_norm=torch.zeros(128), index_k_norm=torch.zeros(128),
        eps=1e-6, rope={"rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                        "mrope_section": (11, 11, 10), "mrope_interleaved": True},
        rotary_dim_source=256, compress=4, budget=2,
        layout=({"row": 1, "begin": 0, "tokens": 1, "start": 3},),
    )
    assert torch.equal(seen["positions"], current - 3)
