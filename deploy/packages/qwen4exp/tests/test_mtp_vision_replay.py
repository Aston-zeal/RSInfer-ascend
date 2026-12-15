"""CPU contract checks for shifted vision inputs and accepted-prefix PLE replay."""

from types import SimpleNamespace

import msgspec
import pytest
import torch

from test_model_assembly import DRAFT, _batch, _plan as layer_plan, harness
from test_multimodal_model import VisionImage, VisionRequest, _plan, _vision_model


PROMPT = torch.tensor([2, 99, 99, 99, 99, 3, 4, 99, 99, 99, 5, 6, 7])
ROPE = torch.tensor([
    [0, 1, 1, 1, 1, 3, 4, 5, 5, 5, 8, 9, 10],
    [0, 1, 1, 2, 2, 3, 4, 5, 5, 5, 8, 9, 10],
    [0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
])


def _run_chunks(ends, rid=42, model=None):
    if model is None:
        model, _, _, _ = _vision_model()
    embedding = torch.arange(20, dtype=torch.bfloat16).reshape(10, 2)
    projected = [torch.arange(20, 28).reshape(4, 2).bfloat16(),
                 torch.arange(40, 46).reshape(3, 2).bfloat16()]
    grids = [(1, 4, 4), (1, 2, 6)]
    images = [VisionImage(start, grid, (n, 2), "f32", bytes(n * 8))
              for start, grid, n in zip((1, 7), grids, (16, 12), strict=True)]
    calls = []

    def tower(pixels, grid):
        index = len(calls)
        assert grid.tolist() == [list(grids[index])]
        assert tuple(pixels.shape) == images[index].shape
        calls.append(index)
        return projected[index]

    target_positions, draft_positions = [], []

    def target(ids, rope, merged):
        target_positions.append(rope.clone())
        return embedding[ids] if merged is None else merged

    def draft(ids, rope, hidden, last, merged_embeddings=None):
        draft_positions.append(rope.clone())
        return merged_embeddings, hidden[last]

    model._vision_tower = tower
    model._target = target
    model._logits = lambda hidden, weights: hidden
    model.draft_forward = draft
    expected = torch.cat([embedding[[2]], projected[0], embedding[[3, 4]], projected[1],
                          embedding[[5, 6, 7, 8]]])
    shifted = torch.cat([PROMPT[1:], torch.tensor([8])])
    start = 0
    for end in ends:
        payload = [VisionRequest(0, rid, images)] if not start else []
        plan = _plan("prefill", [0], [end - start], [start], [len(PROMPT)], [rid], payload)
        plan = msgspec.structs.replace(plan, draft_tokens=DRAFT)
        logical = torch.arange(start, end)
        last = torch.tensor([end - start - 1])
        _, hidden = model.forward_multimodal_hidden(PROMPT[start:end], logical, last, plan)
        merged, selected = model.draft_multimodal(shifted[start:end], logical, hidden, last, plan)
        assert torch.equal(hidden, expected[start:end])
        assert torch.equal(merged, expected[start + 1:end + 1])
        assert torch.equal(selected, hidden[last])
        assert torch.equal(target_positions[-1], ROPE[:, start:end])
        assert torch.equal(draft_positions[-1], ROPE[:, start:end])
        assert torch.equal(logical, torch.arange(start, end))
        start = end
    assert calls == [0, 1]
    assert (rid in model._vision_inputs) == (start < len(PROMPT))
    assert model._rope_offsets[rid] == -2
    return model, target_positions, draft_positions


@pytest.mark.parametrize("ends", [(13,), (3, 8, 13), (1, 5, 7, 10, 12, 13)])
def test_two_images_shifted_draft_and_reordered_verify(ends):
    model, target, draft = _run_chunks(ends)
    for rows, requests, starts, expected in (
        ([1, 0], [7, 42], [2, 13], [2, 11]),
        ([0, 1], [42, 7], [14, 6], [12, 6]),  # only the first visual token survived
    ):
        plan = _plan("decode", rows, [DRAFT] * 2, starts, [], requests)
        plan = msgspec.structs.replace(plan, draft_tokens=DRAFT)
        logical = torch.cat([torch.arange(s, s + DRAFT) for s in starts])
        original = logical.clone()
        ids = torch.arange(2 * DRAFT)
        _, hidden = model.forward_multimodal_hidden(ids, logical, ids, plan)
        last = torch.tensor([i * DRAFT + (0 if rid == 42 else DRAFT - 1)
                             for i, rid in enumerate(requests)])
        _, selected = model.draft_multimodal(ids, logical, hidden, last, plan)
        rope = torch.cat([torch.arange(s, s + DRAFT) for s in expected]).expand(3, -1)
        assert torch.equal(target[-1], rope) and torch.equal(draft[-1], rope)
        assert torch.equal(logical, original) and torch.equal(selected, hidden[last])


def test_verify_rope_is_consumed_once_and_does_not_cross_position_changes():
    from unittest.mock import patch

    model, _, draft = _run_chunks((13,))
    plan = msgspec.structs.replace(_plan("decode", [0], [DRAFT], [13], [], [42]), draft_tokens=DRAFT)
    ids = torch.arange(DRAFT)
    logical = ids + 13
    with patch.object(model, "_multimodal_inputs", wraps=model._multimodal_inputs) as inputs:
        _, hidden = model.forward_multimodal_hidden(ids, logical, ids, plan)
        model.draft_multimodal(ids, logical, hidden, ids, plan)
        assert inputs.call_count == 1
        model.draft_multimodal(ids, logical, hidden, ids, plan)
        assert inputs.call_count == 2
        model.forward_multimodal_hidden(ids, logical, ids, plan)
        model.draft_multimodal(ids, logical + 1, hidden, ids, plan)
        assert inputs.call_count == 4
        assert torch.equal(draft[-1], (logical - 1).expand(3, -1))


@pytest.mark.parametrize("width", [1, 2, 4])
def test_qsa_verify_uses_causal_chunks_and_preserves_row_slots(width):
    from layers.qwen4exp.qsa import QsaLayer

    layer = QsaLayer(None, None, None, None, native=True, native_attention=True, batch_kernel=True)
    batch = _batch(2, {0: list(range(10)), 1: list(range(11))})
    plan = layer_plan([1, 0], [width, width], [5, 3], phase="decode", draft=width if width > 1 else 0)
    layer.prepare(batch, plan, SimpleNamespace(phase="decode", bucket=0))
    m = layer.metadata
    assert m is not None and m.phase == "decode"
    assert [entry["tokens"] for entry in m.layout] == [1] * (2 * width)
    assert [entry["begin"] for entry in m.layout] == list(range(2 * width))
    assert [entry["start"] for entry in m.layout] == list(range(5, 5 + width)) + list(range(3, 3 + width))
    assert m.token_rows.tolist() == [2] * width + [1] * width
    table = batch.binding.buffers()["req_to_token"]
    assert torch.equal(m.token_slots, torch.cat([table[2, 5:5 + width], table[1, 3:3 + width]]))


def test_partial_acceptance_keeps_rows_and_prefix_snapshots_independent():
    from layers.qwen4exp.ple import PleLayer, PleMetadata
    from kernels.qwen4exp import ops

    kernels = {"qwen4exp.ple_commit@1": ops.ple_commit, "qwen4exp.context_after@1": ops.context_after}
    layer = PleLayer(lambda phase, name: kernels[name], None, SimpleNamespace(eos=9), draft_tokens=4)
    conv = torch.arange(5 * 7).view(5, 1, 7).float()
    original = conv.clone()
    context = torch.full((5, 3), -1)
    layer.metadata = PleMetadata(torch.tensor([1, 2]), torch.tensor([0, 4, 8]), torch.ones(2).bool(),
                                 [4, 4], False, 4, torch.tensor([3, 4]),
                                 tokens=torch.tensor([10, 11, 12, 13, 20, 9, 22, 23]),
                                 base_context=torch.tensor([[1, 2, 3], [4, 5, 6]]),
                                 conv_pool=conv, context_pool=context)
    layer.commit(torch.tensor([0, 2]), torch.tensor([0, 0]))
    assert context[1:].tolist() == [[2, 3, 10], [9, 9, 22], [2, 3, 10], [5, 6, 20]]
    assert torch.equal(conv[3:5, :, :3], original[1:3, :, 1:4])


def test_cancelled_visual_row_reuse_discards_pending_features_and_offset():
    model, _, _ = _run_chunks((3,))
    _run_chunks((3, 8, 13), rid=71, model=model)
    assert not model._vision_inputs
    assert model._rope_offsets == {71: -2}


@pytest.mark.parametrize("extra", [0, 1, DRAFT - 1])
def test_verify_commit_matches_serial_ple_and_next_output(extra):
    h = harness(draft=DRAFT)
    h.start()
    backend = h.services["layers.qwen4exp@1"]
    backend.resolve(h.model.assembly.states)
    weights = h.weights.bind("model.language_model.layers.1.").buffers()
    tokens = torch.arange(10, 10 + 3 + DRAFT + 1)
    batch = _batch(1, {0: tokens.tolist()})
    residual = torch.randn(len(tokens), h.config.text.residual_width,
                           generator=torch.Generator().manual_seed(17)).bfloat16()
    cache = h.ple.bind(1).buffers()
    width = (h.config.text.ple_conv - 1) * h.config.text.ngram

    def run(start, indices, phase="decode", draft=0):
        plan = layer_plan([0], [len(indices)], [start], phase=phase, draft=draft)
        backend.prepare(batch, plan, SimpleNamespace(phase=phase, bucket=0))
        return backend.forward_ple(1, residual[indices], weights, tokens[indices])

    def snapshot():
        return cache["context"][1].clone(), cache["conv"][1, :, :width].clone()

    # The scheduler carries D on every speculative plan, including prompt chunks.
    run(0, [0, 1, 2], "prefill", draft=DRAFT)
    prefix = {name: cache[name].clone() for name in ("context", "conv")}
    run(3, list(range(3, 3 + DRAFT)), draft=DRAFT)
    backend.commit(torch.tensor([extra]), torch.tensor([-1]))
    committed = snapshot()
    next_position = 4 + extra
    # The correction token differs from every rejected draft.
    corrected = run(next_position, [-1])
    for name, value in prefix.items():
        cache[name].copy_(value)
    for index in range(3, next_position):
        run(index, [index])
    context, conv = snapshot()
    assert torch.equal(committed[0], context)
    torch.testing.assert_close(committed[1], conv)
    torch.testing.assert_close(corrected, run(next_position, [-1]))
