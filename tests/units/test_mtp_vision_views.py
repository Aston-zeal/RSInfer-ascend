"""Exercise multimodal MTP plan dispatch without model weights or accelerator graphs."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from core.contracts.columns import Column
from core.contracts.multimodal import VisionImage, VisionRequest
from core.contracts.records import BatchPlan
from core.plan.unit import Plans
from executors.pytorch.spec import Speculative, view
from platforms.base import StaleGraph


def _prefill(d):
    return BatchPlan(
        Column.of("i32", [2, 0]), Column.of("i32", [2, 1]), Column.of("i32", [0, 0]),
        Column.of("i64", [7, 99, 5]), Column.of("u8", [0, 0]), "prefill", 0, d,
        next_tokens=Column.of("i64", [99, -1]), prompt_lengths=Column.of("i32", [4, 1]),
        request_ids=Column.of("i64", [42, 8]),
        vision=[VisionRequest(2, 42, [VisionImage(1, (1, 2, 4), (8, 1), "bf16", bytes(16))])],
    )


@pytest.mark.parametrize("d", [2, 3])
def test_vision_mtp_prefill_and_verify_views(d):
    calls: list[Any] = []

    def target(ids, pos, last, plan):
        calls.append(("target", plan, ids.tolist(), pos.tolist(), last.tolist()))
        return torch.zeros(len(last), 12), torch.zeros(len(ids), 2)

    def draft(ids, pos, hidden, last, plan):
        assert len(hidden) == len(ids)
        calls.append(("draft", plan, ids.tolist(), pos.tolist(), last.tolist()))
        return torch.zeros(len(last), 12), hidden[last]

    model = SimpleNamespace(forward_multimodal_hidden=target, draft_multimodal=draft)
    commit: Any = Mock()
    commit.commit.side_effect = lambda steps, kept: calls.append(("commit", steps.tolist()))
    plans = Plans(model, [], commit_backends=[commit])
    # A valid, matching graph would be picked if the vision guard were lost.
    deps: Any = Mock()
    plans.deps = deps
    deps.valid.return_value = True
    graph: Any = Mock()
    graph.run.side_effect = AssertionError("unexpected graph replay")
    plans.verify_graphs[2] = plans.draft_graphs[2] = graph
    plans.replayed = graph
    batch = Mock()
    batch.binding.buffers.return_value = {
        "spec.drafts": torch.zeros((4, d - 1), dtype=torch.int64),
        "spec.hidden": torch.zeros((4, 2)),
    }
    batch.committed.return_value = 6
    batch.has_drafts.return_value = True
    sampler = Mock()
    sampler.sample.return_value = torch.tensor([6, 9])
    sampler.accept.return_value = torch.arange(2 * d).view(2, d), torch.tensor([1, d])
    spec = Speculative(plans, batch, sampler, d, 2, "f32")
    prefill = _prefill(d)
    spec.prefill(prefill, [2, 0], [2, 1], [0, 0], torch.tensor([7, 99, 5]),
                 torch.tensor([0, 1, 0]), torch.tensor([1, 2]))
    assert calls[0][1] is calls[1][1] is prefill
    assert calls[1][2] == [99, 99, 9]  # next prompt token, then the other row's sampled tail
    assert plans.replayed is None
    calls.clear()
    decode = BatchPlan(
        prefill.rows, Column.of("i32", [1, 1]), Column.of("i32", [4, 1]),
        Column.of("i64", [9]), Column.of("u8", [1, 0]), "decode", 0, d,
        request_ids=prefill.request_ids,
    )
    spec.decode(decode, [2, 0], [4, 1], torch.tensor([6, 9]), ([], [], []))
    assert [c[0] for c in calls] == ["draft"] * (d - 2) + ["target", "commit", "draft"]
    for call in calls[:-2] + calls[-1:]:
        plan = call[1]
        assert plan.request_ids == prefill.request_ids and plan.rows == prefill.rows
        assert not plan.vision and list(plan.positions.values()) == [6, 1]
    verify, committed, extend = calls[-3:]
    assert verify[1] is extend[1]
    assert list(verify[1].num_tokens.values()) == [d, d]
    assert verify[3] == extend[3] == list(range(6, 6 + d)) + list(range(1, 1 + d))
    assert verify[4] == list(range(2 * d))
    assert committed[1] == [0, d - 1] and extend[4] == [0, 2 * d - 1]
    graph.run.assert_not_called()
    graph.extend.run.assert_not_called()


def test_required_graph_rejects_vision_before_backend_preparation():
    batch: Any = Mock()
    backend: Any = Mock()
    plans = Plans(Mock(), [], required=True, draft_backends=[backend])
    plans.eager.backends.append(backend)
    tensor = torch.zeros(1, dtype=torch.long)
    plan = _prefill(2)
    decode = view([2, 0], [2, 2], [4, 1], "decode", 2, request_ids=plan.request_ids)
    with pytest.raises(StaleGraph, match="multimodal"):
        plans.prefill_hidden(batch, plan, tensor, tensor, tensor)
    with pytest.raises(StaleGraph, match="multimodal"):
        plans.verify(batch, decode, tensor, tensor)
    with pytest.raises(StaleGraph, match="multimodal"):
        plans.draft(batch, decode, tensor, tensor, tensor, tensor)
    backend.prepare.assert_not_called()


def test_plain_verify_still_replays_graph():
    plans = Plans(Mock(), [])
    deps: Any = Mock()
    plans.deps = deps
    deps.valid.return_value = True
    graph: Any = Mock()
    plans.verify_graphs[1] = graph
    batch: Any = Mock()
    plain = view([0], [2], [5], "decode", 2)
    ids = torch.tensor([4, 7])
    pos = torch.tensor([5, 6])
    plans.verify(batch, plain, ids, pos)
    graph.run.assert_called_once_with(batch, plain, ids, pos)
    assert plans.replayed is graph
