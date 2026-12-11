"""Coverage of task dependencies, hardware reservations and agent slot reuse."""

from graphlib import CycleError

import pytest

from doc.evaluations.parallel_tuning import dispatch_plan


def test_fill_slots_without_blocking_independent_tasks():
    tasks = [
        dict(id="base", state="running", exclusive=["card1"]),
        dict(id="ab", state="ready", after=["base"]),
        dict(id="collides", state="ready", exclusive=["card1"]),
        dict(id="search", state="ready", exclusive=["card0"]),
        dict(id="cpu", state="ready"),
    ]
    plan = dispatch_plan(tasks, 3)
    assert [t["id"] for t in plan["launch"]] == ["search", "cpu"]
    assert plan["waiting"] == {
        "ab": {"after": ["base"]},
        "collides": {"exclusive": ["card1"]},
    }
    tasks[0]["state"] = "done"
    assert dispatch_plan(tasks, 1)["launch"] == [tasks[1]]


def test_reject_ambiguous_or_cyclic_work():
    with pytest.raises(CycleError):
        dispatch_plan([dict(id="a", state="ready", after=["a"])], 1)
    with pytest.raises(ValueError, match="both hold"):
        dispatch_plan(
            [dict(id=k, state="running", exclusive=["card"]) for k in ("a", "b")], 2
        )
