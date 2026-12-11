"""Routing tests for the native long-window runner's command-line import layout."""

from importlib import import_module
from pathlib import Path
from typing import Any


def test_route_uses_measured_stage_only_after_exact_rejection(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "doc/evaluations")
    )
    diagnose = import_module("ascend_layer_diagnosis").diagnosis
    result: dict[str, Any] = dict(decision="retain_reference", mismatches=[[0, 0, 0]])
    eligible = ["gdn", "combine"]
    plan = diagnose("gdn_combine", result, eligible)
    assert plan["action"] == "collect_paired_stage_times"
    assert {s["id"] for s in plan["sources"]} >= {"native-gdn", "native-hc-combine"}
    result["diagnostic_spans_ms"] = {
        "reference": {"recurrence": [1, 1], "residual_combine": [1, 1]},
        "gdn_combine": {"recurrence": [2, 2], "residual_combine": [0.8, 0.7]},
    }
    assert diagnose("gdn_combine", result, eligible)["next_candidates"] == [
        "combine",
        "gdn",
    ]
    result["diagnostic_spans_ms"]["gdn_combine"] = {
        "recurrence": [2, 0.5],
        "residual_combine": [0.8, 2],
    }
    assert diagnose("gdn_combine", result, eligible)["next_candidates"] == eligible
    result["mismatches"] = [[1, 0, 0]]
    assert diagnose("gdn_combine", result, eligible)["action"] == "keep_prefix_order"
