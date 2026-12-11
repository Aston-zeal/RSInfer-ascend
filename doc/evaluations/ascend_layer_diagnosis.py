"""Route a native decode trial using pinned knowledge and paired device measurements."""

from hashlib import sha256
from statistics import median
from math import isfinite

from ascend_knowledge import INDEX, search


def diagnosis(candidate, result, remaining):
    query = "hc_combine" if candidate == "combine" else candidate
    cards = search(query + " profiling")
    plan = list(remaining)
    gains = {}
    spans = result.get("diagnostic_spans_ms", {})
    for card in cards:
        stage = card.get("stage")
        if stage and all(
            stage in spans.get(arm, {}) for arm in ("reference", candidate)
        ):
            a, b = (spans[arm][stage] for arm in ("reference", candidate))
            if len(a) == len(b) >= 2 and all(isfinite(x) and x > 0 for x in [*a, *b]):
                deltas = [x - y for x, y in zip(a, b, strict=True)]
                if min(deltas) <= 0 <= max(deltas):
                    continue
                gains[card["isolated_candidate"]] = median(deltas)
    reason = "keep_prefix_order"
    if result["decision"] == "retain_reference" and not any(
        any(v) for v in result["mismatches"]
    ):
        if gains:
            plan.sort(key=lambda name: -gains.get(name, 0))
            reason = "isolate_measured_stage" if plan else "no_eligible_candidate"
        elif any(c.get("stage") for c in cards):
            reason = "collect_paired_stage_times"
    return dict(
        query=query,
        index_sha256=sha256(INDEX.read_bytes()).hexdigest(),
        sources=[{k: c[k] for k in ("id", "blob", "url", "experiment")} for c in cards],
        measured_stage_gain_ms=gains,
        action=reason,
        next_candidates=plan,
    )
