"""Capture one open-loop native completion-service arm, or compare two captures.

Input can be OpenAI request JSONL or a version 1 business workload JSON bundle. Use the
same request file, physical card count and arrival rate across deployments. A run
identity identifies a service configuration; checkpoint provenance and image
processing require independent deployment evidence.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen


def parse_stream(lines, model, identity, start, now):
    text = hashlib.sha256()
    first = last = terminal = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        if terminal is not None:
            raise ValueError("unexpected event after final choice")
        obj = json.loads(payload)
        stamp = now()
        if "error" in obj or obj["model"] != model:
            raise ValueError("stream error or unexpected model")
        (choice,) = obj["choices"]
        content = choice.get("text", choice.get("delta", {}).get("content"))
        if content:
            text.update(content.encode())
            if first is None:
                first = stamp
            last = stamp
        if choice["finish_reason"] is not None:
            if (
                obj.get("engine_identities") != [identity]
                or obj.get("engine_finish_reason") != "length"
            ):
                raise ValueError(
                    "native identity changed or completion did not reach length"
                )
            terminal = obj["usage"]
    else:
        raise ValueError("stream disconnected before DONE")
    if terminal is None or first is None or last == first:
        raise ValueError("insufficient visible streaming timing evidence")
    count = terminal["completion_tokens"]
    if count < 2:
        raise ValueError("too few generated tokens for TPOT")
    return dict(
        prompt=terminal["prompt_tokens"],
        generated=count,
        output_sha256=text.hexdigest(),
        ttft_ms=(first - start) * 1000,
        tpot_ms=(last - first) * 1000 / (count - 1),
    )


def read_requests(raw):
    try:
        bundle = json.loads(raw)
    except json.JSONDecodeError:
        return [json.loads(row) for row in raw.splitlines() if row.strip()]
    if isinstance(bundle, dict) and "requests" in bundle:
        workload = bundle["workload"]
        requests = bundle["requests"]
        if (
            bundle.get("format_version") != 1
            or not isinstance(requests, list)
            or len(requests) != workload["num_requests"]
        ):
            raise ValueError("unsupported or incomplete business workload")
        for row in requests:
            images = sum(
                part.get("type") == "image_url"
                for msg in row["messages"]
                if isinstance(msg["content"], list)
                for part in msg["content"]
            )
            if (
                images != workload["num_images"]
                or row["max_tokens"] != workload["output_tokens"]
            ):
                raise ValueError("request differs from declared business workload")
        return requests
    return [bundle]


def capture(args):
    raw = args.requests.read_bytes()
    requests = read_requests(raw)
    rate = args.cards * args.qps_per_card
    if len(requests) < 2 or args.cards < 1 or not math.isfinite(rate) or rate <= 0:
        raise ValueError(
            "require two or more requests and a positive physical-card load"
        )

    def send(body):
        packet = Request(
            args.url,
            json.dumps(dict(body, stream=True)).encode(),
            {"Content-Type": "application/json"},
        )
        start = time.monotonic()
        with urlopen(packet, timeout=args.timeout) as response:
            metrics = parse_stream(
                response, body["model"], args.identity, start, time.monotonic
            )
        if metrics["generated"] != body["max_tokens"]:
            raise ValueError("unexpected completion length")
        end = time.monotonic()
        images = sum(
            isinstance(part, dict) and part.get("type") == "image_url"
            for msg in body.get("messages", [])
            if isinstance(msg["content"], list)
            for part in msg["content"]
        )
        return dict(start=start, end=end, images=images, **metrics)

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        start = time.monotonic()
        pending = []
        for i, body in enumerate(requests):
            time.sleep(max(0, start + i / rate - time.monotonic()))
            pending.append(workers.submit(send, body))
        rows = [job.result() for job in pending]
    starts = [r["start"] for r in rows]
    return dict(
        requests_sha256=hashlib.sha256(raw).hexdigest(),
        cards=args.cards,
        qps_per_card=args.qps_per_card,
        identity=args.identity,
        observed_arrival_qps_per_card=(len(rows) - 1)
        / (max(starts) - min(starts))
        / args.cards,
        completed_qps_per_card=len(rows)
        / (max(r["end"] for r in rows) - min(starts))
        / args.cards,
        rows=rows,
    )


def compare(a, b):
    for k in ("requests_sha256", "cards", "qps_per_card"):
        if a[k] != b[k]:
            raise ValueError(f"unmatched {k}")
    result = {}
    for key, arm in (("baseline", a), ("candidate", b)):
        result[key] = dict(
            ttft_p50_ms=statistics.median(r["ttft_ms"] for r in arm["rows"]),
            tpot_avg_ms=statistics.mean(r["tpot_ms"] for r in arm["rows"]),
            observed_arrival_qps_per_card=arm["observed_arrival_qps_per_card"],
            completed_qps_per_card=arm["completed_qps_per_card"],
        )
    pairs = list(zip(a["rows"], b["rows"], strict=True))
    if any(
        (x["prompt"], x["generated"]) != (y["prompt"], y["generated"]) for x, y in pairs
    ):
        raise ValueError("unmatched server token counts")
    result["visible_output_mismatches"] = sum(
        x["output_sha256"] != y["output_sha256"] for x, y in pairs
    )
    result["tpot_gain_ms"] = (
        result["baseline"]["tpot_avg_ms"] - result["candidate"]["tpot_avg_ms"]
    )
    return result


def stage_one_policy(
    baseline_identity,
    candidate_identity,
    cards,
    requests_path,
    accuracy_suites,
    *,
    offered_qps_per_card=1.9 / 8,
):
    """Build the phase-one policy from the actual versioned 100-request business manifest."""
    raw = requests_path.read_bytes()
    bundle = json.loads(raw)
    read_requests(raw)
    expected = dict(
        num_requests=100, num_images=15, target_input_tokens=12000, output_tokens=700
    )
    if bundle.get("format_version") != 1 or any(
        bundle["workload"].get(k) != v for k, v in expected.items()
    ):
        raise ValueError(
            "stage one requires the 100-request 12K/15-image/700-output manifest"
        )
    return dict(
        stage="one",
        baseline_identity=baseline_identity,
        candidate_identity=candidate_identity,
        cards=cards,
        requests_sha256=hashlib.sha256(raw).hexdigest(),
        offered_qps_per_card=offered_qps_per_card,
        target_completed_qps_per_card=0.2,
        min_requests=100,
        min_prompt_tokens=12000,
        output_tokens=700,
        images_per_request=15,
        max_arrival_relative_error=0.01,
        max_ttft_p50_ms=400,
        target_tpot_ms=13,
        accuracy_suites=accuracy_suites,
    )


def evaluate_service(baseline, candidate, policy, accuracy):
    """Fail-closed service gate. The policy pins the workload and accuracy manifests.

    accuracy_suites maps gpqa and mme to {dataset_sha256, evaluated}. The external
    evaluator must bind its scores to the same service identity as the capture.
    target_met is independent of promotion of an incremental improvement.
    """

    def positive(x):
        return type(x) in (int, float) and math.isfinite(x) and x > 0

    def digest(x):
        return (
            isinstance(x, str)
            and len(x) == 64
            and all(c in "0123456789abcdef" for c in x)
        )

    reasons = []
    try:
        for k in ("cards", "min_requests", "min_prompt_tokens", "output_tokens"):
            if type(policy[k]) is not int or policy[k] < 1:
                raise ValueError(f"invalid {k}")
        if policy["min_requests"] < 2 or policy["output_tokens"] < 2:
            raise ValueError("insufficient request or token count")
        if not all(
            positive(policy[k])
            for k in (
                "offered_qps_per_card",
                "target_completed_qps_per_card",
                "max_ttft_p50_ms",
                "target_tpot_ms",
            )
        ):
            raise ValueError("invalid timing or rate policy")
        tol = policy["max_arrival_relative_error"]
        if type(tol) not in (int, float) or not 0 <= tol < 1:
            raise ValueError("invalid offered load tolerance")
        if not digest(policy["requests_sha256"]):
            raise ValueError("invalid request manifest digest")
        if policy.get("stage") == "one":
            fixed = dict(
                target_completed_qps_per_card=0.2,
                min_requests=100,
                min_prompt_tokens=12000,
                output_tokens=700,
                images_per_request=15,
                max_ttft_p50_ms=400,
                target_tpot_ms=13,
            )
            if any(policy[k] != v for k, v in fixed.items()) or tol > 0.01:
                raise ValueError("invalid stage-one policy")
        identities = [policy[k + "_identity"] for k in ("baseline", "candidate")]
        if (
            not all(isinstance(i, str) and i.strip() for i in identities)
            or identities[0] == identities[1]
        ):
            raise ValueError("distinct pinned native identities required")
        suites = policy["accuracy_suites"]
        if set(suites) != {"gpqa", "mme"}:
            raise ValueError("both gpqa and mme manifests required")
        for suite, manifest in suites.items():
            if (
                not digest(manifest["dataset_sha256"])
                or type(manifest["evaluated"]) is not int
                or manifest["evaluated"] <= 0
            ):
                raise ValueError(f"invalid {suite} manifest")
        for label, arm, identity in zip(
            ("baseline", "candidate"), (baseline, candidate), identities, strict=True
        ):
            if arm["identity"] != identity or accuracy[label]["identity"] != identity:
                reasons.append(f"{label}: identity mismatch")
            if (
                any(arm[k] != policy[k] for k in ("cards", "requests_sha256"))
                or arm["qps_per_card"] != policy["offered_qps_per_card"]
            ):
                reasons.append(f"{label}: workload mismatch")
            rows = arm["rows"]
            if len(rows) < policy["min_requests"] or not all(
                type(r["generated"]) is int
                and r["generated"] == policy["output_tokens"]
                and type(r["prompt"]) is int
                and r["prompt"] >= policy["min_prompt_tokens"]
                and digest(r["output_sha256"])
                and positive(r["ttft_ms"])
                and positive(r["tpot_ms"])
                and positive(r["start"])
                and positive(r["end"])
                and r["end"] > r["start"]
                for r in rows
            ):
                raise ValueError(f"{label}: invalid or incomplete request evidence")
            if "images_per_request" in policy and any(
                r["images"] != policy["images_per_request"] for r in rows
            ):
                reasons.append(f"{label}: image workload mismatch")
            if policy.get("stage") == "one" and len(rows) != 100:
                reasons.append(f"{label}: stage-one request count mismatch")
            starts = [r["start"] for r in rows]
            arrival = (len(rows) - 1) / (max(starts) - min(starts)) / policy["cards"]
            completed = (
                len(rows)
                / (max(r["end"] for r in rows) - min(starts))
                / policy["cards"]
            )
            if not math.isclose(
                arrival, arm["observed_arrival_qps_per_card"]
            ) or not math.isclose(completed, arm["completed_qps_per_card"]):
                reasons.append(f"{label}: inconsistent rate evidence")
            if abs(arrival / policy["offered_qps_per_card"] - 1) > tol:
                reasons.append(f"{label}: achieved arrival rate outside policy")
            for suite, manifest in suites.items():
                score = accuracy[label][suite]
                if (
                    any(
                        score[k] != manifest[k] for k in ("dataset_sha256", "evaluated")
                    )
                    or type(score["score"]) not in (int, float)
                    or not math.isfinite(score["score"])
                    or score["score"] < 0
                ):
                    reasons.append(f"{label}: invalid {suite} evidence")
        for suite in suites:
            if (
                accuracy["candidate"][suite]["score"]
                < accuracy["baseline"][suite]["score"]
            ):
                reasons.append(f"{suite} regression")
        metrics = compare(baseline, candidate)
        if metrics["visible_output_mismatches"]:
            reasons.append("visible output mismatch")
        thresholds = {
            "ttft": metrics["candidate"]["ttft_p50_ms"] <= policy["max_ttft_p50_ms"],
            "tpot": metrics["candidate"]["tpot_avg_ms"] <= policy["target_tpot_ms"],
            "completed_qps": metrics["candidate"]["completed_qps_per_card"]
            >= policy["target_completed_qps_per_card"],
        }
        target_met = not reasons and all(thresholds.values())
        if metrics["tpot_gain_ms"] <= 0:
            reasons.append("no TPOT improvement")
        return dict(
            decision="reject" if reasons else "promoted",
            reasons=reasons,
            metrics=metrics,
            target_checks=thresholds,
            target_met=target_met,
        )
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
        return dict(
            decision="reject",
            reasons=[*reasons, f"invalid evidence: {exc}"],
            target_met=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    arm = subs.add_parser("capture")
    for name in ("url", "identity", "requests", "output"):
        arm.add_argument(name, type=Path if name in ("output", "requests") else str)
    arm.add_argument("--cards", type=int, required=True)
    arm.add_argument("--qps-per-card", type=float, default=0.2)
    arm.add_argument("--workers", type=int, default=64)
    arm.add_argument("--timeout", type=float, default=300)
    pair = subs.add_parser("compare")
    pair.add_argument("baseline", type=Path)
    pair.add_argument("candidate", type=Path)
    gate = subs.add_parser("gate")
    for name in ("baseline", "candidate", "policy", "accuracy"):
        gate.add_argument(name, type=Path)
    stage = subs.add_parser("stage-one-policy")
    for name in (
        "baseline_identity",
        "candidate_identity",
        "cards",
        "requests",
        "accuracy_suites",
    ):
        stage.add_argument(
            name,
            type=int
            if name == "cards"
            else Path
            if name in ("requests", "accuracy_suites")
            else str,
        )
    stage.add_argument("--offered-qps-per-card", type=float, default=1.9 / 8)
    args = parser.parse_args()
    if args.action == "stage-one-policy":
        print(
            json.dumps(
                stage_one_policy(
                    args.baseline_identity,
                    args.candidate_identity,
                    args.cards,
                    args.requests,
                    json.loads(args.accuracy_suites.read_bytes()),
                    offered_qps_per_card=args.offered_qps_per_card,
                ),
                indent=2,
            )
        )
        raise SystemExit(0)
    if args.action == "gate":
        result = evaluate_service(
            *(
                json.loads(getattr(args, name).read_bytes())
                for name in ("baseline", "candidate", "policy", "accuracy")
            )
        )
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["decision"] == "promoted" else 1)
    if args.action == "capture":
        args.output.write_text(json.dumps(capture(args), indent=2) + "\n")
    else:
        print(
            json.dumps(
                compare(
                    json.loads(args.baseline.read_bytes()),
                    json.loads(args.candidate.read_bytes()),
                ),
                indent=2,
            )
        )
