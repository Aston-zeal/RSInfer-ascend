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
        return dict(start=start, end=time.monotonic(), **metrics)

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
    args = parser.parse_args()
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
