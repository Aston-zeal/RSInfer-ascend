import json
from types import SimpleNamespace
from typing import Any
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from doc.evaluations.native_http_ab import capture, compare, parse_stream


def event(text, final=False, identity="config-a"):
    frame: dict[str, Any] = dict(
        model="fixture",
        choices=[dict(text=text, finish_reason="length" if final else None)],
    )
    if final:
        frame.update(
            engine_identities=[identity],
            engine_finish_reason="length",
            usage=dict(prompt_tokens=4, completion_tokens=7),
        )
    return b"data: " + json.dumps(frame).encode() + b"\n\n"


def test_native_stream_uses_usage_not_chunks():
    lines = [event(""), event("abc"), event("def", True), b"data: [DONE]\n"]
    metric = parse_stream(
        lines, "fixture", "config-a", 0, iter([0.01, 0.02, 0.08]).__next__
    )
    assert metric["ttft_ms"] == 20
    assert metric["tpot_ms"] == pytest.approx(10)
    with pytest.raises(ValueError, match="identity"):
        parse_stream(lines, "fixture", "other", 0, iter([0.01, 0.02, 0.08]).__next__)


def test_http_capture_and_compare(tmp_path):
    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["stream"]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(event("abc") + event("def", True) + b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        path = tmp_path / "requests.jsonl"
        path.write_text(
            (json.dumps(dict(model="fixture", prompt="foo", max_tokens=7)) + "\n") * 2
        )
        args = SimpleNamespace(
            url=f"http://127.0.0.1:{server.server_port}/v1/completions",
            identity="config-a",
            requests=path,
            cards=1,
            qps_per_card=20,
            workers=4,
            timeout=4,
        )
        baseline = capture(args)
        candidate = capture(args)
        assert compare(baseline, candidate)["visible_output_mismatches"] == 0
        with pytest.raises(ValueError, match="requests_sha256"):
            compare(baseline, dict(candidate, requests_sha256="another-trace"))
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_multimodal_business_bundle_preserves_every_image():
    from doc.evaluations.native_http_ab import read_requests

    parts = [
        {"type": "image_url", "image_url": {"url": f"http://example.invalid/{i}"}}
        for i in range(15)
    ]
    req = dict(
        id="fixture",
        model="fixture",
        messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": parts},
        ],
        max_tokens=700,
        ignore_eos=True,
    )
    workload = dict(
        num_requests=1, num_images=15, output_tokens=700, target_input_tokens=12000
    )
    bundle = dict(format_version=1, workload=workload, requests=[req])
    assert read_requests(json.dumps(bundle, indent=2).encode()) == [req]
    parts.pop()
    with pytest.raises(ValueError, match="declared"):
        read_requests(json.dumps(bundle).encode())


# Gate CLI usage: native_http_ab.py stage-one-policy BASE_ID CAND_ID 8 requests.json suites.json
# Pass the resulting policy and independently measured gpqa/mme evidence to the gate subcommand.
def test_stage_one_business_gate_and_rejections(tmp_path):
    from doc.evaluations.native_http_ab import evaluate_service, stage_one_policy
    from copy import deepcopy

    req = {"messages": [{"content": [{"type": "image_url"}] * 15}], "max_tokens": 700}
    bundle = dict(
        format_version=1,
        workload=dict(
            num_images=15,
            num_requests=100,
            target_input_tokens=12000,
            output_tokens=700,
        ),
        requests=[req] * 100,
    )
    path = tmp_path / "business.json"
    path.write_text(json.dumps(bundle))
    suites = {k: dict(dataset_sha256="c" * 64, evaluated=198) for k in ("gpqa", "mme")}
    policy = stage_one_policy("baseline-id", "candidate-id", 8, path, suites)

    def arm(identity, ms) -> dict[str, Any]:
        rows = [
            dict(
                start=1 + i / 1.9,
                end=11 + i / 1.9,
                ttft_ms=400,
                tpot_ms=ms,
                generated=700,
                prompt=12000,
                images=15,
                output_sha256="f" * 64,
            )
            for i in range(100)
        ]
        return dict(
            identity=identity,
            cards=8,
            qps_per_card=1.9 / 8,
            requests_sha256=policy["requests_sha256"],
            rows=rows,
            observed_arrival_qps_per_card=1.9 / 8,
            completed_qps_per_card=100 / (10 + 99 / 1.9) / 8,
        )

    a, b = arm("baseline-id", 15), arm("candidate-id", 13)
    accuracy = {
        k: dict(
            identity=arm_["identity"],
            **{s: dict(**m, score=81.0) for s, m in suites.items()},
        )
        for k, arm_ in (("baseline", a), ("candidate", b))
    }

    def gate(candidate=b):
        return evaluate_service(a, candidate, policy, accuracy)

    assert gate()["decision"] == "promoted" and gate()["target_met"]
    assert gate(arm("candidate-id", 13.1))["decision"] == "promoted"
    assert not gate(arm("candidate-id", 13.1))["target_met"]
    for field, value in (
        ("identity", "another"),
        ("requests_sha256", "0" * 64),
        ("observed_arrival_qps_per_card", 0.19),
    ):
        assert gate(dict(b, **{field: value}))["decision"] == "reject"
    for field, value in (
        ("images", 14),
        ("tpot_ms", float("nan")),
    ):
        bad = deepcopy(b)
        for row in bad["rows"]:
            row[field] = value
        assert gate(bad)["decision"] == "reject"

    # Hold offered arrivals fixed and vary only the drain. Both arms still have
    # identical first-to-last departure spacing, which cannot measure this effect.
    def extend_drain(arm, extra):
        for row in arm["rows"]:
            row["end"] += extra
        arm["completed_qps_per_card"] = 100 / (10 + 99 / 1.9 + extra) / 8

    extend_drain(a, 3)
    assert a["completed_qps_per_card"] < 0.2 and gate()["target_met"]
    slow = deepcopy(b)
    extend_drain(slow, 2)
    slow_result = gate(slow)
    assert (
        slow_result["decision"] == "promoted"
        and not slow_result["target_checks"]["completed_qps"]
    )
    for row in slow["rows"]:
        row["ttft_ms"] = 401.0
    assert not gate(slow)["target_checks"]["ttft"]
    assert not gate(slow)["target_met"]
    assert gate(dict(b, qps_per_card=0.2))["decision"] == "reject"
    del accuracy["candidate"]["mme"]
    assert gate()["decision"] == "reject"
    accuracy["candidate"]["mme"] = dict(**suites["mme"], score=80.0)
    assert gate()["decision"] == "reject"
