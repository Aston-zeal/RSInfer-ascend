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
