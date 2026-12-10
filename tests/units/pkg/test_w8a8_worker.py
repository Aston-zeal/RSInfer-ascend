"""Run the packaged expert through the decode worker and check its result boundary."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("expert_id", [0, 1])
def test_expert_decode_step(tmp_path: Path, expert_id: int) -> None:
    expert = {"gate": [[1, 0]], "up": [[1, 0]], "down": [[-1], [1]],
              "gate_scales": [1], "up_scales": [1], "down_scales": [1, 1]}
    case = {"experts": [expert], "tokens": [[1, 0], [1, 0]], "token_scales": [1, 1],
            "active": [True, False], "routes": [[[expert_id, 1]], [[0, 1]]]}
    source = tmp_path / "fixture.json"
    result = tmp_path / "result.json"
    source.write_text(json.dumps(case), encoding="utf-8")
    run = subprocess.run([sys.executable, ROOT / "doc/evaluations/w8a8_expert_replay.py", source, result],
                         env={**os.environ, "PYTHONPATH": str(ROOT / "engine")}, capture_output=True, text=True)
    if expert_id == 1:
        assert run.returncode != 0
        assert "worker step 1: ValueError: active route contains an unknown expert" in run.stderr
        assert not result.exists()
        return
    assert run.returncode == 0, run.stderr
    observed = json.loads(result.read_bytes())
    assert observed["worker"] == {"epoch": 1, "phase": "decode", "solution": "reference.w8a8_experts",
                                  "sampled_tokens": [1, 0]}
    assert observed["tokens_per_expert"] == [1]
    assert observed["outputs"][0] == pytest.approx([-0.73105858, 0.73105858])
    assert observed["outputs"][1] == [0.0, 0.0]
