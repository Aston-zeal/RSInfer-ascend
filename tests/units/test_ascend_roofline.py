import csv
import json
from pathlib import Path

import pytest

from deploy import roofline
from deploy.rsinfer import main


def test_csv_directory_preserves_device_and_stream(tmp_path: Path) -> None:
    for rank in ("0", "1"):
        directory = tmp_path / rank
        directory.mkdir()
        with (directory / "op_summary.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["OP Type", "Op Name", "Input Shapes", "Input Data Types", "Task Duration(us)", "Stream ID"])
            for duration in (10, 20):
                writer.writerow(["MatMulV2", "</script>", "8,640;40,160,16,16", "DT_BF16;DT_BF16", duration, 3])
    data = roofline.build(tmp_path, None, None)
    a, b = data["rows"]
    assert a["source"] != b["source"]
    assert a["floor"] == pytest.approx(2*(8*640 + 640*2560 + 8*2560)/1.6e6)
    assert a["mean_us"] == 15 and a["n"] == 2 and a["limit"] == "仅 HBM"
    output = tmp_path / "report.html"
    assert main(["roofline", str(tmp_path), "--out", str(output)]) == 0
    assert r"\u003c/script>" in output.read_text(encoding="utf-8")


def test_counter_compute_limit_and_missing_evidence(tmp_path: Path) -> None:
    source = tmp_path / "profile.json"
    hardware = tmp_path / "hw.json"
    hardware.write_text(json.dumps({"name": "test", "hbm_tb_s": 2, "peak_tops": {"int8": 10}}))
    source.write_text(json.dumps({"groups": [
        {"op": "expert", "ops": 8e7, "hbm_bytes": 100, "compute_dtype": "INT8", "mean_us": 12},
        {"op": "collective", "mean_us": 7}]}))
    known, missing = roofline.build(source, hardware, None)["rows"]
    assert known["floor"] == 8 and known["speed"] == 1.5
    assert "floor" not in missing


def test_replay_uses_maximum_of_rank_bounds(tmp_path: Path) -> None:
    case = {"layer": 3, "rows": 4}
    (tmp_path/"route-balance.json").write_text(json.dumps([
        {**case, "original": {"routed_tokens": [10, 12], "active_experts": [4, 1]}}]))
    (tmp_path/"comparison.json").write_text(json.dumps({"cases": [
        {**case, "slowest_rank_median_us": {"base": 9}}]}))
    group = {"op": "CloudMoeFusion", "input_shapes": "4,16;4,16,32;4,16,16", "input_types": "BF16;INT8;INT8"}
    row, = roofline.replay_rows(tmp_path, [group], {"hbm_tb_s": 1, "peak_tops": {"INT8": 1000}})
    assert row["floor"] == pytest.approx(4*(16*32+16*16)/1e6)
    assert row["mean_us"] == 9 and "achieved" not in row
