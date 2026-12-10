"""Offline Ascend operator roofline analysis. Rates and timings are per die."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def positive(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"expected a positive finite number, got {value!r}")
    return number


def profile_rows(path: Path) -> list[dict[str, Any]]:
    if path.is_file() and path.suffix.lower() == ".json":
        groups = json.loads(path.read_text(encoding="utf-8-sig"))["groups"]
        return [dict(group, source=path.name) for group in groups]
    files = sorted(path.rglob("op_summary*.csv")) if path.is_dir() else [path]
    rows: list[dict[str, Any]] = []
    for file in files:
        buckets: dict[tuple[str, ...], list[float]] = {}
        with file.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for record in reader:
                key = tuple((record.get(col) or "").strip() for col in (
                    "OP Type", "Op Name", "Input Shapes", "Input Data Types",
                    "Output Shapes", "Output Data Types", "Stream ID", "Device_id"))
                duration = positive(record.get("Task Duration(us)") or record["Task Duration(μs)"])
                buckets.setdefault(key, []).append(duration)
        for (op, name, shapes, types, outs, out_types, stream, device), samples in buckets.items():
            rows.append(dict(op=op or name, name=name, input_shapes=shapes, input_types=types,
                             output_shapes=outs, output_types=out_types, stream=stream, device=device,
                             n=len(samples), mean_us=sum(samples)/len(samples), total_us=sum(samples),
                             source=str(file.relative_to(path)) if path.is_dir() else file.name))
    return rows


def shapes(value: str) -> list[list[int]]:
    return [[int(dim) for dim in tensor.strip().strip("[]()").split(",") if dim.strip()]
            for tensor in value.strip().strip('"').split(";")]


def matmul(row: dict[str, Any]) -> tuple[int, int, str] | None:
    if row["op"] not in ("MatMul", "MatMulV2"):
        return None
    types = str(row.get("input_types", "")).upper().replace("DT_", "").split(";")
    if len(types) != 2 or types[0] != types[1] or types[0] not in ("BF16", "BFLOAT16", "FLOAT16", "FP16"):
        return None
    try:
        activation, weight = shapes(row["input_shapes"])
        m, k = activation
        if min([m, k, *weight]) <= 0:
            return None
        if len(weight) == 2 and k in weight:
            n = math.prod(weight) // k
        elif len(weight) == 4 and weight[2:] == [16, 16] and weight[0]*16 == k:
            n = weight[1]*16
        else:
            return None
        if row.get("output_shapes") and shapes(row["output_shapes"]) != [[m, n]]:
            return None
    except (ValueError, KeyError):
        return None
    out_type = str(row.get("output_types") or types[0]).upper().removeprefix("DT_")
    width = {"BF16": 2, "BFLOAT16": 2, "FLOAT16": 2, "FP16": 2, "FLOAT": 4, "FLOAT32": 4}.get(out_type)
    if width is None:
        return None
    return 2*m*k*n, 2*(m*k+k*n) + width*m*n, "BF16" if types[0] in ("BF16", "BFLOAT16") else "FP16"


def bound(row: dict[str, Any], ops: float, traffic: float, dtype: str, hw: dict[str, Any]) -> None:
    memory = traffic / (hw["hbm_tb_s"] * 1e6)
    peak = hw["peak_tops"].get(dtype)
    compute = ops / (peak * 1e6) if peak else 0
    floor = max(memory, compute)
    row.update(floor=floor, speed=row["mean_us"]/floor, intensity=ops/traffic,
               achieved=ops/(row["mean_us"]*1e6), dtype=dtype,
               limit=("仅 HBM" if peak is None else "HBM" if memory >= compute else "计算"))


def replay_rows(directory: Path, groups: list[dict[str, Any]], hw: dict[str, Any]) -> list[dict[str, Any]]:
    layouts = {str(g["input_shapes"]) for g in groups if g["op"] == "CloudMoeFusion"
               and str(g.get("input_types", "")).split(";")[1:3] == ["INT8", "INT8"]}
    weights = {tuple(tuple(s) for s in shapes(layout)[1:3]) for layout in layouts}
    if len(weights) != 1:
        raise ValueError("MoE replay needs one unambiguous pair of INT8 expert weight shapes")
    gate, down = weights.pop()
    experts, k, gate_n = gate
    if len(down) != 3 or down != (experts, gate_n//2, k) or gate_n % 2:
        raise ValueError("incompatible gate/up and down weights")
    params = k*gate_n + down[1]*down[2]
    routes = {(r["layer"], r["rows"]): r["original"] for r in
              json.loads((directory/"route-balance.json").read_text(encoding="utf-8-sig"))}
    result: list[dict[str, Any]] = []
    cases = json.loads((directory/"comparison.json").read_text(encoding="utf-8-sig"))["cases"]
    for case in cases:
        key = case["layer"], case["rows"]
        route = routes[key]
        measured = positive(case["slowest_rank_median_us"]["base"])
        ranks: list[dict[str, Any]] = []
        for rank, (tokens, active) in enumerate(zip(route["routed_tokens"], route["active_experts"], strict=True)):
            if active == tokens == 0:
                continue
            if not 0 < active <= min(tokens, experts):
                raise ValueError("invalid routed expert count")
            row = dict(op="CloudMoeFusion · replay", mean_us=measured, stream=f"rank {rank} 下界",
                       input_shapes=f"L{key[0]} · {key[1]} rows", source="slowest-rank median",
                       note="逐 rank 计算专家权重冷读与两次 GEMM 的下界，取最大值。耗时为最慢 rank 基线中位数。")
            bound(row, 2*tokens*params, active*params, "INT8", hw)
            # Measurement and maximum floor may refer to different ranks.
            row.pop("achieved")
            row.pop("intensity")
            ranks.append(row)
        result.append(max(ranks, key=lambda r: r["floor"]))
    return result


def build(profile: Path, hardware: Path | None, replay: Path | None) -> dict[str, Any]:
    hw: dict[str, Any] = (json.loads(hardware.read_text(encoding="utf-8-sig")) if hardware else
          dict(name="A3 单 die · 情景假设", hbm_tb_s=1.6, peak_tops={"INT8": 560}))
    hw["hbm_tb_s"] = positive(hw["hbm_tb_s"])
    hw["peak_tops"] = {k.upper(): positive(v) for k, v in hw["peak_tops"].items()}
    groups = profile_rows(profile)
    if not groups:
        raise ValueError("no operator samples found")
    for row in groups:
        row["mean_us"] = positive(row["mean_us"])
        work = matmul(row)
        if all(row.get(key) is not None for key in ("ops", "hbm_bytes", "compute_dtype")):
            ops, traffic = positive(row["ops"]), positive(row["hbm_bytes"])
            bound(row, ops, traffic, str(row["compute_dtype"]).upper(), hw)
            row["note"] = "使用输入提供的每次调用有效运算数与 HBM 字节数。"
        elif work:
            bound(row, *work, hw)
            row["note"] = "冷读两个输入，写一次输出。缺少输出类型时沿用激活精度。"
    if replay:
        groups.extend(replay_rows(replay, groups, hw))
    return dict(hardware=hw, source=profile.name, rows=groups)


def options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("profile", type=Path, help="msprof op_summary CSV, export directory or grouped JSON")
    parser.add_argument("--hardware", type=Path, help="per-die bandwidth and compute ceilings (JSON)")
    parser.add_argument("--moe-replay", type=Path, help="matching route-balance.json and comparison.json directory")
    parser.add_argument("--out", type=Path, default=Path("roofline.html"))


def run(args: argparse.Namespace) -> int:
    try:
        if args.out.suffix.lower() not in (".htm", ".html"):
            raise ValueError("output must be an HTML file")
        data = build(args.profile, args.hardware, args.moe_replay)
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
        template = Path(__file__).with_name("roofline.html").read_text(encoding="utf-8-sig")
        args.out.write_text(template.replace("__REPORT_DATA__", payload), encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise SystemExit(f"roofline: {exc}") from exc
    print(f"{args.out} ({len(data['rows'])} operator groups)")
    return 0
