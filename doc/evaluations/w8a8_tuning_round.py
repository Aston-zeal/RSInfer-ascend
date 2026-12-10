"""Offline W8A8 tuning round using upstream msAgent and CANNBot skill scripts."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

from ascend_knowledge import INDEX, search
from w8a8_expert_replay import ENGINE, HERE, UNITS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def run(argv, pythonpath=None):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    if pythonpath:
        env["PYTHONPATH"] = str(pythonpath.resolve())
    return subprocess.check_output(argv, env=env)


def project_counters(profile, path):
    # One row per rank. Ratios of medians are activity proxies, not per-core pipe counters.
    metrics = {"aic_mte2_ratio": "aic_mte2_time(us)", "aic_scalar_ratio": "aic_scalar_time(us)",
               "aiv_vec_ratio": "aiv_vec_time(us)", "aiv_mte3_ratio": "aiv_mte3_time(us)",
               "aiv_mte2_ratio": "aiv_mte2_time(us)", "aiv_scalar_ratio": "aiv_scalar_time(us)",
               "aic_cube_ratio": "aic_mac_time(us)"}
    ranks = json.loads(profile.read_bytes())
    if not ranks:
        raise ValueError("empty counters")
    durations = []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", *metrics])
        writer.writeheader()
        for rank, data in sorted(ranks.items()):
            counters = data["counters"]
            duration = counters["Task Duration(us)"]["median"]
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("invalid task duration")
            durations.append(duration)
            ratios = {k: counters[v]["median"] / duration for k, v in metrics.items()}
            if not all(0 <= x <= 1 for x in ratios.values()):
                raise ValueError("invalid pipeline proxy")
            writer.writerow({"rank": rank, **ratios})
    return statistics.median(durations)


def generate_candidate(units):
    # Apply P71's shared-input hypothesis to the CPU reference, where both projections
    # consume the same A tile. Device IBShare requires its own AscendC implementation.
    shutil.copytree(UNITS, units, ignore=shutil.ignore_patterns("__pycache__"))
    unit = units / "kernels/w8a8/unit.py"
    src = unit.read_text(encoding="utf-8")
    anchor = '        values, steps = tokens[rows], scales[rows, None]'
    if src.count(anchor) != 1 or src.count('def routed_experts(') != 1:
        raise ValueError("reference source changed; review candidate transformation")
    start = src.index('@torch.inference_mode()\ndef routed_experts')
    end = src.index('\ndef offloaded_experts', start)
    body = src[start:end].replace("def routed_experts(", "def shared_input_experts(")
    body = body.replace(anchor, anchor.replace("tokens[rows]", "tokens[rows].int()"))
    register = '        if config["w8a8.offload_gemm"] and mode in ("auto", "baseline"):'
    if src.count(register) != 1:
        raise ValueError("unknown registration layout")
    added = ('        register(Implementation(Solution("replay.shared_input", name, '
             '__name__ + ":shared_input_experts", requires=["cpu"]), shared_input_experts))\n')
    unit.write_text((src[:end] + body + src[end:]).replace(register, added + register), encoding="utf-8")
    return unit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("counters", "msagent", "cannbot", "infer-src", "infer-python", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    a = parser.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    analyzer = a.msagent / "skills/operator/ops-performance-tuning/scripts/bound_analyzer.py"
    router = a.cannbot / "community/ops/ascendc-evolution-world-model/scripts/bottleneck_to_sources.py"
    proxy = out / "rank_activity_proxies.csv"
    duration = project_counters(a.counters, proxy)
    analysis = out / "msagent.json"
    run([sys.executable, analyzer, "--csv", proxy, "--output", analysis])
    screening = json.loads(analysis.read_bytes())
    means = {k: v for k, v in screening["categories_mean"].items() if k != "FIXP"}
    report = {"scope": "CloudMoeFusion W8A8, rank median time ratios; no per-core occupancy evidence",
              "counters_sha256": digest(a.counters), "msagent_script_sha256": digest(analyzer),
              "cannbot_script_sha256": digest(router), "median_rank_duration_us": duration,
              "activity_proxy_pct": means, "unmeasured": ["FIXP", "block occupancy", "critical path stalls"],
              "msagent_screen": screening["bound"], "baseline_promoted": False}
    report["knowledge_index_sha256"] = digest(INDEX)
    report["knowledge"] = search("profiling")
    if max(means, key=means.get) != "MTE2":
        save(out / "result.json", dict(report, status="no_matching_candidate"))
        return
    strategies = out / "cannbot.json"
    labels = ["mte2_stall"]
    if screening["bound"].startswith("LATENCY/SYNC"):
        labels.append("no_overlap")
    report["routing_hypotheses"] = labels
    report["knowledge"] = search(" ".join(["profiling", "gmm", *labels]))
    run([sys.executable, router, "--labels", *labels, "--strict", "--output", strategies])
    card = "ascendc-evolution-strategies#card/P71_matmul_ibshare_l1"
    if card not in json.loads(strategies.read_bytes())["candidate_source_keys"]:
        raise ValueError("shared-matrix strategy unavailable")
    units = out / "candidate_units"
    source = generate_candidate(units)
    report.update(strategy=card, candidate_sha256=digest(source),
                  reference_sha256=digest(UNITS / "kernels/w8a8/unit.py"), cases={})
    for case in ("balanced", "skewed"):
        cli = [a.infer_python, "-m", "inferrsi", "benchmarks", "run", "moe-w8a8-reference", "--case", case]
        fixture = out / (case + ".json")
        fixture.write_bytes(run([*cli, "--emit-input"], a.infer_src))
        for label, root, solution in (("baseline", UNITS, "reference.w8a8_experts"),
                                      ("candidate", units, "replay.shared_input")):
            result = out / f"{case}.{label}.json"
            run([sys.executable, HERE / "w8a8_expert_replay.py", fixture, result,
                 "--units-root", root, "--expect-solution", solution], ENGINE)
            check = json.loads(run([*cli, "--check-output", result], a.infer_src))
            if check.get("passed") is not True:
                raise RuntimeError(f"{case} {label} failed numerical validation")
            report["cases"][case + "." + label] = check
    save(out / "result.json", dict(report, status="cpu_numerics_passed", device_performance=None))


if __name__ == "__main__":
    main()
