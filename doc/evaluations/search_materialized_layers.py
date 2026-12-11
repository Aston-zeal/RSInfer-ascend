"""Run the native layer candidate search over causal prefixes of materialized layer inputs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "workspace", "captures", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--runner",
        type=Path,
        default=Path(__file__).with_name("checkpoint_first_decode.py"),
    )
    parser.add_argument("--lengths", nargs="+", type=int, default=[9, 17])
    parser.add_argument(
        "--layers", nargs="+", type=int, help="screen only these zero-based layers"
    )
    args = parser.parse_args()
    if len(set(args.lengths)) < 2 or min(args.lengths) < 1:
        parser.error("require at least two distinct positive prefix lengths")
    config = json.loads((args.checkpoint / "config.json").read_text())["text_config"]
    args.output.mkdir(parents=True, exist_ok=True)

    def verify(decision):
        layer = decision["layer"]
        candidate = decision["candidate"]
        report = args.output / f"tail-{layer}.json"
        if candidate == decision["baseline"]:
            return
        source = args.captures / f"long-residual-{layer - 1}.pt"
        tokens = torch.load(source, map_location="cpu", weights_only=True)["tokens"]
        if len(tokens) < 700:
            return
        subprocess.run(
            [
                sys.executable,
                str(args.runner),
                str(args.checkpoint),
                str(report),
                "--workspace",
                str(args.workspace),
                "--layer",
                str(layer),
                "--inputs",
                str(source),
                "--moe",
                "--search",
                "--verify-candidate",
                candidate,
                "--tokens",
                *map(str, tokens),
            ],
            check=True,
        )
        print(report.read_text(), flush=True)

    for layer, kind in enumerate(config["layer_types"]):
        if args.layers is not None and layer not in args.layers:
            continue
        source = args.captures / f"long-residual-{layer - 1}.pt"
        if not source.exists() or kind != "linear_attention":
            continue
        previous = torch.load(source, map_location="cpu", weights_only=True)
        if previous["layer"] != layer - 1 or max(args.lengths) > len(
            previous["tokens"]
        ):
            raise ValueError(f"invalid input for layer {layer}")
        trials = []
        for n in args.lengths:
            case = args.output / f"prefix-{layer}-{n}.pt"
            tokens = previous["tokens"][:n]
            torch.save(
                dict(
                    layer=layer - 1,
                    tokens=tokens,
                    output=previous["output"][:n].clone(),
                ),
                case,
            )
            report = args.output / f"search-{layer}-{n}.json"
            subprocess.run(
                [
                    sys.executable,
                    str(args.runner),
                    str(args.checkpoint),
                    str(report),
                    "--workspace",
                    str(args.workspace),
                    "--layer",
                    str(layer),
                    "--inputs",
                    str(case),
                    "--moe",
                    "--search",
                    "--tokens",
                    *map(str, tokens),
                ],
                check=True,
            )
            trials.append(json.loads(report.read_text()))
        # Compare against the exact grouped-expert path used for materialization.
        baseline = "reference"
        candidates = {
            name
            for name in trials[0]["median_ms"]
            if all(
                name in t["errors"]
                and all(row["mismatches"] == 0 for row in t["errors"][name])
                and t["median_ms"][name] < t["median_ms"][baseline]
                for t in trials
            )
        }
        if any(any(row["mismatches"] for row in t["errors"][baseline]) for t in trials):
            raise RuntimeError("materialization baseline differs from layer reference")
        winner = min(
            sorted(candidates),
            key=lambda name: sum(
                t["median_ms"][name] / t["median_ms"][baseline] for t in trials
            ),
            default=baseline,
        )
        decision = dict(
            layer=layer,
            baseline=baseline,
            candidate=winner,
            phase="prefix_screen",
            lengths=args.lengths,
            ratios=[t["median_ms"][winner] / t["median_ms"][baseline] for t in trials],
        )
        (args.output / f"decision-{layer}.json").write_text(
            json.dumps(decision, indent=2) + "\n"
        )
        print(json.dumps(decision), flush=True)
        verify(decision)


if __name__ == "__main__":
    main()
