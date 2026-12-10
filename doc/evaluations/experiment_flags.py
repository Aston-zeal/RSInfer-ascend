"""Translate exclusive experiment markers into coordinated RSInfer config updates."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

KEY = "w8a8.p71_mode"
FLAGS = {"planned.enabled": "planned", "gmm.enabled": "gmm", "grouped.enabled": "grouped", "packed.enabled": "packed", "p71.enabled": "p71", "jump_moe.enabled": "skip_routed"}


def desired_mode(directory):
    selected = [mode for name, mode in FLAGS.items() if (directory / name).is_file()]
    if len(selected) > 1:
        raise ValueError("conflicting experiment markers; keep at most one enabled")
    return selected[0] if selected else "baseline"


def reconcile(mode, control, wait_empty=None):
    def workers():
        procs = control("introspect")["procs"]
        states = {f"{p['proc']['host']}/worker/{p['proc']['index']}": p["config"].get(KEY)
                  for p in procs if p["proc"]["role"] == "worker"}
        if not states or None in states.values():
            raise ValueError("expected installed W8A8 units on every worker")
        return states

    before = workers()
    receipt = {}
    if any(value != mode for value in before.values()):
        args = ("apply", "--config", json.dumps({KEY: mode}), "--intent", "file switch " + mode)
        if wait_empty is not None:
            args += ("--wait-empty", str(wait_empty))
        plan = control(*args, "--dry-run")
        if (plan["status"] != "planned" or any(plan.get(k) for k in ("restart_engine", "spawn", "stop"))
                or any(p.get("restart") for p in plan.get("processes", {}).values())):
            raise ValueError("switch requires a topology change or restart")
        receipt = control(*args)
        if receipt["status"] != "committed" or receipt.get("restarted"):
            raise ValueError(f"switch did not commit in place: {receipt}")
    after = workers()
    if before.keys() != after.keys() or any(value != mode for value in after.values()):
        raise ValueError(f"worker confirmation mismatch: {after}")
    return {"mode": mode, "workers": after, "change_id": receipt.get("change_id")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--flags", required=True, type=Path)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--wait-empty", type=float, metavar="SECONDS",
                        help="Wait for admitted requests before switching; new requests may receive HTTP 503")
    args = parser.parse_args()
    if args.wait_empty is not None and (not math.isfinite(args.wait_empty) or args.wait_empty <= 0):
        parser.error("--wait-empty requires a finite positive number of seconds")
    args.flags.mkdir(parents=True, exist_ok=True)
    cli = Path(__file__).resolve().parents[2] / "deploy/rsinfer.py"

    def control(*parts):
        run = subprocess.run([sys.executable, str(cli), "control", *parts, "--run", str(args.run)],
                             capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(run.stdout or run.stderr)
        return json.loads(run.stdout)

    previous = None
    status = args.flags / "status.json"
    def publish(state, **fields):
        value = {"state": state, "time": time.time(), **fields}
        tmp = status.with_suffix(".tmp")
        tmp.write_text(json.dumps(value) + "\n", encoding="utf-8")
        tmp.replace(status)

    while True:
        try:
            mode = desired_mode(args.flags)
            if mode != previous:
                publish("applying", mode=mode)
                publish("ready", **reconcile(mode, control, args.wait_empty))
                previous = mode
        except ValueError as exc:
            publish("error", message=str(exc))
            previous = None
            if args.once:
                raise
        except Exception as exc:
            publish("error", message=str(exc))
            raise
        if args.once:
            return
        time.sleep(0.25)


if __name__ == "__main__":
    main()
