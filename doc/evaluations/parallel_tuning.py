"""Select independent tuning tasks for a single coordinating agent to dispatch."""

import argparse
from graphlib import TopologicalSorter
import json
from pathlib import Path


def dispatch_plan(tasks, slots):
    if slots < 1:
        raise ValueError("agent capacity must be positive")
    by_id = {task["id"]: task for task in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("task IDs must be unique")
    graph = {}
    busy = {}
    active = []
    for task in tasks:
        name = task["id"]
        deps = set(task.get("after", []))
        if deps - by_id.keys():
            raise ValueError(f"{name} has unknown dependencies")
        graph[name] = deps
        status = task["state"]
        if status not in {"ready", "running", "done", "failed"}:
            raise ValueError(f"{name} has unknown state {status}")
        if status == "running":
            active.append(name)
            for resource in set(task.get("exclusive", [])):
                if resource in busy:
                    raise ValueError(
                        f"{name} and {busy[resource]} both hold {resource}"
                    )
                busy[resource] = name
    tuple(TopologicalSorter(graph).static_order())
    done = {name for name, task in by_id.items() if task["state"] == "done"}
    launch, waiting = [], {}
    for task in tasks:
        name = task["id"]
        if task["state"] != "ready":
            continue
        if missing := sorted(graph[name] - done):
            waiting[name] = {"after": missing}
        elif conflicts := sorted(set(task.get("exclusive", [])) & busy.keys()):
            waiting[name] = {"exclusive": conflicts}
        elif len(active) + len(launch) >= slots:
            waiting[name] = {"capacity": slots}
        else:
            launch.append(task)
            busy.update(dict.fromkeys(task.get("exclusive", []), name))
    return {"running": active, "launch": launch, "waiting": waiting}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--slots",
        type=int,
        required=True,
        help="available child agent slots including active children",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            dispatch_plan(json.loads(args.manifest.read_bytes()), args.slots),
            ensure_ascii=False,
            indent=2,
        )
    )
