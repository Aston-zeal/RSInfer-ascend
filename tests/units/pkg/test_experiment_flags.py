"""Controller-side barrier checks for exclusive W8A8 experiments."""
import importlib.util
from pathlib import Path

import pytest

src = Path(__file__).resolve().parents[3] / "doc/evaluations/experiment_flags.py"
spec = importlib.util.spec_from_file_location("experiment_flags", src)
assert spec and spec.loader
flags = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flags)


def test_exclusive_markers(tmp_path: Path):
    assert flags.desired_mode(tmp_path) == "baseline"
    (tmp_path / "jump_moe.enabled").touch()
    assert flags.desired_mode(tmp_path) == "skip_routed"
    (tmp_path / "p71.enabled").touch()
    with pytest.raises(ValueError, match="conflicting"):
        flags.desired_mode(tmp_path)
    (tmp_path / "jump_moe.enabled").unlink()
    assert flags.desired_mode(tmp_path) == "p71"


@pytest.mark.parametrize("restart", [False, True])
def test_missing_rank_ack_or_restart_plan_never_ready(restart: bool):
    applied = []
    def control(*args: str):
        if args[0] == "introspect":
            return {"procs": [{"proc": {"host": "local", "role": "worker", "index": i},
                               "config": {flags.KEY: "p71" if applied and i == 0 else "baseline"}}
                              for i in range(2)]}
        if "--dry-run" in args:
            return {"status": "planned", "restart_engine": restart}
        applied.append(True)
        return {"status": "committed"}
    with pytest.raises(ValueError, match="restart|confirmation mismatch"):
        flags.reconcile("p71", control)
    assert bool(applied) != restart
