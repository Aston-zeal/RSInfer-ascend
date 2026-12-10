"""Local contracts for the Ascend worker path. No hardware required."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from executors.pytorch.unit import Mark

from core.common.ids import HostId, Identity, ProcId
from core.nodeagent.agent import child_env
from core.supervisor.protocol import ProcSpec
from deploy.rsinfer import rank_gpus, worker_platform
from unit.runtime import ProcessPlan
from unit.runtime.host import make_platform
from worker.comm.unit import join


def test_worker_placement_and_factory() -> None:
    args = argparse.Namespace(device="npu", gpus="4,5", gpu=None, ranks=2, cuda_graph="auto")
    proc = ProcId(HostId("local"), "worker", 1)
    identity = Identity("test")
    spec = ProcSpec(proc, identity, ProcessPlan(proc, identity, []), "", "",
                    gpus=[rank_gpus(args)[1]], platform=worker_platform(args))
    assert child_env({"ASCEND_RT_VISIBLE_DEVICES": "4,5"}, spec, Path("."))["ASCEND_RT_VISIBLE_DEVICES"] == "5"
    npu = Mock()
    npu.device_count.return_value = 1
    npu.get_device_name.return_value = "test NPU"
    npu.mem_get_info.return_value = (32, 64)
    with patch("platforms.ascend_eager.import_module", return_value=SimpleNamespace(npu=npu, __version__="test")):
        platform = make_platform(spec)
    assert platform.devices()[0].capabilities == ["npu"]
    assert platform.devices()[0].total_bytes == 64
    assert platform.info().name == "ascend_eager"


def test_hccl_group_uses_device_for_warmup() -> None:
    with patch("worker.comm.unit.dist") as dist, patch("worker.comm.unit.torch.zeros") as zeros:
        dist.is_initialized.return_value = False
        group = join(2, 1, "file:///example", "hccl", 30)
        dist.new_group.assert_called_once_with([0, 1], backend="hccl")
        zeros.assert_called_once_with(1, device="npu")
        dist.all_reduce.assert_called_once_with(zeros.return_value, group=group.device_group)

def test_npu_step_timing_uses_stream_events() -> None:
    device = Mock(type="npu")
    backend = Mock()
    start, end = Mock(), Mock()
    backend.Event.side_effect = [start, end]
    end.query.side_effect = [False, True]
    start.elapsed_time.return_value = 1.25
    with patch("torch.get_device_module", return_value=backend):
        first, last = Mark(device), Mark(device)
    assert backend.Event.call_count == 2
    backend.Event.assert_called_with(enable_timing=True)
    backend.current_stream.assert_called_with(device)
    end.record.assert_called_once_with(backend.current_stream.return_value)
    assert not last.passed()
    last.wait()
    end.synchronize.assert_called_once_with()
    assert last.passed() and first.us_until(last) == 1250.0
