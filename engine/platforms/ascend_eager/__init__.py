"""Ascend eager tensor storage and streams for a worker's visible logical NPUs."""

from importlib import import_module

import torch

from platforms.base import DeviceInfo, PlatformInfo
from platforms.torch_eager import TorchEagerPlatform, TorchStream


class AscendEagerPlatform(TorchEagerPlatform):
    def __init__(self) -> None:
        self.extension = import_module("torch_npu")
        self.npu = self.extension.npu
        if not self.npu.is_available() or not self.npu.device_count():
            raise RuntimeError("ascend_eager requires a visible Ascend NPU")
        super().__init__()

    def _probe(self) -> list[DeviceInfo]:
        return [DeviceInfo(i, self.npu.get_device_name(i), self.npu.mem_get_info(i)[1], ["npu"])
                for i in range(self.npu.device_count())]

    def _device(self, device: int) -> torch.device:
        if not 0 <= device < len(self._devices):
            raise ValueError(f"no visible NPU {device}")
        return torch.device("npu", device)

    def stream(self, device: int) -> TorchStream:
        return TorchStream(device, self.npu.current_stream(self._device(device)))

    def synchronize(self, device: int) -> None:
        self.npu.synchronize(self._device(device))

    def info(self) -> PlatformInfo:
        return PlatformInfo("ascend_eager", {"torch": torch.__version__,
                                            "torch_npu": self.extension.__version__, "device": "npu"})
