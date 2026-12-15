"""Small slot store for Qwen4Exp's PLE convolution and ngram context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class Binding:
    generation: int
    tensors: Mapping[str, Any]

    def buffers(self) -> Mapping[str, Any]:
        return self.tensors


class PleSlots:
    def __init__(self, platform: Any, holder: Any) -> None:
        self.platform, self.holder = platform, holder
        self.kind = "qwen4exp.ple"
        self.layers: dict[int, dict[str, Any]] = {}
        self.buffers: list[Any] = []
        self.generation = 0
        self.count = 0

    def declare(self, decls: Sequence[Any]) -> None:
        selected = [d for d in decls if d.kind == self.kind]
        if not selected:
            raise ValueError("PLE slot store received no PLE state declaration")
        if self.layers:
            raise ValueError("PLE slot declarations may only be installed once")
        self.count = self.holder.items(self.kind)
        if self.count < 1:
            raise ValueError("PLE slot pool has no usable slots")
        for decl in selected:
            tensors = {}
            for name, (shape, dtype) in decl.tensors.items():
                buf = self.platform.alloc(0, 0, shape=(self.count + 1, *shape), dtype=dtype)
                self.buffers.append(buf)
                tensors[name] = self.platform.tensor(buf)
            self.layers[decl.layer] = tensors
        self.generation += 1

    def bind(self, layer: int) -> Binding:
        return Binding(self.generation, self.layers[layer])

    def capacity(self) -> int:
        return self.count

    def scratch(self) -> Sequence[int]:
        return ()

    def copy(self, src: Sequence[int], dst: Sequence[int]) -> None:
        for tensors in self.layers.values():
            for tensor in tensors.values():
                for source, target in zip(src, dst, strict=True):
                    tensor[target + 1].copy_(tensor[source + 1])

    def clear(self, items: Sequence[int]) -> None:
        for tensors in self.layers.values():
            for tensor in tensors.values():
                for item in items:
                    tensor[item + 1].zero_()

    def invalidate(self) -> None:
        self.generation += 1
        for tensors in self.layers.values():
            for tensor in tensors.values():
                tensor.zero_()

    def free(self) -> None:
        self.generation += 1
        for buf in self.buffers:
            self.platform.free(buf)
        self.buffers.clear()
        self.layers.clear()
        self.count = 0
