"""Serializable multimodal inputs shared by frontend, scheduler and worker records.

Pixels stay as typed bytes on the wire. Torch tensors are created only at the model boundary,
after the shape, grid, placeholder offset and byte count have all been validated.
"""

from __future__ import annotations

import msgspec
from types import MappingProxyType

MAX_VISION_IMAGES = 64
MAX_VISION_IMAGE_BYTES = 512 * 1024 * 1024
DTYPE_BYTES = MappingProxyType({"bf16": 2, "f32": 4})


class VisionImage(msgspec.Struct, frozen=True):
    start: int
    """Zero-based start of this image's merged placeholder span in the original prompt."""
    grid: tuple[int, int, int]
    """Processor-provided temporal/height/width patch grid."""
    shape: tuple[int, ...]
    """This image's flattened patch matrix shape, normally [patches, features]."""
    dtype: str
    """Serialized scalar dtype: bf16 or f32."""
    data: bytes

    def __post_init__(self) -> None:
        if self.start < 0 or len(self.grid) != 3 or any(int(v) < 1 for v in self.grid):
            raise ValueError("invalid vision placeholder start or patch grid")
        if len(self.shape) != 2 or any(int(v) < 1 for v in self.shape):
            raise ValueError("vision pixels must be a nonempty [patches, features] matrix")
        if self.grid[0] * self.grid[1] * self.grid[2] != self.shape[0]:
            raise ValueError("vision patch count differs from processor grid")
        if self.dtype not in DTYPE_BYTES:
            raise ValueError("unsupported vision pixel dtype")
        expected = self.shape[0] * self.shape[1] * DTYPE_BYTES[self.dtype]
        if expected != len(self.data) or expected > MAX_VISION_IMAGE_BYTES:
            raise ValueError("vision byte count differs from shape/dtype or exceeds the limit")


class VisionRequest(msgspec.Struct, frozen=True):
    row: int
    request: int
    images: list[VisionImage]

    def __post_init__(self) -> None:
        if self.row < 0 or self.request < 0 or not 1 <= len(self.images) <= MAX_VISION_IMAGES:
            raise ValueError("invalid multimodal row, request or image count")
        if sum(len(image.data) for image in self.images) > MAX_VISION_IMAGE_BYTES:
            raise ValueError("vision payload exceeds the request byte limit")
