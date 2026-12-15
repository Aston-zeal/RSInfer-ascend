"""Information-density adaptive resize before the HF image processor.

Matches the patch_mm_opt IDAR preview and retention policy. Enable on the HTTP
process with IDAR_ENABLED=1 and set IDAR_MIN_RATIO=0.3 for the reference policy.
"""
from __future__ import annotations

import math
import os

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Features = NDArray[np.float32] | NDArray[np.float64]

try:
    import cv2  # pyright: ignore[reportMissingImports]
except ImportError:
    cv2 = None


def _sample(image: Image.Image, width: int, height: int) -> Image.Image:
    if cv2 is None:
        return image.resize((width, height))
    return Image.fromarray(cv2.resize(np.asarray(image), (width, height), interpolation=cv2.INTER_LINEAR))


def _features(image: Image.Image, preview: int, patch: int) -> Features:
    if max(image.size) > preview:
        scale = preview / max(image.size)
        image = _sample(image, max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    cols, rows = max(1, image.width // patch), max(1, image.height // patch)
    pixels = np.asarray(_sample(image, cols * patch, rows * patch), dtype=np.float32)
    grid = pixels.reshape(rows, patch, cols, patch, 3)
    area = float(patch ** 2)
    mean = grid.sum(axis=1).sum(axis=2) / area
    second = (grid * grid).sum(axis=1).sum(axis=2) / area
    std = np.sqrt(np.maximum(second - mean * mean, 0.0))
    gray = grid.mean(axis=-1)
    dx = np.abs(np.diff(gray, axis=3)).sum(axis=(1, 3)) / area
    dy = np.abs(np.diff(gray, axis=1)).sum(axis=(1, 3)) / area
    values = np.concatenate((mean, std * 16, (dx + dy)[..., None]), axis=-1).reshape(-1, 7)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.where(norms == 0, 1.0, norms)


def _density(values: Features) -> float:
    if len(values) <= 1:
        return 1.0
    if len(values) > 1024:
        values = values[np.linspace(0, len(values) - 1, 1024).astype(int)]
    similarity = values @ values.T
    pairs = len(values) * (len(values) - 1)
    return float(np.clip(1 - float(similarity.sum() - np.trace(similarity)) / pairs, 0, 1))


def resize(image: Image.Image) -> Image.Image:
    """Resize an RGB image once, retaining a content-dependent fraction of its area."""
    patch = int(os.getenv("IDAR_PATCH", "28"))
    preview = int(os.getenv("IDAR_PREVIEW", "224"))
    alpha = float(os.getenv("IDAR_ALPHA", "0.6"))
    gamma = float(os.getenv("IDAR_GAMMA", "1.5"))
    tail = float(os.getenv("IDAR_TAIL", "0.10"))
    low = float(os.getenv("IDAR_MIN_RATIO", "0.1"))
    high = float(os.getenv("IDAR_MAX_RATIO", "1"))
    if not (1 <= patch <= 1024 and 1 <= preview <= 1024 and 0 < low <= high <= 1
            and 0 < tail <= 1 and 0 <= alpha <= 1 and math.isfinite(gamma) and gamma >= 0):
        raise ValueError("invalid IDAR resize configuration")
    values = _features(image, preview, patch)
    center = values.mean(axis=0)
    center = center / (np.linalg.norm(center) or 1.0)
    distances = np.linalg.norm(values - center, axis=1)
    k = max(1, int(len(values) * tail))
    detail = float(np.partition(distances, len(values) - k)[-k:].mean())
    ratio = alpha * _density(values) + (1 - alpha) * np.clip(gamma * detail, 0, 1)
    scale = math.sqrt(float(np.clip(ratio, low, high)))
    size = max(1, int(image.width * scale)), max(1, int(image.height * scale))
    return image if image.size == size else image.resize(size)
