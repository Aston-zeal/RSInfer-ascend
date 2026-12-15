"""Bounded OpenAI image_url retrieval and decoding for the HTTP frontend."""

from __future__ import annotations

import base64
import binascii
import io
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ImageLimits:
    timeout_s: float = 10.0
    max_bytes: int = 64 * 1024 * 1024
    max_pixels: int = 40_000_000


def _decode(data: bytes, limits: ImageLimits) -> Any:
    if not 0 < len(data) <= limits.max_bytes:
        raise ValueError("image payload is empty or exceeds the byte limit")
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
            if min(width, height) < 1 or width * height > limits.max_pixels:
                raise ValueError("image dimensions exceed the pixel limit")
            probe.verify()
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return image.convert("RGB")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("invalid or unsupported image payload") from exc


def resolve_image(url: str, limits: ImageLimits = ImageLimits()) -> Any:
    """Resolve one data/http(s) image URL; all other schemes and malformed input fail closed."""
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme == "data":
            header, separator, payload = url.partition(",")
            metadata = header[5:]
            if not separator or not metadata.lower().startswith("image/") or not metadata.lower().endswith(";base64"):
                raise ValueError("image data URL must be base64 encoded with an image media type")
            if len(payload) > 4 * ((limits.max_bytes + 2) // 3):
                raise ValueError("image data URL exceeds the byte limit")
            try:
                data = base64.b64decode(payload, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("invalid base64 image data URL") from exc
        elif parsed.scheme in ("http", "https"):
            if parsed.hostname is None or parsed.username is not None or parsed.password is not None:
                raise ValueError("image URL needs a host and must not contain credentials")
            if parsed.port == 0 or any(ch.isspace() for ch in url):
                raise ValueError("invalid image URL")
            request = urllib.request.Request(url, headers={"Accept": "image/*"})
            with urllib.request.urlopen(request, timeout=limits.timeout_s) as response:
                length = response.headers.get("Content-Length")
                if length is not None and int(length) > limits.max_bytes:
                    raise ValueError("image response exceeds the byte limit")
                data = response.read(limits.max_bytes + 1)
        else:
            raise ValueError("only data and http(s) image URLs are supported")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ValueError("image URL could not be fetched safely") from exc
    image = _decode(data, limits)
    if os.getenv("IDAR_ENABLED") == "1":
        from .idar import resize

        return resize(image)
    return image
