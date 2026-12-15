"""HTTP image decoding and optional information-density resizing."""
import base64
import io

import pytest
from PIL import Image

from frontend.http.images import ImageLimits, resolve_image


def _url(image: Image.Image) -> str:
    data = io.BytesIO()
    image.save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("ENABLED", "PATCH", "PREVIEW", "ALPHA", "GAMMA", "TAIL", "MIN_RATIO", "MAX_RATIO"):
        monkeypatch.delenv("IDAR_" + name, raising=False)


def test_default_preserves_rgb_and_ignores_inactive_settings(monkeypatch):
    monkeypatch.setenv("IDAR_PATCH", "invalid")
    original = Image.new("RGB", (321, 151), "navy")
    result = resolve_image(_url(original))
    assert result.size == original.size and result.tobytes() == original.tobytes()


def test_retention_is_an_area_ratio_and_checked_after_decode(monkeypatch):
    monkeypatch.setenv("IDAR_ENABLED", "1")
    monkeypatch.setenv("IDAR_MIN_RATIO", "0.3")
    url = _url(Image.new("RGB", (400, 200), "white"))
    assert resolve_image(url).size == (219, 109)
    with pytest.raises(ValueError, match="pixel limit"):
        resolve_image(url, ImageLimits(max_pixels=40000))
    monkeypatch.setenv("IDAR_MAX_RATIO", "0.2")
    with pytest.raises(ValueError, match="IDAR"):
        resolve_image(url)


def test_equal_dimensions_retain_more_for_different_patch_colors(monkeypatch):
    monkeypatch.setenv("IDAR_ENABLED", "1")
    monkeypatch.setenv("IDAR_MIN_RATIO", "0.3")
    image = Image.new("RGB", (224, 224), "red")
    flat = resolve_image(_url(image))
    image.paste("blue", (112, 0, 224, 224))
    split = resolve_image(_url(image))
    assert split.width > flat.width
    # Two orthogonal groups of 32 unit vectors. Local contrast saturates.
    expected = int(224 * (0.6 * 32 / 63 + 0.4) ** 0.5)
    assert split.size == (expected, expected)
    assert split.tobytes() == image.resize(split.size).tobytes()


def test_single_pixel_and_no_upscale(monkeypatch):
    monkeypatch.setenv("IDAR_ENABLED", "1")
    assert resolve_image(_url(Image.new("RGB", (1, 1)))).size == (1, 1)
