"""Teste pentru lipiciul dintre orchestrator și clasificator."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from core.types import BBox, CaptchaType, Detection
from perception.integration import classify_browser, classify_detection

WEIGHTS = Path("weights/classifier.pt")


def test_detection_without_bbox_returns_none():
    screenshot = Image.new("RGB", (100, 100), "white")
    detection = Detection(type=CaptchaType.CLICK, bbox=None, conf=0.0)
    assert classify_detection(screenshot, detection) is None


@pytest.mark.skipif(not WEIGHTS.exists(), reason="lipsește weights/classifier.pt")
def test_classify_detection_with_bbox():
    screenshot = Image.new("RGB", (200, 100), "white")
    detection = Detection(
        type=CaptchaType.CLICK, bbox=BBox(10, 10, 110, 60), conf=0.9
    )
    result = classify_detection(screenshot, detection)
    assert result is not None
    assert result["class_key"]
    assert 0.0 <= result["confidence"] <= 1.0
    assert isinstance(result["captcha_type"], CaptchaType)


class _FakeBrowser:
    def screenshot(self) -> Image.Image:
        return Image.new("RGB", (200, 100), "white")


@pytest.mark.skipif(not WEIGHTS.exists(), reason="lipsește weights/classifier.pt")
def test_classify_browser():
    detection = Detection(
        type=CaptchaType.CLICK, bbox=BBox(10, 10, 110, 60), conf=0.9
    )
    result = classify_browser(_FakeBrowser(), detection)
    assert result is not None
    assert result["class_key"]
