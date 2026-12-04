"""Teste pentru lipiciul dintre orchestrator și clasificator."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

from core.types import BBox, CaptchaType, Detection
from perception.classifier import CaptchaClassifier
from perception.integration import classify_browser, classify_detection

WEIGHTS = Path("weights/classifier.pt")


class _FixedModel(nn.Module):
    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.register_buffer("fixed_logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.fixed_logits.unsqueeze(0).expand(images.shape[0], -1)


def _unknown_v2_classifier() -> CaptchaClassifier:
    """Classifier self-contained (fără weights) cu decizia unknown v2."""
    classifier = object.__new__(CaptchaClassifier)
    classifier.classes = ["classic_character", "other"]
    classifier.device = torch.device("cpu")
    classifier.unknown_threshold = 0.9
    classifier.transform = lambda image: torch.zeros(3, 4, 4)
    classifier.model = _FixedModel([0.0, 6.0])
    return classifier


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


def test_classify_detection_propagates_unknown_v2_without_weights(monkeypatch):
    monkeypatch.setattr(
        "perception.integration.get_default_classifier",
        _unknown_v2_classifier,
    )
    detection = Detection(
        type=CaptchaType.CLICK, bbox=BBox(10, 10, 110, 60), conf=0.9
    )

    result = classify_detection(
        Image.new("RGB", (200, 100), "white"), detection
    )

    assert result is not None
    assert result["class_key"] == "unknown"
    assert result["captcha_type"] is CaptchaType.UNKNOWN
    assert result["confidence"] == pytest.approx(0.9975274, rel=1e-5)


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
