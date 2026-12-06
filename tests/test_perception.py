"""Smoke tests pentru perception/ (rulează cu pytest)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from core.types import BBox, CaptchaType
from perception.detector import YoloDetector
from perception.extractor import crop
from perception.ocr import MockOcr
from perception.preprocessing import binarize, otsu_threshold, preprocess


def test_crop_and_clamp():
    image = Image.new("RGB", (200, 100), "white")
    assert crop(image, BBox(10, 10, 110, 60)).size == (100, 50)
    # bbox parțial în afara imaginii
    assert crop(image, BBox(-20, -20, 50, 50)).size == (50, 50)


def test_crop_rejects_empty_bbox():
    image = Image.new("RGB", (100, 100), "white")
    with pytest.raises(ValueError):
        crop(image, BBox(50, 50, 50, 50))


def test_preprocess_and_binarize():
    image = Image.new("RGB", (64, 32), "white")
    result = preprocess(image, deskew_image=False)
    assert result.mode == "L"
    assert 0 <= otsu_threshold(image) <= 255
    assert binarize(image).mode == "L"


def test_mock_ocr():
    assert MockOcr().read(Image.new("RGB", (10, 10))) == ""


def test_yolo_without_weights_returns_nothing():
    detector = YoloDetector("nu-exista.pt")
    assert detector.detect(Image.new("RGB", (100, 100))) == []


def test_dataset_to_captcha_type_mapping():
    from perception.classifier import to_captcha_type

    assert to_captcha_type("classic_character") == CaptchaType.TEXT
    assert to_captcha_type("grid_3x3_selection") == CaptchaType.CLICK
    assert to_captcha_type("rotation_block") == CaptchaType.ROTATE
    assert to_captcha_type("inexistent") == CaptchaType.UNKNOWN


@pytest.mark.skipif(
    not Path("weights/classifier.pt").exists(),
    reason="lipsește weights/classifier.pt",
)
def test_classifier_loads_and_predicts():
    from perception.classifier import CaptchaClassifier

    classifier = CaptchaClassifier()
    image = Image.new("RGB", (320, 80), "white")
    result = classifier.predict(image)
    assert result["class_key"] in {*classifier.classes, "unknown"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert isinstance(result["captcha_type"], CaptchaType)


@pytest.mark.skipif(
    not Path("weights/classifier.pt").exists(),
    reason="lipsește weights/classifier.pt",
)
def test_classifier_batch():
    from perception.classifier import CaptchaClassifier

    classifier = CaptchaClassifier()
    images = [Image.new("RGB", (320, 80), "white") for _ in range(2)]
    results = classifier.predict_batch(images)
    assert len(results) == 2
    assert all(
        result["class_key"] in {*classifier.classes, "unknown"}
        for result in results
    )
