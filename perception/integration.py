"""Glue between the orchestrator and the CAPTCHA classifier.

The orchestrator already has a screenshot and a `Detection` with a bbox.
Call `classify_detection` to get the dataset-level subtype (18 classes) and
then use `result["class_key"]` to pick the right sub-solver.

Example:
    from perception.integration import classify_browser

    result = classify_browser(self.browser, det)
    if result:
        print(result["class_key"], result["confidence"], result["captcha_type"])
"""

from __future__ import annotations

from typing import Any

from PIL import Image

from core.types import BBox, Detection
from perception.classifier import get_default_classifier
from perception.extractor import crop


def classify_bbox(
    screenshot: Image.Image,
    bbox: BBox,
    *,
    margin: float = 0.02,
) -> dict[str, Any]:
    """Classify the crop around `bbox` (margin = fraction added on each side)."""
    cropped = crop(screenshot, bbox, margin=margin)
    return get_default_classifier().predict(cropped)


def classify_detection(
    screenshot: Image.Image,
    detection: Detection,
    *,
    margin: float = 0.02,
) -> dict[str, Any] | None:
    """Classify a Detection; returns None if it has no bbox."""
    if detection.bbox is None:
        return None
    return classify_bbox(screenshot, detection.bbox, margin=margin)


def classify_browser(
    browser: Any,
    detection: Detection,
    *,
    margin: float = 0.02,
) -> dict[str, Any] | None:
    """Convenience wrapper: screenshots the browser, then classifies the bbox."""
    return classify_detection(browser.screenshot(), detection, margin=margin)
