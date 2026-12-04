"""Perception: crop → preprocess → classify / detect / OCR.

Modulele cu dependențe grele (torch, ultralytics, transformers) sunt încărcate
lazy, ca `import perception` să meargă și pe o mașină fără ele.
"""

from __future__ import annotations

from .extractor import clamp_bbox, crop, crop_detection, crop_detections
from .preprocessing import (
    binarize,
    denoise,
    deskew,
    dilate,
    erode,
    estimate_skew_angle,
    otsu_threshold,
    preprocess,
    to_grayscale,
)

_LAZY_ATTRS = {
    "CaptchaClassifier": "perception.classifier",
    "classify": "perception.classifier",
    "get_default_classifier": "perception.classifier",
    "to_captcha_type": "perception.classifier",
    "ResizePad": "perception.classifier",
    "build_eval_transform": "perception.classifier",
    "classify_bbox": "perception.integration",
    "classify_detection": "perception.integration",
    "classify_browser": "perception.integration",
    "YoloDetector": "perception.detector",
    "MockDetector": "perception.detector",
    "TrOCRReader": "perception.ocr",
    "MockOcr": "perception.ocr",
    "GeometricRotationEstimator": "perception.rotation",
    "MockRotationEstimator": "perception.rotation",
}

__all__ = [
    "clamp_bbox",
    "crop",
    "crop_detection",
    "crop_detections",
    "binarize",
    "denoise",
    "deskew",
    "dilate",
    "erode",
    "estimate_skew_angle",
    "otsu_threshold",
    "preprocess",
    "to_grayscale",
    *_LAZY_ATTRS,
]


def __getattr__(name: str):
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
