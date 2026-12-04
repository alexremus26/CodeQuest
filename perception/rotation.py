"""Estimare de unghi pentru CAPTCHA de tip Rotate.

Varianta geometrică folosește OpenCV (dacă e instalat) și e un bun fallback
până când antrenăm un regresor de unghi.
"""

from __future__ import annotations

from PIL import Image

from perception.preprocessing import estimate_skew_angle


class MockRotationEstimator:
    def estimate(self, image: Image.Image) -> float:
        return 0.0


class GeometricRotationEstimator:
    """Estimează unghiul din orientarea pixelilor (minAreaRect)."""

    def __init__(self, max_angle: float = 45.0) -> None:
        self.max_angle = max_angle

    def estimate(self, image: Image.Image) -> float:
        return estimate_skew_angle(image, max_angle=self.max_angle)
