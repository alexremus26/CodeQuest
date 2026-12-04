"""Detector de widget CAPTCHA. YoloDetector va fi implementat de omul C."""
from PIL.Image import Image

from core.types import Detection


class MockDetector:
    """Nu detectează nimic → orchestratorul folosește tipul din navigare."""

    def detect(self, img: Image) -> list[Detection]:
        return []
