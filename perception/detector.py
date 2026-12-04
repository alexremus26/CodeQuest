"""Detector de widget CAPTCHA pe screenshot (nivelul 1 de clasificare)."""
from PIL.Image import Image

from core.types import BBox, CaptchaType, Detection


class MockDetector:
    """Nu detectează nimic → orchestratorul folosește tipul din navigare."""

    def detect(self, img: Image) -> list[Detection]:
        return []


class YoloDetector:
    """YOLO11n fine-tunat pe screenshot-uri 2captcha (training/train_detector.py)."""

    def __init__(self, weights: str = "weights/yolo_widgets.pt", conf: float = 0.25, device: str = "mps"):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.device = device

    def detect(self, img: Image) -> list[Detection]:
        r = self.model.predict(img.convert("RGB"), conf=self.conf, device=self.device, verbose=False)[0]
        dets = []
        for (x1, y1, x2, y2), c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            dets.append(Detection(type=CaptchaType(r.names[int(c)]), bbox=BBox(x1, y1, x2, y2), conf=float(p)))
        return sorted(dets, key=lambda d: d.conf, reverse=True)
