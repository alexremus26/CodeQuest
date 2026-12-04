"""Detector de widget CAPTCHA (YOLO11n).

`MockDetector` nu detectează nimic — util cât timp nu există weights.
`YoloDetector` încarcă `weights/detector.pt` și întoarce `Detection`-uri.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from core.types import BBox, CaptchaType, Detection

DEFAULT_WEIGHTS = Path("weights/detector.pt")


class MockDetector:
    """Nu detectează nimic → orchestratorul folosește tipul din navigare."""

    def detect(self, img: Image.Image) -> list[Detection]:
        return []


class YoloDetector:
    """Wrapper subțire peste Ultralytics YOLO.

    Exemplu:
        detector = YoloDetector("weights/detector.pt")
        detections = detector.detect(screenshot)
    """

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str | int | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self._model = None

    def _load(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depinde de mediu
            raise RuntimeError(
                "ultralytics nu e instalat. Rulează: pip install ultralytics"
            ) from exc
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Nu găsesc weights pentru detector: {self.weights_path}"
            )
        self._model = YOLO(str(self.weights_path))

    def _device_arg(self) -> str | int | None:
        if self.device is not None:
            return self.device
        try:
            import torch

            return 0 if torch.cuda.is_available() else "cpu"
        except ImportError:  # pragma: no cover
            return "cpu"

    @staticmethod
    def _class_name(names, class_id: int) -> str:
        if isinstance(names, dict):
            return str(names.get(class_id, class_id))
        if 0 <= class_id < len(names):
            return str(names[class_id])
        return str(class_id)

    def detect(self, img: Image.Image) -> list[Detection]:
        if not self.weights_path.exists():
            return []
        if self._model is None:
            self._load()

        results = self._model.predict(
            source=img.convert("RGB"),  # PIL = RGB; un array numpy e tratat ca BGR → culori inversate
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self._device_arg(),
            verbose=False,
        )
        if not results:
            return []

        from perception.classifier import to_captcha_type

        names = getattr(self._model, "names", {})
        detections: list[Detection] = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            class_id = int(box.cls[0].item())
            class_key = self._class_name(names, class_id)
            detections.append(
                Detection(
                    # clasele detectorului de widget sunt chiar CaptchaType; altfel mapare din dataset
                    type=CaptchaType(class_key) if class_key in CaptchaType._value2member_map_ else to_captcha_type(class_key),
                    bbox=BBox(float(x1), float(y1), float(x2), float(y2)),
                    conf=float(box.conf[0].item()),
                )
            )
        return sorted(detections, key=lambda d: d.conf, reverse=True)
