"""Decupează zona CAPTCHA dintr-un screenshot.

Tot restul percepției primește un crop curat, nu pagina întreagă.
"""

from __future__ import annotations

from PIL import Image

from core.types import BBox, Detection


def clamp_bbox(bbox: BBox, width: int, height: int) -> BBox:
    """Taie un bbox ca să încapă în imagine; aruncă ValueError dacă e gol."""
    x1 = max(0, min(int(round(bbox.x1)), width))
    y1 = max(0, min(int(round(bbox.y1)), height))
    x2 = max(0, min(int(round(bbox.x2)), width))
    y2 = max(0, min(int(round(bbox.y2)), height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"BBox gol după clamp: {(x1, y1, x2, y2)}")
    return BBox(float(x1), float(y1), float(x2), float(y2))


def crop(image: Image.Image, bbox: BBox, margin: float = 0.0) -> Image.Image:
    """Decupează `bbox` din `image`.

    Args:
        margin: fracțiune din lățime/înălțime adăugată în jur (0.05 = 5%).
    """
    if margin:
        dx = bbox.width * margin
        dy = bbox.height * margin
        bbox = BBox(bbox.x1 - dx, bbox.y1 - dy, bbox.x2 + dx, bbox.y2 + dy)
    bbox = clamp_bbox(bbox, *image.size)
    return image.crop(bbox.as_tuple())


def crop_detection(
    image: Image.Image, detection: Detection, margin: float = 0.0
) -> Image.Image | None:
    """Crop pentru un `Detection`; întoarce None dacă nu are bbox."""
    if detection.bbox is None:
        return None
    return crop(image, detection.bbox, margin=margin)


def crop_detections(
    image: Image.Image, detections: list[Detection], margin: float = 0.0
) -> list[tuple[Detection, Image.Image]]:
    """Crop pentru fiecare detection care are bbox."""
    result: list[tuple[Detection, Image.Image]] = []
    for detection in detections:
        cropped = crop_detection(image, detection, margin=margin)
        if cropped is not None:
            result.append((detection, cropped))
    return result
