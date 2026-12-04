"""Curăță un crop CAPTCHA înainte de clasificare / OCR.

Operații de bază (fără OpenCV): grayscale, median blur, Otsu, erode/dilate.
Deskew folosește OpenCV dacă e instalat; altfel întoarce imaginea neatinsă.
"""

from __future__ import annotations

from PIL import Image, ImageFilter, ImageOps

try:  # numpy e în requirements, dar percepția poate rula și fără el
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def to_grayscale(image: Image.Image) -> Image.Image:
    return image.convert("L")


def denoise(image: Image.Image, radius: int = 1) -> Image.Image:
    """Median blur; bun pentru zgomotul punctiform din CAPTCHA."""
    if radius <= 0:
        return image
    return image.filter(ImageFilter.MedianFilter(size=max(3, radius * 2 + 1)))


def otsu_threshold(image: Image.Image) -> int:
    """Threshold Otsu calculat cu histograma (fără OpenCV)."""
    gray = to_grayscale(image)
    if np is None:
        return 128

    values = np.asarray(gray, dtype=np.uint8).ravel()
    histogram = np.bincount(values, minlength=256).astype(np.float64)
    total = values.size
    if total == 0:
        return 128

    sum_all = float(np.dot(np.arange(256), histogram))
    weight_background = 0.0
    sum_background = 0.0
    best_threshold = 0
    best_variance = -1.0

    for threshold in range(256):
        weight_background += histogram[threshold]
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break

        sum_background += threshold * histogram[threshold]
        mean_background = sum_background / weight_background
        mean_foreground = (sum_all - sum_background) / weight_foreground
        variance = (
            weight_background
            * weight_foreground
            * (mean_background - mean_foreground) ** 2
        )
        if variance > best_variance:
            best_variance = variance
            best_threshold = threshold

    return best_threshold


def binarize(
    image: Image.Image, threshold: int | None = None, invert: bool = False
) -> Image.Image:
    """Alb-negru cu prag Otsu (sau prag fix)."""
    gray = to_grayscale(image)
    cut = otsu_threshold(gray) if threshold is None else threshold
    result = gray.point(lambda value: 255 if value > cut else 0)
    return ImageOps.invert(result) if invert else result


def erode(image: Image.Image, size: int = 3) -> Image.Image:
    """Eroziune morfologică (îndepărtează puncte mici)."""
    return image.filter(ImageFilter.MinFilter(size=max(3, size | 1)))


def dilate(image: Image.Image, size: int = 3) -> Image.Image:
    """Dilatare morfologică (îngroașă literele)."""
    return image.filter(ImageFilter.MaxFilter(size=max(3, size | 1)))


def estimate_skew_angle(image: Image.Image, max_angle: float = 15.0) -> float:
    """Estimează unghiul de înclinare; 0.0 dacă OpenCV lipsește."""
    try:
        import cv2
    except ImportError:
        return 0.0

    gray = np.asarray(to_grayscale(image)) if np is not None else None
    if gray is None:
        return 0.0

    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    coordinates = np.column_stack(np.where(binary > 0))
    if len(coordinates) < 10:
        return 0.0

    angle = cv2.minAreaRect(coordinates)[-1]
    angle = 90.0 + angle if angle < -45.0 else -angle
    return float(angle) if abs(angle) <= max_angle else 0.0


def deskew(image: Image.Image, max_angle: float = 15.0) -> Image.Image:
    """Rotește imaginea ca textul să fie drept (necesită OpenCV)."""
    angle = estimate_skew_angle(image, max_angle=max_angle)
    if abs(angle) < 0.5:
        return image
    fill = 255 if image.mode == "L" else (255, 255, 255)
    return image.rotate(-angle, resample=Image.BICUBIC, expand=False, fillcolor=fill)


def preprocess(
    image: Image.Image,
    *,
    grayscale: bool = True,
    denoise_radius: int = 1,
    binarize_image: bool = True,
    morphology: str | None = None,
    morphology_size: int = 3,
    deskew_image: bool = False,
) -> Image.Image:
    """Pipeline standard pentru un crop CAPTCHA.

    Args:
        morphology: "erode", "dilate" sau None.
        deskew_image: necesită OpenCV; altfel e ignorat.
    """
    result = to_grayscale(image) if grayscale else image
    result = denoise(result, radius=denoise_radius)
    if binarize_image:
        result = binarize(result)
    if morphology == "erode":
        result = erode(result, size=morphology_size)
    elif morphology == "dilate":
        result = dilate(result, size=morphology_size)
    elif morphology is not None:
        raise ValueError(f"Morfologie necunoscută: {morphology!r}")
    if deskew_image:
        result = deskew(result)
    return result
