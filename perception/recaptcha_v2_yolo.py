"""Detecție/segmentare COCO (YOLO11x-seg, open-weights, local) pentru tile-urile reCAPTCHA.

Acoperă clasele reCAPTCHA care există în COCO; pentru restul (crosswalk, stairs, bridge...)
solverul folosește CLIP. Pe 3×3 dă zero fals-pozitive la conf ≥ 0.1 (măsurat pe 13 challenge-uri),
pe 4×4 măștile de segmentare spun exact ce pătrățele ating obiectul.
"""
from functools import lru_cache

import numpy as np
from PIL import Image

WEIGHTS = "weights/recaptcha_v2_yolo11x-seg.pt"
URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-seg.pt"
COCO = {"bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "boat": 8, "traffic light": 9,
        "fire hydrant": 10, "stop sign": 11, "parking meter": 12}


@lru_cache(maxsize=1)
def _model():
    from pathlib import Path

    from ultralytics import YOLO

    if not Path(WEIGHTS).exists():
        import urllib.request

        Path(WEIGHTS).parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, WEIGHTS)
    return YOLO(WEIGHTS)


def supports(target: str) -> bool:
    return target in COCO


def tile_scores(tiles: list[Image.Image], target: str) -> list[float]:
    """3×3: confidența maximă a clasei țintă în fiecare tile (0 dacă nu e detectată)."""
    res = _model().predict([t.convert("RGB").resize((320, 320)) for t in tiles],
                           imgsz=320, conf=0.05, verbose=False, device="cpu")
    k = COCO[target]
    return [max([float(c) for c, cl in zip(r.boxes.conf, r.boxes.cls) if int(cl) == k] or [0.0]) for r in res]


def grid_mask_fraction(grid: Image.Image, n: int, target: str, conf: float = 0.05) -> list[float]:
    """4×4: segmentează toată poza grilei; întoarce, pentru fiecare pătrățel, fracția acoperită de obiect."""
    r = _model().predict(grid.convert("RGB"), imgsz=640, conf=conf, verbose=False, device="cpu",
                         retina_masks=True)[0]
    h, w = grid.height, grid.width
    mask = np.zeros((h, w), bool)
    if r.masks is not None:
        for m, cl in zip(r.masks.data.cpu().numpy(), r.boxes.cls):
            if int(cl) == COCO[target]:
                mask |= m[:h, :w] > 0.5
    sx, sy = w / n, h / n
    return [float(mask[int(r_ * sy):int((r_ + 1) * sy), int(c * sx):int((c + 1) * sx)].mean())
            for r_ in range(n) for c in range(n)]
