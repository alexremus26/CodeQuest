"""Rotate Captcha: localizare widget din screenshot + estimarea unghiului „drept” cu CLIP zero-shot.

Totul pe pixeli: cercul imaginii îl găsim cu HoughCircles, săgețile ca pete întunecate
în stânga/dreapta cercului, iar unghiul îl alege CLIP (ViT-L/14, open-weights, local).
Convenție: unghiurile sunt în grade, pozitiv = sens orar (ca CSS rotate()).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

CLIP_ID = "openai/clip-vit-large-patch14"
# Ansamblu de prompturi: „drept” minus „rotit”; mediat, ca să nu depindem de o formulare.
POS = ["an upright photo", "a photo in its natural orientation",
       "an upright photo of an object standing on the ground"]
NEG = ["an upside-down photo", "a rotated photo", "a tilted photo", "a sideways photo"]


@dataclass
class Widget:
    cx: float
    cy: float
    r: float
    left: tuple[float, float] | None   # centrul săgeții din stânga cercului
    right: tuple[float, float] | None  # centrul săgeții din dreapta cercului


def find_widget(img: Image.Image) -> Widget | None:
    """Cel mai mare cerc de mărime rezonabilă + câte o pată întunecată de fiecare parte."""
    gray = np.asarray(img.convert("L"))
    circles = cv2.HoughCircles(cv2.medianBlur(gray, 3), cv2.HOUGH_GRADIENT, dp=1, minDist=40,
                               param1=120, param2=40, minRadius=40, maxRadius=120)
    if circles is None:
        return None
    cx, cy, r = max(circles[0], key=lambda c: c[2])
    r = _ring_radius(gray, cx, cy, r)
    return Widget(float(cx), float(cy), float(r), *_arrows(gray, cx, cy, r))


def _ring_radius(gray, cx, cy, r):
    """Hough dă marginea interioară, cam aproximativ; conturul real = raza cu media radială cea mai închisă."""
    th = np.linspace(0, 2 * np.pi, 360)
    h, w = gray.shape

    def ring(rr):
        ys = np.clip((cy + rr * np.sin(th)).astype(int), 0, h - 1)
        xs = np.clip((cx + rr * np.cos(th)).astype(int), 0, w - 1)
        return gray[ys, xs].mean()

    return float(min(np.arange(0.8 * r, 1.25 * r, 0.5), key=ring))


def _arrows(gray, cx, cy, r):
    """Săgețile: componente întunecate în banda orizontală a cercului, la max ~1.5r de margine."""
    h, w = gray.shape
    y1, y2 = int(max(0, cy - r)), int(min(h, cy + r))
    out = []
    for xa, xb in ((cx - 2.5 * r, cx - 1.05 * r), (cx + 1.05 * r, cx + 2.5 * r)):
        xa, xb = int(max(0, xa)), int(min(w, xb))
        band = (gray[y1:y2, xa:xb] < 128).astype(np.uint8)
        n, _, stats, cents = cv2.connectedComponentsWithStats(band)
        cand = [(stats[i, cv2.CC_STAT_AREA], cents[i]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 40]
        if not cand:
            out.append(None)
            continue
        _, (x, y) = max(cand, key=lambda c: c[0])
        out.append((xa + float(x), y1 + float(y)))
    return out


def disc(img: Image.Image, w: Widget, inset: int = 2) -> Image.Image:
    """Crop pătrat pe cerc; în afara discului (fără contur) → alb, ca rotirile să nu lase colțuri."""
    r = int(w.r) - inset
    crop = img.crop((int(w.cx) - r, int(w.cy) - r, int(w.cx) + r, int(w.cy) + r)).convert("RGB")
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).ellipse((0, 0, 2 * r - 1, 2 * r - 1), fill=255)
    return Image.composite(crop, Image.new("RGB", crop.size, "white"), mask)


def rot(im: Image.Image, deg: float) -> Image.Image:
    """Rotire în sens orar cu `deg` grade (PIL rotește anti-orar pentru valori pozitive)."""
    return im.rotate(-deg, resample=Image.BICUBIC, fillcolor="white")


def measure_delta(before: Image.Image, after: Image.Image, max_deg: int = 90) -> float:
    """Cu cât s-a rotit imaginea între două screenshot-uri (sens orar), prin potrivire de pixeli."""
    a = np.asarray(after.convert("L"), dtype=np.float32)
    errs = [(np.mean((np.asarray(rot(before, d).convert("L"), dtype=np.float32) - a) ** 2), d)
            for d in range(-max_deg, max_deg + 1)]
    return float(min(errs)[1])


@lru_cache(maxsize=1)
def _clip():
    import torch
    from transformers import CLIPModel, CLIPProcessor

    import os

    dev = os.getenv("ROTATE_CLIP_DEVICE") or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = CLIPModel.from_pretrained(CLIP_ID).eval().to(dev)
    proc = CLIPProcessor.from_pretrained(CLIP_ID)
    with torch.no_grad():
        t = model.get_text_features(**proc(text=POS + NEG, return_tensors="pt", padding=True).to(dev)).pooler_output
    return model, proc, t / t.norm(dim=-1, keepdim=True), dev


def upright_scores(im: Image.Image, angles) -> np.ndarray:
    """Scor CLIP „drept” pentru imaginea rotită orar cu fiecare unghi. Mediat cu oglindirea
    (oglinda e dreaptă la -θ), ca să anulăm preferința CLIP pentru o anumită orientare a subiectului."""
    import torch

    model, proc, t, dev = _clip()
    flip = ImageOps.mirror(im)
    imgs = [rot(im, a) for a in angles] + [rot(flip, -a) for a in angles]
    with torch.no_grad():
        f = model.get_image_features(**proc(images=imgs, return_tensors="pt").to(dev)).pooler_output
    s = (100 * (f / f.norm(dim=-1, keepdim=True)) @ t.T).float().cpu().numpy()
    s = s[:, :len(POS)].mean(1) - s[:, len(POS):].mean(1)
    n = len(angles)
    return (s[:n] + s[n:]) / 2


def best_angle(im: Image.Image, step: float = 15) -> tuple[float, np.ndarray]:
    """Unghiul orar (multiplu de `step`, pasul unui click) care îndreaptă imaginea.
    Marginea albă de 30px ajută: pe cerb, diferența față de locul 2 crește de la 0.27 la 0.44."""
    angles = np.arange(0, 360, step)
    s = upright_scores(ImageOps.expand(im, border=30, fill="white"), angles)
    return float(angles[int(s.argmax())]), s
