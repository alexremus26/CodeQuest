"""Click Captcha prin CV clasic (OpenCV), fără model antrenat.

Pași:
1. `find_photo`: găsește fotografia (pătrat gri, texturat) pe screenshot, doar din pixeli.
2. `instruction_icons`: banda albă de deasupra pozei → iconițele negre din dreapta textului,
   ordonate stânga→dreapta.
3. `score_maps`: pentru fiecare iconiță, hartă de potrivire în poză: silueta iconiței
   (rotită 0..345°, scalată 1.5–2.8×) vs. harta binară „mai luminos decât vecinătatea”
   (iconițele din poză sunt albe), NCC (`TM_CCOEFF_NORMED`), maximul peste rotații/scări.
4. Candidați: propuși din afară (ex. Qwen-VL găsește bine iconițele mari din poză) și/sau
   vârfurile hărților. Asignare unu-la-unu: permutarea cu scorul total maxim.

Notă: iconițele din bandă au ~15px, deci forma e grosieră; potrivirea e fragilă când
candidații includ multe pete luminoase (flori, bokeh). Cu candidați buni (doar iconițele)
eliminarea prin permutare compensează.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import cv2
import numpy as np


@dataclass
class Icon:
    mask: np.ndarray  # 0/1, decupat strâns
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 în coordonate screenshot


def find_photo(gray: np.ndarray, rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Cel mai mare dreptunghi aproape pătrat, gri (fără saturație) și ne-alb."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 1] < 40) & (gray < 235)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (120 <= w <= 400 and 120 <= h <= 400 and 0.8 <= w / h <= 1.25):
            continue
        if area < 0.7 * w * h:  # pozele sunt pline; textul/logo-urile nu
            continue
        if best is None or area > best[4]:
            best = (x, y, w, h, area)
    if best is None:
        return None
    x, y, w, h, _ = best
    # componenta poate înghiți banda de instrucțiuni (text închis); poza începe la primul rând "plin"
    full = np.nonzero((gray[y:y + h, x:x + w] < 235).mean(1) > 0.8)[0]
    if len(full):
        y, h = y + int(full[0]), int(full[-1] - full[0] + 1)
    return int(x), int(y), int(x + w), int(y + h)


def _tight(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return mask
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def instruction_icons(gray: np.ndarray, photo: tuple[int, int, int, int]) -> list[Icon]:
    """Iconițele din banda de instrucțiuni. Textul e la stânga; iconițele sunt grupurile
    de după cel mai mare gol orizontal din proiecția pixelilor închiși."""
    x1, y1, x2, _ = photo
    sh = max(20, int(0.18 * (x2 - x1)))
    strip = gray[max(0, y1 - sh):y1 - 2, x1:x2]
    oy = max(0, y1 - sh)
    dark = (strip < 170).astype(np.uint8)
    cols = dark.sum(0) > 0
    xs = np.nonzero(cols)[0]
    if len(xs) == 0:
        return []
    # segmente de coloane ocupate
    segs, s = [], xs[0]
    for a, b in zip(xs[:-1], xs[1:]):
        if b - a > 1:
            segs.append((s, a))
            s = b
    segs.append((s, xs[-1]))
    # gol mare = separatorul text|iconițe
    gaps = [(segs[i + 1][0] - segs[i][1], i) for i in range(len(segs) - 1)]
    if gaps:
        g, i = max(gaps)
        if g >= 12:
            segs = segs[i + 1:]
    # unește segmente apropiate (bicicleta are roți separate)
    merged = [list(segs[0])]
    for a, b in segs[1:]:
        if a - merged[-1][1] <= 3:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    icons = []
    for a, b in merged:
        sub = dark[:, a:b + 1]
        if sub.sum() < 15 or b - a < 4:
            continue
        ys = np.nonzero(sub.sum(1))[0]
        icons.append(Icon(_tight(sub), (x1 + a, oy + ys.min(), x1 + b + 1, oy + ys.max() + 1)))
    return icons


SCALES = (1.5, 1.8, 2.1, 2.4, 2.8)
ANGLES = range(0, 360, 15)


def bright_map(gray: np.ndarray, photo) -> np.ndarray:
    """1 unde pixelul e cu >30 peste media locală (31px): contururile/umplutura iconițelor albe."""
    x1, y1, x2, y2 = photo
    t = cv2.adaptiveThreshold(gray[y1:y2, x1:x2], 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, -30)
    return cv2.GaussianBlur(t.astype(np.float32), (0, 0), 1.5)


def score_maps(gray: np.ndarray, photo, icons: list[Icon]) -> list[np.ndarray]:
    T = bright_map(gray, photo)
    maps = []
    for ic in icons:
        acc = np.full(T.shape, -1.0, np.float32)
        m = ic.mask.astype(np.uint8) * 255
        for sc in SCALES:
            mm = cv2.resize(m, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
            pad = int(max(mm.shape) * 0.3) + 2
            big = cv2.copyMakeBorder(mm, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            ctr = (big.shape[1] / 2, big.shape[0] / 2)
            for ang in ANGLES:
                r = cv2.warpAffine(big, cv2.getRotationMatrix2D(ctr, ang, 1), big.shape[::-1]) > 100
                r = _tight(r).astype(np.float32)
                if r.shape[0] >= T.shape[0] or r.shape[1] >= T.shape[1]:
                    continue
                res = cv2.matchTemplate(T, r, cv2.TM_CCOEFF_NORMED)
                h, w = r.shape
                sub = acc[h // 2:h // 2 + res.shape[0], w // 2:w // 2 + res.shape[1]]
                np.maximum(sub, res, out=sub)
        maps.append(acc)
    return maps


def map_peaks(maps: list[np.ndarray], photo, per_map: int = 4, r: int = 15) -> list[tuple[int, int]]:
    """Vârfurile fiecărei hărți (cu suprimare locală), unite și deduplicate."""
    x1, y1 = photo[:2]
    pts: list[tuple[int, int]] = []
    for acc in maps:
        a = acc.copy()
        for _ in range(per_map):
            y, x = np.unravel_index(a.argmax(), a.shape)
            p = (x1 + int(x), y1 + int(y))
            if all(abs(p[0] - q[0]) > r or abs(p[1] - q[1]) > r for q in pts):
                pts.append(p)
            a[max(0, y - r):y + r, max(0, x - r):x + r] = -1
    return pts


def assign(maps, photo, cands, win: int = 7) -> tuple[list[int], np.ndarray]:
    """Scor(iconiță, candidat) = max în fereastra ±win din jurul candidatului; permutare optimă."""
    x1, y1 = photo[:2]
    S = np.zeros((len(maps), len(cands)))
    for i, acc in enumerate(maps):
        for j, (cx, cy) in enumerate(cands):
            x, y = cx - x1, cy - y1
            S[i, j] = acc[max(0, y - win):y + win + 1, max(0, x - win):x + win + 1].max(initial=-1)
    best, perm = -1e9, None
    for p in permutations(range(len(cands)), len(maps)):
        s = sum(S[i, j] for i, j in enumerate(p))
        if s > best:
            best, perm = s, list(p)
    return perm, S


def analyze(rgb: np.ndarray):
    """Pașii 1–3; întoarce (photo, icons, maps) sau ridică ValueError."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    photo = find_photo(gray, rgb)
    if photo is None:
        raise ValueError("photo not found")
    icons = instruction_icons(gray, photo)
    if not icons:
        raise ValueError("no instruction icons")
    return photo, icons, score_maps(gray, photo, icons)


def solve_positions(rgb: np.ndarray, proposals: list[tuple[int, int]] | None = None):
    """Punctele de click în ordinea instrucțiunilor + info de debug.
    `proposals`: centre de candidați din altă sursă (ex. Qwen); completăm cu vârfurile hărților."""
    photo, icons, maps = analyze(rgb)
    cands = list(proposals or [])
    if len(cands) < len(icons):
        for p in map_peaks(maps, photo):
            if len(cands) >= len(icons) + 3:
                break
            if all(abs(p[0] - q[0]) > 15 or abs(p[1] - q[1]) > 15 for q in cands):
                cands.append(p)
    perm, S = assign(maps, photo, cands)
    return [cands[j] for j in perm], {"photo": photo, "icons": [tuple(map(int, ic.box)) for ic in icons],
                                      "cands": cands, "scores": S.round(2).tolist(), "perm": perm}
