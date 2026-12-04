"""Geometria challenge-ului reCAPTCHA v2 din pixelii screenshot-ului (fără DOM, fără model).

Popup-ul are un antet albastru Google (#1a73e8), dedesubt grila pătrată de aceeași lățime,
separată prin linii albe în 3×3 sau 4×4, iar jos butonul albastru VERIFY/SKIP.
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image

from core.types import BBox

BLUE = np.array([26, 115, 232])


@dataclass
class Layout:
    header: BBox
    grid: BBox
    n: int  # 3 sau 4
    button: BBox | None

    def tiles(self) -> list[BBox]:
        """Tile-urile pe rânduri, de la stânga-sus; geometric, din grila împărțită egal."""
        g, n = self.grid, self.n
        w, h = g.width / n, g.height / n
        return [BBox(g.x1 + c * w, g.y1 + r * h, g.x1 + (c + 1) * w, g.y1 + (r + 1) * h)
                for r in range(n) for c in range(n)]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Intervalele [start, end) unde mask e True."""
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    return out


def _merge(runs, gap):
    out = []
    for r in runs:
        if out and r[0] - out[-1][1] <= gap:
            out[-1] = (out[-1][0], r[1])
        else:
            out.append(r)
    return out


def find_layout(img: Image.Image) -> Layout | None:
    a = np.asarray(img.convert("RGB")).astype(int)
    blue = np.abs(a - BLUE).sum(axis=2) < 40
    # antetul = cea mai înaltă bandă de rânduri cu mult albastru (VERIFY are doar ~100px lățime);
    # textul alb din antet „rupe” rândurile/coloanele, de aici pragurile mici și lipirea golurilor
    runs = _merge(_runs(blue.sum(axis=1) > 150), gap=12)
    runs = [r for r in runs if r[1] - r[0] > 40]
    if not runs:
        return None
    y1, y2 = max(runs, key=lambda r: r[1] - r[0])
    xs = np.nonzero(blue[y1:y2].mean(axis=0) > 0.3)[0]
    if len(xs) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    header = BBox(x1, y1, x2, y2)
    W = x2 - x1

    white = (a > 235).all(axis=2)
    # grila începe la primul rând (sub antet) care nu mai e aproape alb
    gy1 = y2
    while gy1 < min(a.shape[0], y2 + 40) and white[gy1, x1:x2].mean() > 0.9:
        gy1 += 1
    gy2 = min(a.shape[0], gy1 + W)  # grila e pătrată, cât antetul de lată
    grid = BBox(x1, gy1, x2, gy2)

    # separatoare = coloane complet albe în grilă; interioare = n-1
    colwhite = white[gy1:gy2, x1:x2].mean(axis=0) > 0.97
    inner = [r for r in _runs(colwhite) if r[0] > 10 and r[1] < W - 10]
    n = 4 if len(inner) >= 3 else 3

    # butonul VERIFY/SKIP: pixeli albaștri sub grilă
    below = blue[gy2:min(a.shape[0], gy2 + 120), x1:x2]
    ys, xs = np.nonzero(below)
    button = None
    if len(xs) > 200:
        button = BBox(x1 + xs.min(), gy2 + ys.min(), x1 + xs.max(), gy2 + ys.max())
    return Layout(header, grid, n, button)


def fit_in_view(browser, L: Layout, img: Image.Image) -> bool:
    """Popup-ul cu poze iese din ecran pe jos (grila tăiată de margine sau butonul Verify/Skip sub ea),
    deci agentul nu vede butonul. Derulează pagina cât să încapă tot. True dacă a derulat."""
    W, H = L.grid.width, img.height
    need = L.grid.y1 + W + 0.25 * W  # grila e pătrată (lată cât antetul) + rândul cu butonul
    if need <= H - 4:
        return False
    browser.page.mouse.move(12, H * 0.5)  # rotița pe pagină, nu în iframe-ul popup-ului
    browser.scroll(int(need - H + 30))
    browser.wait(0.6)
    return True
