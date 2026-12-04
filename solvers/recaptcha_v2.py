"""reCAPTCHA v2 („I'm not a robot”): checkbox → eventual challenge cu imagini → Verify → Check.

- checkbox: Qwen găsește textul „I'm not a robot”, pătratul e imediat în stânga lui (din pixeli);
- challenge: geometria (antet, grilă 3×3/4×4, buton) din culorile screenshot-ului,
  ținta citită de Qwen din antetul albastru, tile-urile clasificate cu YOLO11-seg (clase COCO)
  + CLIP zero-shot (restul claselor și ca supliment);
- tile-urile care se înlocuiesc după click („none left”) sunt reverificate până nu mai e niciunul pozitiv.
"""
import hashlib
import os
import random
import re
import time
from pathlib import Path

import numpy as np

from core.types import BBox, CaptchaType, Detection, Grounder, SolveResult, Solver
from perception import recaptcha_v2_yolo as yolo
from perception.recaptcha_v2_clip import canonical, probs
from perception.recaptcha_v2_layout import BLUE, Layout, find_layout, fit_in_view
from solvers.base import click_label

HEADER_PROMPT = "Read all the text in this image, line by line. Output only the text."
# praguri alese pe 13 challenge-uri 3×3 etichetate manual + 6 grile 4×4 (vezi docs)
CLIP_THRESHOLD = {3: 0.15, 4: 0.20}  # clase fără echivalent COCO (crosswalk, stairs...)
CLIP_STRICT = 0.30                   # CLIP ca supliment la YOLO
YOLO_CONF = 0.10
YOLO_MASK_FRAC = 0.02                # 4×4: pătrățel pozitiv dacă obiectul acoperă ≥2% din el (conf YOLO 0.05)
MAX_ROUNDS = 10       # challenge-uri succesive (Google cere adesea 4–6 la rând)
MAX_REFRESH = 6       # cicluri de reverificare a tile-urilor înlocuite
TIME_BUDGET = 300.0   # o trecere reală a durat 271 s (9 runde)


def _parse_header(text: str) -> tuple[str | None, bool]:
    """Din „Select all images with / a fire hydrant / Click verify once there are none left.”
    → ("fire hydrant", dinamic=True)."""
    flat = " ".join(text.split())
    m = re.search(r"with\s+(.+?)\s*(?:click verify|if there are none|click skip|$)", flat, re.I)
    target = canonical(m.group(1)) if m else None
    if target is None:  # Qwen a pus doar cuvântul bold pe un rând separat
        for line in text.splitlines():
            target = target or canonical(line)
    return target, "none left" in flat.lower()


def _selected(img_arr: np.ndarray, b: BBox) -> bool:
    """Tile-ul deja selectat (modul static) are un cerc albastru cu bifă în colțul stânga-sus."""
    x1, y1 = int(b.x1), int(b.y1)
    corner = img_arr[y1:y1 + 30, x1:x1 + 30].astype(int)
    return int((np.abs(corner - BLUE).sum(axis=2) < 60).sum()) > 40


def _error_shown(a: np.ndarray, L: Layout) -> bool:
    """Text roșu lung sub grilă: „Please select all matching images.” / „Please also check the new images.”"""
    if L.button is None:
        return False
    band = a[int(L.grid.y2):int(L.button.y1), int(L.grid.x1):int(L.grid.x2)].astype(int)
    red = (band[..., 0] > 180) & (band[..., 1] < 90) & (band[..., 2] < 90)
    xs = np.nonzero(red.any(axis=0))[0]
    # „Please try again.” (~100px, challenge nou) nu contează; mesajele lungi (~200px) da
    return len(xs) > 0 and xs.max() - xs.min() > 150


class RecaptchaV2Solver(Solver):
    type = CaptchaType.RECAPTCHA_V2

    def __init__(self, grounder: Grounder):
        self.grounder = grounder
        self._header_cache: dict[str, tuple[str | None, bool, str]] = {}

    def _dbg(self, img, tag: str):
        if os.getenv("DEBUG") == "1":
            self._dbg_n = getattr(self, "_dbg_n", 0) + 1
            Path("runs/debug").mkdir(parents=True, exist_ok=True)
            img.save(f"runs/debug/rv2_{self._dbg_n:03d}_{tag}.png")

    # ---------- checkbox ----------
    def _click_checkbox(self, browser) -> bool:
        img = browser.screenshot()
        boxes = self.grounder.locate(img, "I'm not a robot")
        if not boxes:
            return False
        t = boxes[0]
        cy = int(t.center[1])
        a = np.asarray(img).astype(int)
        # mergem spre stânga de la text până dăm de marginea gri a pătratului
        x = int(t.x1) - 3
        while x > t.x1 - 60 and a[cy, x].mean() > 200:
            x -= 1
        cx = x - 13 if x > t.x1 - 60 else t.x1 - 26
        browser.click(cx, cy)
        return True

    # ---------- challenge ----------
    def _read_header(self, img, L: Layout) -> tuple[str | None, bool, str]:
        crop = img.crop(L.header.as_tuple())
        key = hashlib.md5(crop.tobytes()).hexdigest()
        if key not in self._header_cache:
            raw = self.grounder.ask(crop, HEADER_PROMPT, max_tokens=48)
            self._header_cache[key] = (*_parse_header(raw), raw)
        return self._header_cache[key]

    def _classify(self, img, L: Layout, idx: list[int], target: str, relax: bool = False) -> list[int]:
        """Tile-urile pozitive dintre `idx`. relax=True (Google a zis „select all matching”):
        praguri de 3× mai mici și măcar cel mai probabil tile — știm sigur că mai e cel puțin unul."""
        if not idx:
            return []
        tiles = L.tiles()
        k = 3 if relax else 1
        if L.n == 4 and yolo.supports(target):
            # o singură poză tăiată: masca de segmentare spune ce pătrățele ating obiectul
            frac = yolo.grid_mask_fraction(img.crop(L.grid.as_tuple()), L.n, target)
            score = [frac[i] for i in idx]
            pos = [i for i, v in zip(idx, score) if v >= YOLO_MASK_FRAC / k]
        else:
            crops = [img.crop((tiles[i].x1 + 3, tiles[i].y1 + 3, tiles[i].x2 - 3, tiles[i].y2 - 3)) for i in idx]
            clip_p = probs(crops, target)
            if yolo.supports(target):
                # YOLO: precis (0 FP) dar ratează obiecte mici; CLIP strict prinde o parte din ele
                det = yolo.tile_scores(crops, target)
                score = [max(d, c) for d, c in zip(det, clip_p)]
                pos = [i for i, d, c in zip(idx, det, clip_p) if d >= YOLO_CONF / k or c >= CLIP_STRICT / k]
            else:
                score = clip_p
                pos = [i for i, c in zip(idx, clip_p) if c >= CLIP_THRESHOLD[L.n] / k]
        if relax and not pos:
            pos = [idx[int(np.argmax(score))]]
        return pos

    def _wait_stable(self, browser, L: Layout, idx: list[int], timeout: float = 10.0):
        """Așteaptă să se termine fade-in-ul tile-urilor înlocuite: altfel CLIP vede poza veche
        pe jumătate transparentă și o apasă din nou."""
        tiles = L.tiles()
        browser.wait(2.0)
        prev, t0 = None, time.time()
        while time.time() - t0 < timeout:
            img = browser.screenshot()
            a = np.asarray(img).astype(int)
            cur = [a[int(tiles[i].y1):int(tiles[i].y2), int(tiles[i].x1):int(tiles[i].x2)] for i in idx]
            # stabil = nicio schimbare între două capturi și tile-ul nu e (aproape) complet alb
            if prev is not None and all(np.abs(c - q).mean() < 1.0 and c.mean() < 235 for c, q in zip(cur, prev)):
                return img
            prev = cur
            browser.wait(0.8)
        return browser.screenshot()

    def _click_tiles(self, browser, L: Layout, idx: list[int]):
        tiles = L.tiles()
        for i in idx:
            cx, cy = tiles[i].center
            browser.click(cx + random.uniform(-15, 15), cy + random.uniform(-15, 15))
            browser.wait(random.uniform(0.3, 0.7))

    def _round(self, browser, img, L: Layout, log: list) -> str | None:
        """Un challenge: clasifică, dă click, reverifică tile-urile noi, apasă Verify/Skip."""
        target, dynamic, raw = self._read_header(img, L)
        if target is None:
            log.append(f"țintă necunoscută: {raw!r}")
            return "unknown target"
        self._dbg(img, "round")
        a = np.asarray(img)
        todo = [i for i, b in enumerate(L.tiles()) if not _selected(a, b)]
        relax = _error_shown(a, L)
        pos = self._classify(img, L, todo, target, relax=relax)
        log.append(f"{target}{' dyn' if dynamic else ''}{' relax' if relax else ''} {L.n}x{L.n}: {pos}")
        self._click_tiles(browser, L, pos)
        for _ in range(MAX_REFRESH if dynamic else 0):
            if not pos:
                break
            img = self._wait_stable(browser, L, pos)
            self._dbg(img, "refresh")
            pos = self._classify(img, L, pos, target)
            log.append(f"  noi: {pos}")
            self._click_tiles(browser, L, pos)
        browser.wait(0.8)
        img = browser.screenshot()
        self._dbg(img, "verify")
        L2 = find_layout(img) or L
        if L2.button is not None:
            browser.click(*L2.button.center)
        else:  # butonul („Skip” când nu e nimic de selectat) stă mereu în dreapta-jos, sub grilă
            g, W = L2.grid, L2.grid.width
            browser.click(g.x2 - 0.12 * W, g.y2 + 0.11 * W)
        return None

    def solve(self, browser, det: Detection) -> SolveResult:
        t0, steps, log = time.time(), 0, []
        if not self._click_checkbox(browser):
            return SolveResult(success=False, steps=1, error="checkbox 'I'm not a robot' not found")
        steps += 1
        browser.wait(3.0)
        for _ in range(MAX_ROUNDS):
            if time.time() - t0 > TIME_BUDGET:
                break
            img = browser.screenshot()
            L = find_layout(img)
            if L is not None and fit_in_view(browser, L, img):  # butonul era sub marginea ecranului
                img = browser.screenshot()
                L = find_layout(img)
            if L is None:
                break  # bifă verde sau challenge închis
            steps += 1
            err = self._round(browser, img, L, log)
            if err == "unknown target":  # sărim peste challenge-ul pe care nu-l știm: reîncarcă (iconița ↻)
                browser.click(L.grid.x1 + 22, L.grid.y2 + 38)
            elif err:
                return SolveResult(success=False, answer=log, steps=steps, error=err)
            browser.wait(3.0)
        if find_layout(browser.screenshot()) is not None:
            return SolveResult(success=False, answer=log, steps=steps, error="challenge not solved")
        if not click_label(browser, self.grounder, "Check"):
            return SolveResult(success=False, answer=log, steps=steps, error="'Check' button not found")
        browser.wait(2.0)
        return SolveResult(success=False, answer=log, steps=steps + 1)  # verdictul îl dă verifier-ul
