"""Capability universală IMAGE_GRID: „select all squares with X”, pe ORICE site.

Acoperă 2captcha reCAPTCHA v2 (3×3 dinamic + 4×4 static) ȘI neal.fun „I'm Not a Robot”
(Level 2 Stop Signs, Level 4 Vegetables) cu același cod — doar pixeli + grounding, fără DOM.

Pași (fiecare detaliat în docs/solvers/cap_image_grid.md):
  1. ținta de selectat: ch.target → instrucțiunea citită (ch.extra) → antetul citit cu Qwen-VL;
  2. geometria grilei (antet albastru → grilă pătrată, linii albe → 3×3 / 4×4) din pixeli:
     întâi find_layout (reglat pe Google-blue #1a73e8), apoi neal_layout (cornflower-blue) ca rezervă;
  3. scor per tile: YOLO11-seg pentru clasele COCO (4×4 = fracția măștii de segmentare,
     3×3 = confidența pe tile), CLIP zero-shot pentru restul (ex. „vegetable”, „crosswalk”);
  4. click pe tile-urile pozitive; la „click verify once there are none left” reverifică
     tile-urile înlocuite până nu mai e niciunul pozitiv; apoi apasă Verify (în grilă) și,
     pe fluxul 2captcha, butonul Check care trimite formularul demo.

Succesul REAL îl decide orchestratorul (verifier.advanced); aici întoarcem un SolveResult
informativ (lista de selecții pe fiecare rundă), ca celelalte solvere.
"""
from __future__ import annotations

import time

import numpy as np

from agent.capabilities import Capability, Challenge, Family
from core.types import Grounder, SolveResult
from perception import recaptcha_v2_yolo as yolo
from perception.recaptcha_v2_clip import canonical
from perception.recaptcha_v2_layout import Layout, find_layout, fit_in_view
from solvers.base import click_label
from solvers.recaptcha_v2 import (HEADER_PROMPT, RecaptchaV2Solver, _error_shown,
                                  _parse_header, _selected)
from solvers.web_agent import neal_layout

MAX_ROUNDS = 10       # 2captcha cere adesea 4–6 grile la rând; neal are una per apel
MAX_REFRESH = 6       # cicluri de reverificare a tile-urilor înlocuite („none left”)
TIME_BUDGET = 300.0


class ImageGridCapability(Capability):
    family = Family.IMAGE_GRID

    def __init__(self, grounder: Grounder):
        self.grounder = grounder
        # refolosim scorarea (YOLO/CLIP), reverificarea dinamică și cititul antetului din reCAPTCHA v2
        self._rv2 = RecaptchaV2Solver(grounder)
        self._google = False  # True dacă grila e stil Google (find_layout) → mai apăsăm Check la final

    # ---------- geometrie: merge pe ambele stiluri de antet ----------
    def _layout(self, img) -> Layout | None:
        """Întâi find_layout (Google-blue, strict), apoi neal_layout (cornflower-blue) ca rezervă."""
        L = find_layout(img)
        if L is not None:
            self._google = True
            return L
        return neal_layout(img)

    # ---------- ținta ----------
    def _target_from_challenge(self, ch: Challenge, img, L: Layout | None) -> tuple[str | None, bool]:
        """(țintă canonică, dinamic). Surse, în ordine: ch.target → instrucțiunea deja citită → antet."""
        instr = str((ch.extra or {}).get("instruction", ""))
        dynamic = "none left" in instr.lower()
        if ch.target:
            t = canonical(ch.target)
            if t:
                return t, dynamic
        if instr.strip():
            t, dyn = _parse_header(instr)
            if t:
                return t, dyn
        return self._read_header(img, L)

    def _read_header(self, img, L: Layout | None) -> tuple[str | None, bool]:
        """Citește antetul albastru cu grounder-ul și extrage ținta (ca în reCAPTCHA v2)."""
        if L is None or not hasattr(self.grounder, "ask"):
            return None, False
        raw = self.grounder.ask(img.crop(L.header.as_tuple()), HEADER_PROMPT, max_tokens=48)
        return _parse_header(raw)

    # ---------- butoane ----------
    def _click_verify(self, browser, ch: Challenge, L: Layout | None) -> bool:
        """Verify-ul din grilă: butonul albastru detectat în layout, altfel prin grounding."""
        if L is not None and L.button is not None:
            browser.click(*L.button.center)
            return True
        if L is None:
            labels = ([ch.submit_label] if ch.submit_label else []) + ["Verify", "Check", "Submit"]
            return any(lab and click_label(browser, self.grounder, lab) for lab in labels)
        # fără nimic de selectat butonul devine „Skip” (nu „Verify”); Qwen, întrebat de un text absent,
        # inventează un box → click la întâmplare. Acceptăm DOAR box-uri din banda de sub grilă.
        g, W = L.grid, L.grid.width
        band = (g.x1, g.y2, g.x2, g.y2 + 0.35 * W)
        img = browser.screenshot()
        for lab in ([ch.submit_label] if ch.submit_label else []) + ["Verify", "Skip", "Next", "Submit"]:
            if not lab:
                continue
            for b in self.grounder.locate(img, lab):
                cx, cy = b.center
                if band[0] <= cx <= band[2] and band[1] <= cy <= band[3]:
                    browser.click(cx, cy)
                    return True
        # ultima variantă: butonul stă mereu în dreapta-jos, sub grilă (reCAPTCHA și neal)
        browser.click(g.x2 - 0.12 * W, g.y2 + 0.11 * W)
        return True

    # ---------- o rundă (o grilă) ----------
    def _round(self, browser, img, L: Layout, ch: Challenge, first: bool, log: list) -> str | None:
        # runda 1: luăm ținta din Challenge (hint-uri din detect); rundele următoare: re-citim antetul
        target, dynamic = (self._target_from_challenge(ch, img, L) if first
                           else self._read_header(img, L))
        if not target:
            log.append("țintă necunoscută")
            return "unknown target"
        a = np.asarray(img)
        todo = [i for i, b in enumerate(L.tiles()) if not _selected(a, b)]
        relax = _error_shown(a, L)
        pos = self._rv2._classify(img, L, todo, target, relax=relax)
        log.append(f"{target}{' dyn' if dynamic else ''}{' relax' if relax else ''} {L.n}x{L.n}: {pos}")
        self._rv2._click_tiles(browser, L, pos)
        for _ in range(MAX_REFRESH if dynamic else 0):
            if not pos:
                break
            img = self._rv2._wait_stable(browser, L, pos)
            pos = self._rv2._classify(img, L, pos, target)
            log.append(f"  noi: {pos}")
            self._rv2._click_tiles(browser, L, pos)
        browser.wait(0.8)
        L2 = self._layout(browser.screenshot()) or L
        if not self._click_verify(browser, ch, L2):
            return "verify button not found"
        return None

    # ---------- final (doar fluxul 2captcha) ----------
    def _click_final(self, browser, ch: Challenge) -> None:
        """Pe 2captcha, după bifa verde, formularul demo se trimite cu „Check”.
        Doar pentru stilul Google — pe neal nivelul avansează singur după Verify."""
        if not self._google:
            return
        for lab in ("Check", "Verify", "Submit"):
            if click_label(browser, self.grounder, lab):
                break

    def solve(self, browser, grounder: Grounder, ch: Challenge) -> SolveResult:
        t0, steps, log = time.time(), 0, []
        if self._layout(browser.screenshot()) is None:
            return SolveResult(success=False, steps=0, duration=time.time() - t0,
                               error="image grid not detected in pixels")
        first = True
        for _ in range(MAX_ROUNDS):
            if time.time() - t0 > TIME_BUDGET:
                log.append("time budget depășit")
                break
            img = browser.screenshot()
            L = self._layout(img)
            if L is not None and fit_in_view(browser, L, img):  # butonul era sub marginea ecranului
                img = browser.screenshot()
                L = self._layout(img)
            if L is None:
                break  # grila a dispărut: bifă verde / nivel trecut
            steps += 1
            err = self._round(browser, img, L, ch, first, log)
            first = False
            if err == "unknown target":
                # reîncarcă provocarea (iconița ↻ din colțul stânga-jos al grilei) — doar reCAPTCHA
                browser.click(L.grid.x1 + 22, L.grid.y2 + 38)
            elif err:
                return SolveResult(success=False, answer=log, steps=steps,
                                   duration=time.time() - t0, error=err)
            browser.wait(3.0)
        self._click_final(browser, ch)
        browser.wait(2.0)
        # verdictul REAL îl dă verifier.advanced; aici doar lista de selecții
        return SolveResult(success=False, answer=log, steps=steps + 1, duration=time.time() - t0)
