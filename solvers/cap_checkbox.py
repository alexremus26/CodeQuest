"""CHECKBOX capability: provocarea „I'm not a robot” / „Verify you are human”, pe ORICE site.

Familia CHECKBOX acoperă Cloudflare Turnstile, reCAPTCHA v2 (pasul checkbox) și orice widget
cu o casetă de bifat lângă o etichetă. Nu știe pe ce site e: primește browser + grounder + Challenge
și acționează doar prin pixeli/grounding (fără DOM).

Logica (mutată din `solvers/turnstile.py` și `solvers/web_agent.py::_do_checkbox`):
  1. găsește eticheta („I'm not a robot” / „Verify you are human”) cu grounding (Qwen-VL);
  2. caseta de bifat e în stânga etichetei, în același rând; Qwen nu vede sigur iconițe ~20px,
     deci calculăm punctul de click dintr-un OFFSET proporțional cu înălțimea etichetei
     (robust la rezoluția browserului live 1280×900, nu doar la screenshot-uri retina);
  3. așteptăm bifa verde numărând pixelii verzi lângă casetă;
  4. dacă există un buton separat de trimis („Check” / „Verify” / „Submit”), îl apăsăm.

Verdictul REAL îl dă `verifier.advanced()` din orchestrator; noi doar executăm și întoarcem
un SolveResult informativ (success rămâne False, ca la celelalte solvere interactive).
"""
from __future__ import annotations

import time

import numpy as np

from agent.capabilities import Capability, Challenge, Family
from core.types import BBox, Grounder, SolveResult
from solvers.base import click_label

# Etichete încercate la rând (prima găsită câștigă). Acoperă Turnstile, reCAPTCHA v2 și variante.
LABELS = (
    "Verify you are human",
    "I'm not a robot",
    "I am not a robot",
    "I'm a human",
    "I am human",
)
SUBMIT_LABELS = ("Check", "Verify", "Submit")
SUCCESS_HINT = "Success!"

# offset = distanța de la începutul textului etichetei până la centrul casetei de bifat.
# Proporțional cu înălțimea etichetei → funcționează la orice zoom/rezoluție (inclusiv 1280×900 live).
OFFSET_K = 1.7       # × înălțimea etichetei
OFFSET_MIN = 28.0    # px, pentru etichete foarte mici (Qwen poate subestima înălțimea)
GREEN_THR = 0.015    # fracția de pixeli verzi care confirmă bifa


def _green_ratio(img, box: BBox) -> float:
    """Proporția de pixeli verde-saturat (bifa de succes) în zona casetei.

    Exclude fundalul turcoaz al paginii (b mare) și butoanele lime (r mare) — vezi turnstile.py."""
    crop = img.crop(box.as_tuple())
    a = np.asarray(crop, dtype=np.int16)
    if a.size == 0:
        return 0.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mask = (g > 100) & (g - r > 50) & (g - b > 30)
    return float(mask.mean())


class CheckboxCapability(Capability):
    family = Family.CHECKBOX

    def __init__(self, grounder: Grounder, timeout: float = 12.0):
        self.grounder = grounder
        self.timeout = timeout

    # ---- grounding ----
    HEADER_FRAC = 0.18  # banda de sus a paginii (titluri/antet) — o casetă de bifat nu stă acolo

    def _find_label(self, browser):
        """Caută eticheta checkbox-ului. Qwen poate HALUCINA un box pentru o etichetă absentă
        (ex. titlul paginii, pe reCAPTCHA interogarea „Verify you are human” nimerea titlul).
        Caseta de bifat pe care o apeși nu e niciodată în banda de antet de sus, deci sărim
        candidații de acolo și-l luăm pe primul din zona de conținut. Întoarce (BBox|None, screenshot)."""
        img = browser.screenshot()
        header_y = self.HEADER_FRAC * img.height
        first = None  # fallback dacă toți candidații sunt sus
        for lbl in LABELS:
            boxes = self.grounder.locate(img, lbl)
            if not boxes:
                continue
            box = boxes[0]
            if first is None:
                first = box
            if box.y1 >= header_y:
                return box, img
        return first, img

    def _checkbox_point(self, label: BBox) -> tuple[float, float]:
        """Centrul casetei de bifat: la stânga începutului textului, pe aceeași linie."""
        off = max(OFFSET_MIN, OFFSET_K * label.height)
        return label.x1 - off, label.center[1]

    def _checkbox_area(self, cx: float, cy: float, label_h: float, img) -> BBox:
        """Zona în care urmărim bifa verde (pătrat în jurul punctului de click)."""
        r = max(24.0, 1.6 * label_h)
        return BBox(max(0, cx - r), max(0, cy - r),
                    min(img.width, cx + r), min(img.height, cy + r))

    def _wait_green(self, browser, area: BBox) -> bool:
        waited = 0.0
        while waited < self.timeout:
            if _green_ratio(browser.screenshot(), area) > GREEN_THR:
                return True
            browser.wait(0.5)
            waited += 0.5
        return False

    def _click_submit(self, browser, grounder, ch: Challenge) -> str | None:
        """Apasă butonul de trimis dacă există (ch.submit_label întâi, apoi lista standard)."""
        tried = []
        if ch.submit_label:
            tried.append(ch.submit_label)
        tried += [l for l in SUBMIT_LABELS if l not in tried]
        for lbl in tried:
            if click_label(browser, grounder, lbl):
                return lbl
        return None

    def solve(self, browser, grounder: Grounder, ch: Challenge) -> SolveResult:
        t0 = time.time()
        steps = 0
        label = None
        img = None
        # Widget-ul se randează asincron (scriptul Cloudflare/Google se încarcă după pagină) → reîncercări.
        for _ in range(4):
            label, img = self._find_label(browser)
            steps += 1
            if label is not None:
                break
            browser.wait(1.5)

        if label is None:
            # Poate a trecut deja singur (Turnstile auto-pass fără interacțiune).
            if grounder.locate(browser.screenshot(), SUCCESS_HINT):
                # totuși, dacă e un buton separat de trimis, îl apăsăm
                self._click_submit(browser, grounder, ch)
                browser.wait(2.0)
                return SolveResult(success=False, answer="auto-pass",
                                   steps=steps, duration=time.time() - t0)
            return SolveResult(success=False, steps=steps,
                               error="checkbox label not found",
                               duration=time.time() - t0)

        cx, cy = self._checkbox_point(label)
        browser.click(cx, cy)
        steps += 1
        answer = "clicked"

        area = self._checkbox_area(cx, cy, label.height, img)
        if self._wait_green(browser, area):
            answer = "clicked+green"

        submitted = self._click_submit(browser, grounder, ch)
        if submitted:
            steps += 1
            answer += f"+{submitted}"
        browser.wait(2.0)
        return SolveResult(success=False, answer=answer, steps=steps,
                           duration=time.time() - t0)
