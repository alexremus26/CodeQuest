"""Capability CLICK_ORDER: „click pe iconițe în această ordine” → le găsim în poză, click, submit.

Universal (orice site) — pozițiile vin DOAR din pixelii screenshot-ului
(`perception/click_icons.py`, OpenCV clasic), niciodată din DOM:
1. Găsim fotografia (pătrat gri, texturat) din pixeli; dacă `ch.region` e dat,
   căutăm doar în zona ei (cu offset înapoi în coordonate de ecran).
2. Segmentăm iconițele din banda de instrucțiuni (ordonate stânga→dreapta).
3. Potrivire multi-scală / multi-rotație (template matching NCC) a fiecărei
   iconițe în poză; asignare unu-la-unu prin permutarea cu scor total maxim.
4. Click pe puncte în ordinea instrucțiunii, apoi submit (`ch.submit_label`,
   altfel „Check”/„Verify”/„Submit”).

Refolosește logica din `solvers/click.py` + `perception/click_icons.py`.
"""
from __future__ import annotations

import numpy as np

from core.types import BBox, Grounder, SolveResult
from agent.capabilities import Capability, Challenge, Family
from perception.click_icons import solve_positions
from solvers.base import click_label

SUBMIT_LABELS = ("Check", "Verify", "Submit")


def _submit(browser, grounder: Grounder, ch: Challenge) -> str | None:
    labels = []
    if ch.submit_label:
        labels.append(ch.submit_label)
    labels += [s for s in SUBMIT_LABELS if s != ch.submit_label]
    for lab in labels:
        if click_label(browser, grounder, lab):
            return lab
    return None


def _positions(img, region: BBox | None, pad: int = 20):
    """Punctele de click (coordonate absolute de ecran) + info. Dacă `region` e dat,
    rulăm pe crop-ul ei și translatăm punctele înapoi."""
    rgb = np.asarray(img.convert("RGB"))
    if region is None:
        return solve_positions(rgb)
    x1 = max(0, int(region.x1) - pad)
    y1 = max(0, int(region.y1) - pad)
    x2 = min(img.width, int(region.x2) + pad)
    y2 = min(img.height, int(region.y2) + pad)
    sub = rgb[y1:y2, x1:x2]
    try:
        pts, info = solve_positions(sub)
    except ValueError:  # fallback: regiunea prea strânsă → încearcă tot ecranul
        return solve_positions(rgb)
    pts = [(x + x1, y + y1) for x, y in pts]
    return pts, info


class ClickOrderCapability(Capability):
    family = Family.CLICK_ORDER

    def __init__(self, grounder: Grounder):
        self.grounder = grounder

    def solve(self, browser, grounder: Grounder, ch: Challenge) -> SolveResult:
        grounder = grounder or self.grounder
        img = browser.screenshot()
        try:
            pts, info = _positions(img, ch.region)
        except ValueError as e:
            return SolveResult(success=False, steps=1, error=str(e))
        if not pts:
            return SolveResult(success=False, steps=1, error="no click positions found")

        for x, y in pts:
            browser.click(x, y)
            browser.wait(0.4)  # pagina pune markerul numerotat; lăsăm să se randeze

        used = _submit(browser, grounder, ch)
        if used is None:
            return SolveResult(success=False, answer={"clicks": pts}, steps=1 + len(pts),
                               error="submit button not found")
        browser.wait(1.5)
        answer = {"clicks": pts, "scores": info.get("scores"), "submit": used}
        # verdictul REAL îl dă orchestratorul prin verifier.advanced()
        return SolveResult(success=False, answer=answer, steps=2 + len(pts))
