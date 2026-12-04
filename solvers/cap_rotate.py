"""Capability ROTATE: adu imaginea dintr-un widget rotativ în poziția dreaptă, apoi trimite.

Universal (orice site) — totul din pixeli, niciodată DOM:
1. Găsim widget-ul din screenshot: HoughCircles pentru cerc + cele două săgeți
   (pete întunecate stânga/dreapta). Dacă `ch.region` e dat, căutăm doar acolo.
2. Un click de probă pe săgeata stângă; comparând discul înainte/după măsurăm
   pasul per-click ȘI sensul (grade orar). NU hardcodăm unghiul.
3. CLIP ViT-L/14 zero-shot (open-weights, local) alege rotirea (multiplu de pas)
   care arată „drept”.
4. Click pe săgeata care ajunge acolo din mai puține click-uri, apoi submit
   (eticheta din `ch.submit_label`, altfel „Check”/„Verify”/„Submit”).

Refolosește logica din `solvers/rotate.py` + `perception/rotate_angle.py`.
Notă memorie: CLIP ViT-L/14 ocupă ~1.7 GB; rulează testele sub `gpu_lock`.
"""
from __future__ import annotations

from core.types import BBox, Grounder, SolveResult
from agent.capabilities import Capability, Challenge, Family
from perception.rotate_angle import Widget, best_angle, disc, find_widget, measure_delta
from solvers.base import click_label

SUBMIT_LABELS = ("Check", "Verify", "Submit")


def _offset_widget(w: Widget, dx: float, dy: float) -> Widget:
    """Translatează un widget găsit într-un crop înapoi în coordonate de screenshot."""
    def off(p):
        return None if p is None else (p[0] + dx, p[1] + dy)
    return Widget(w.cx + dx, w.cy + dy, w.r, off(w.left), off(w.right))


def _find_widget_abs(img, region: BBox | None, pad: int = 40) -> Widget | None:
    """Widget în coordonate absolute de screenshot. Dacă `region` e dat, căutăm doar
    în zona ei (cu puțin pad), ca să mergem pe layout-uri cu mai multe cercuri pe pagină."""
    if region is None:
        return find_widget(img)
    x1 = max(0, int(region.x1) - pad)
    y1 = max(0, int(region.y1) - pad)
    x2 = min(img.width, int(region.x2) + pad)
    y2 = min(img.height, int(region.y2) + pad)
    crop = img.crop((x1, y1, x2, y2))
    w = find_widget(crop)
    if w is None:  # fallback: poate regiunea e prea strânsă → încearcă tot ecranul
        return find_widget(img)
    return _offset_widget(w, x1, y1)


def _submit(browser, grounder: Grounder, ch: Challenge) -> str | None:
    """Caută butonul de trimis prin grounding. Întoarce eticheta folosită sau None."""
    labels = []
    if ch.submit_label:
        labels.append(ch.submit_label)
    labels += [s for s in SUBMIT_LABELS if s != ch.submit_label]
    for lab in labels:
        if click_label(browser, grounder, lab):
            return lab
    return None


class RotateCapability(Capability):
    family = Family.ROTATE

    def __init__(self, grounder: Grounder):
        self.grounder = grounder

    def solve(self, browser, grounder: Grounder, ch: Challenge) -> SolveResult:
        grounder = grounder or self.grounder
        img = browser.screenshot()
        w = _find_widget_abs(img, ch.region)
        if w is None or w.left is None or w.right is None:
            return SolveResult(success=False, steps=1, error="widget/arrows not found")

        # pasul + sensul: un click de probă pe săgeata stângă, apoi potrivire de pixeli
        before = disc(img, w)
        browser.click(*w.left)
        browser.wait(0.8)  # animația CSS de rotire
        after = disc(browser.screenshot(), w)
        delta = measure_delta(before, after)  # grade orar / click pe săgeata stângă
        if abs(delta) < 5:
            return SolveResult(success=False, steps=2,
                               error=f"click did not rotate image (delta={delta})")
        step = abs(delta)

        # unghiul „drept” pe starea curentă (după click), via CLIP zero-shot
        target, scores = best_angle(after, step=step)
        n_left = round((target if delta > 0 else -target) % 360 / step)
        n_right = round(360 / step) - n_left
        btn, n = (w.left, n_left) if n_left <= n_right else (w.right, n_right)
        for _ in range(n):
            browser.click(*btn)
            browser.wait(0.35)
        browser.wait(0.6)

        used = _submit(browser, grounder, ch)
        if used is None:
            return SolveResult(success=False, answer=target, steps=3 + n,
                               error="submit button not found")
        browser.wait(1.5)
        answer = {"target_deg": round(target), "step_deg": round(delta, 1),
                  "clicks": n, "submit": used}
        # verdictul REAL îl dă orchestratorul prin verifier.advanced()
        return SolveResult(success=False, answer=answer, steps=4 + n)
