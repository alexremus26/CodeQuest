"""Rotate Captcha: imagine rotită într-un cerc + două butoane-săgeată → o aducem drept → Check.

Pași (totul din screenshot, fără DOM):
1. HoughCircles găsește cercul; săgețile = pete întunecate în stânga/dreapta lui.
2. Un click de probă pe săgeata din stânga; comparând crop-ul înainte/după aflăm pasul și sensul.
3. CLIP ViT-L/14 zero-shot alege rotirea (multiplu de pas) care arată „drept”.
4. Click pe săgeata care ajunge acolo din mai puține click-uri, apoi Check (Qwen găsește textul).
"""
from core.types import CaptchaType, Detection, Grounder, SolveResult, Solver
from perception.rotate_angle import best_angle, disc, find_widget, measure_delta
from solvers.base import click_label


class RotateSolver(Solver):
    type = CaptchaType.ROTATE

    def __init__(self, grounder: Grounder):
        self.grounder = grounder

    def solve(self, browser, det: Detection) -> SolveResult:
        img = browser.screenshot()
        w = find_widget(img)
        if w is None or w.left is None or w.right is None:
            return SolveResult(success=False, steps=1, error="widget/arrows not found")

        before = disc(img, w)
        browser.click(*w.left)
        browser.wait(0.8)  # animația CSS de rotire
        after = disc(browser.screenshot(), w)
        delta = measure_delta(before, after)  # grade orar per click pe săgeata stângă
        if abs(delta) < 5:
            return SolveResult(success=False, steps=2, error=f"click did not rotate image (delta={delta})")
        step = abs(delta)

        # unghiul îl estimăm pe imaginea de după click (starea curentă)
        target, _ = best_angle(after, step=step)
        n_left = round((target if delta > 0 else -target) % 360 / step)
        n_right = round(360 / step) - n_left
        btn, n = (w.left, n_left) if n_left <= n_right else (w.right, n_right)
        for _ in range(n):
            browser.click(*btn)
            browser.wait(0.35)
        browser.wait(0.6)

        if not click_label(browser, self.grounder, "Check"):
            return SolveResult(success=False, answer=target, steps=3 + n, error="'Check' button not found")
        browser.wait(1.5)
        answer = f"rotit {target:.0f}° orar (pas {delta:+.0f}°/click stânga, {n} click-uri)"
        return SolveResult(success=False, answer=answer, steps=4 + n)  # verdictul îl dă verifier-ul
