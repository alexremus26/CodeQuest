"""Cloudflare Turnstile: widget cu checkbox „Verify you are human” într-un iframe.

Pași: găsim eticheta prin Qwen-VL → click pe pătratul din stânga ei → urmărim pe
pixeli bifa verde („Success!”) → apăsăm „Check”. Fără stealth / spoofing de fingerprint.
"""
import numpy as np

from core.types import BBox, CaptchaType, Detection, Grounder, SolveResult, Solver
from solvers.base import click_label

LABEL = "Verify you are human"
SUCCESS = "Success!"


def _green_ratio(img, box: BBox) -> float:
    """Proporția de pixeli verde-închis (bifa de succes) în zona widget-ului."""
    a = np.asarray(img.crop(box.as_tuple()), dtype=np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    # verde saturat: exclude fundalul turcoaz al paginii (b mare) și butonul lime (r mare)
    mask = (g > 100) & (g - r > 50) & (g - b > 30)
    return float(mask.mean())


class TurnstileSolver(Solver):
    type = CaptchaType.TURNSTILE

    def __init__(self, grounder: Grounder, timeout: float = 20.0):
        self.grounder = grounder
        self.timeout = timeout

    def _widget_area(self, label: BBox, img) -> BBox:
        # bifa/checkbox-ul stau la stânga etichetei, în același rând
        return BBox(max(0, label.x1 - 45), max(0, label.y1 - 20),
                    min(img.width, label.x1 + 160), min(img.height, label.y2 + 20))

    def _wait_success(self, browser, area: BBox) -> bool:
        waited = 0.0
        while waited < self.timeout:
            if _green_ratio(browser.screenshot(), area) > 0.02:
                return True
            browser.wait(0.5)
            waited += 0.5
        return False

    def solve(self, browser, det: Detection) -> SolveResult:
        steps = 0
        label = None
        # widget-ul se randează după câteva secunde (scriptul Cloudflare se încarcă asincron)
        for _ in range(3):
            browser.wait(1.5)
            img = browser.screenshot()
            steps += 1
            boxes = self.grounder.locate(img, LABEL)
            if boxes:
                label = boxes[0]
                break
            if self.grounder.locate(img, SUCCESS):  # a trecut singur, fără interacțiune
                label = None
                break
        else:
            return SolveResult(success=False, steps=steps, error="Turnstile widget not found")

        answer = "auto-pass"
        if label is not None:
            area = self._widget_area(label, img)
            # pătratul checkbox-ului (~22px) e la ~20px stânga de începutul textului
            cx, cy = label.x1 - max(18.0, 1.2 * label.height), label.center[1]
            browser.click(cx, cy)
            steps += 1
            answer = "clicked"
            if not self._wait_success(browser, area):
                return SolveResult(success=False, answer=answer, steps=steps,
                                   error="no success mark after checkbox click")

        if not click_label(browser, self.grounder, "Check"):
            return SolveResult(success=False, answer=answer, steps=steps + 1, error="'Check' button not found")
        browser.wait(2.0)
        return SolveResult(success=False, answer=answer, steps=steps + 1)  # verdictul îl dă verifier-ul
