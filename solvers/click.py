"""Click Captcha: "Select in this order:" + iconițe mici → click pe aceleași iconițe în poză → Check.

Pozițiile vin doar din pixelii screenshot-ului (perception/click_icons.py, OpenCV clasic):
Qwen-VL nu recunoaște iconițele de ~15px din bandă, deci nu-l folosim pentru potrivire;
îl folosim doar pentru butonul Check (ca la celelalte solvere).
"""
import numpy as np

from core.types import CaptchaType, Detection, Grounder, SolveResult, Solver
from perception.click_icons import solve_positions
from solvers.base import click_label


class ClickSolver(Solver):
    type = CaptchaType.CLICK

    def __init__(self, grounder: Grounder):
        self.grounder = grounder

    def solve(self, browser, det: Detection) -> SolveResult:
        img = browser.screenshot()
        try:
            pts, info = solve_positions(np.asarray(img.convert("RGB")))
        except ValueError as e:
            return SolveResult(success=False, steps=1, error=str(e))
        for x, y in pts:
            browser.click(x, y)
            browser.wait(0.4)  # pagina pune markerul numerotat; între click-uri lăsăm să se randeze
        if not click_label(browser, self.grounder, "Check"):
            return SolveResult(success=False, answer=pts, steps=1 + len(pts), error="'Check' button not found")
        browser.wait(1.5)
        return SolveResult(success=False, answer={"clicks": pts, "scores": info["scores"]}, steps=2 + len(pts))
