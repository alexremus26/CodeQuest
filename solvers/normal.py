"""Normal Captcha: imagine cu text distorsionat → OCR → scrie răspunsul → Check.

OCR: alternează Qwen-VL (prima încercare) și CRNN-ul echipei (reîncercarea);
pe stilul 2captcha CRNN-ul dă 0/5, Qwen + margine albă îl citește corect.
"""
from functools import lru_cache

from PIL import ImageOps

from core.types import CaptchaType, Detection, Grounder, SolveResult, Solver
from solvers.base import click_label

READ_PROMPT = "Read the distorted CAPTCHA text in this image. Output only the characters, nothing else."


@lru_cache(maxsize=1)
def _crnn():
    from perception.ocr import OCR

    return OCR("weights/ocr.pt")


class NormalSolver(Solver):
    type = CaptchaType.NORMAL

    def __init__(self, grounder: Grounder):
        self.grounder = grounder

    def _locate(self, img, what: str):
        find = getattr(self.grounder, "locate_region", self.grounder.locate)
        boxes = find(img, what)
        return boxes[0] if boxes else None

    def read(self, crop) -> tuple[str, str]:
        """Întoarce (text, ocr_folosit). Alternează Qwen / CRNN la fiecare reîncercare:
        clasificatorul vede și imaginea 2captcha ca 'classic_character', deci nu poate alege OCR-ul."""
        self._calls = getattr(self, "_calls", 0) + 1
        if self._calls % 2 == 0 or not hasattr(self.grounder, "ask"):
            return _crnn().read(crop), "crnn"
        # marginea albă e necesară: fără ea Qwen citește "N9H5K" în loc de "W9H5K"
        text = self.grounder.ask(ImageOps.expand(crop, border=40, fill="white"), READ_PROMPT, max_tokens=16)
        return "".join(text.split()), "qwen"

    def solve(self, browser, det: Detection) -> SolveResult:
        img = browser.screenshot()
        box = self._locate(img, "distorted CAPTCHA text image")
        if box is None:
            return SolveResult(success=False, steps=1, error="captcha image not found")
        text, engine = self.read(img.crop(box.as_tuple()))
        if not text:
            return SolveResult(success=False, steps=2, error=f"{engine}: empty read")

        field = self._locate(img, "text input field")
        if field is None:
            return SolveResult(success=False, answer=text, steps=2, error="input field not found")
        browser.click(*field.center)
        browser.type(text)
        if not click_label(browser, self.grounder, "Check"):
            return SolveResult(success=False, answer=text, steps=4, error="'Check' button not found")
        browser.wait(1.5)
        return SolveResult(success=False, answer=f"{text} ({engine})", steps=4)  # verdictul îl dă verifier-ul
