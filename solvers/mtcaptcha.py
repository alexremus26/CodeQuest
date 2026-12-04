"""MTCaptcha: imagine cu text distorsionat într-un iframe → OCR → scrie în câmpul din iframe → Check.

Observat pe demo: widget-ul validează singur textul imediat ce are lungimea corectă
(fără Enter). Succes = bifă verde + „Verified Successfully”; greșit = imagine nouă și câmp golit;
prea scurt = „Characters missing” și textul rămâne în câmp. Validarea NU ține cont de majuscule.
Deci reîncercăm în același widget până apare bifa verde, apoi apăsăm Check pe pagină.
"""
from functools import lru_cache

import numpy as np
from PIL import ImageOps

from core.types import BBox, CaptchaType, Detection, Grounder, SolveResult, Solver
from solvers.base import click_label

PROMPTS = (
    "Read the distorted CAPTCHA text in this image. Output only the characters, nothing else.",
    "This CAPTCHA image contains 4 to 6 letters or digits, upper and lower case. Ignore the background "
    "picture and the dark ellipse. Output only the characters exactly, preserving case.",
)
# Qwen răspunde uneori cu litere chirilice care arată la fel (ex. „ксър” pentru „kCbP”)
_CYR = str.maketrans("АВЕКМНОРСТХУЬаеокрсхуъьІі", "ABEKMHOPCTXYbaeokpcxybbIi")
MAX_TRIES = 5


@lru_cache(maxsize=1)
def _crnn():
    from perception.ocr import OCR

    return OCR("weights/ocr.pt")


def _clean(text: str) -> str:
    return "".join(ch for ch in text.translate(_CYR) if ch.isascii() and ch.isalnum())


def _diff(a, b) -> float:
    return float(np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16)).mean())


def _green_check(img, field: BBox, right: float) -> bool:
    """Bifa verde apare în locul iconiței refresh, la capătul rândului câmpului. Box-ul câmpului de la Qwen
    acoperă uneori doar placeholder-ul, deci banda merge până la marginea dreaptă a imaginii (`right`)."""
    x1, y1, _, y2 = field.as_tuple()
    band = np.asarray(img.crop((x1, y1, right, y2)), np.int16)
    r, g, b = band[..., 0], band[..., 1], band[..., 2]
    return int(((g > 150) & (r < 100) & (b < 100)).sum()) > 15


class MTCaptchaSolver(Solver):
    type = CaptchaType.MTCAPTCHA

    def __init__(self, grounder: Grounder):
        self.grounder = grounder

    def _locate(self, img, what: str):
        find = getattr(self.grounder, "locate_region", self.grounder.locate)
        boxes = find(img, what)
        return boxes[0] if boxes else None

    def read(self, crop, attempt: int) -> tuple[str, str]:
        """Qwen-VL cu margine albă, alternând două prompturi. CRNN-ul echipei doar dacă grounder-ul n-are `ask`:
        pe 12 imagini MTCaptcha reale a dat 0/12 (ieșire fără legătură, ex. „zzz42zs”)."""
        if not hasattr(self.grounder, "ask"):
            return _clean(_crnn().read(crop)), "crnn"
        prompt = PROMPTS[attempt % len(PROMPTS)]
        text = self.grounder.ask(ImageOps.expand(crop, border=40, fill="white"), prompt, max_tokens=16)
        return _clean(text), f"qwen-p{attempt % len(PROMPTS) + 1}"

    def solve(self, browser, det: Detection) -> SolveResult:
        img = browser.screenshot()
        box = self._locate(img, "distorted CAPTCHA text image")
        if box is None:
            return SolveResult(success=False, steps=1, error="captcha image not found")
        field = self._locate(img, "text input field")
        if field is None:
            return SolveResult(success=False, steps=2, error="input field not found")

        # iconița refresh (~15px, Qwen n-o vede) stă la capătul din dreapta al rândului câmpului,
        # aliniată cu marginea dreaptă a imaginii → o poziționăm din cele două box-uri găsite
        refresh = (box.x2 - 19, (field.y1 + field.y2) / 2)
        steps, tried = 2, []
        for attempt in range(MAX_TRIES):
            crop = img.crop(box.as_tuple())
            text, engine = self.read(crop, attempt)
            tried.append(f"{text}({engine})")
            steps += 1
            if len(text) >= 4:  # textul are 4–6 caractere; mai scurt sigur nu validează
                browser.click(*field.center)
                browser.type(text)
                browser.wait(2.5)  # widget-ul validează asincron în iframe
                img = browser.screenshot()
                steps += 2
                # imagine nouă = răspuns greșit, MTCaptcha a reîncărcat → reîncearcă
                if _diff(crop, img.crop(box.as_tuple())) >= 8:
                    continue
                # imaginea NU s-a schimbat = text acceptat (bifa verde) sau complet:
                # apăsăm Check indiferent dacă prindem verdele (detecția pe pixeli e nesigură),
                # verifier-ul decide dacă a trecut cu adevărat
                green = _green_check(img, field, box.x2)
                if not click_label(browser, self.grounder, "Check"):
                    return SolveResult(success=False, answer=text, steps=steps, error="'Check' button not found")
                browser.wait(1.5)
                return SolveResult(success=False, answer=f"{text} ({engine}, try {attempt + 1}, green={green})", steps=steps + 1)
            # recitirea aceleiași imagini dă același rezultat (temperatură 0) → cerem imagine nouă
            browser.click(*refresh)
            browser.wait(2.0)
            img = browser.screenshot()
            steps += 1
        return SolveResult(success=False, answer=" ".join(tried), steps=steps, error="no green check after retries")
