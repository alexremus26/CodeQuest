"""Capability universală TEXT: citește text distorsionat dintr-o imagine, îl scrie, trimite.

O singură logică pentru ORICE site cu text distorsionat de scris:
  2captcha /demo/normal, 2captcha /demo/mtcaptcha, neal.fun „Wiggles”, și orice site nou.

Reunește logica celor trei solvere per-site:
- `solvers/normal.py`          — OCR Qwen-VL cu margine albă de 40px; CRNN ca alternativă.
- `solvers/mtcaptcha.py`       — widget-ul validează singur asincron în iframe; reîncercăm în
                                  același widget până apare bifa verde, apoi apăsăm butonul de pe pagină.
                                  Qwen întoarce uneori litere chirilice vizual identice → le mapăm.
- `solvers/web_agent._do_wiggles` — text albastru peste linii roșii „wiggle”: izolăm canalul
                                  albastru (scoatem roșul) înainte de OCR.

Totul prin pixeli/grounding, fără DOM, doar modele locale open-weights.
Succesul REAL îl decide orchestratorul (`agent.verifier.advanced`) — aici doar executăm acțiunea
și întoarcem un SolveResult informativ (textul citit + motorul folosit).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps

from agent.capabilities import Capability, Challenge, Family
from core.types import BBox, Grounder, SolveResult
from solvers.base import click_label

# Qwen răspunde uneori cu litere chirilice vizual identice (ex. „ксър” pentru „kCbP”) — le mapăm la latină.
_CYR = str.maketrans("АВЕКМНОРСТХУЬаеокрсхуъьІі", "ABEKMHOPCTXYbaeokpcxybbIi")

# Prompturi alternate: Qwen temperatura 0 dă același rezultat pe aceeași imagine, deci la reîncercare
# în ACELAȘI widget (MTCaptcha, când nu refreshează) schimbăm promptul ca să variem citirea.
PROMPTS = (
    "Read the distorted CAPTCHA text in this image. Output only the characters, nothing else.",
    "This CAPTCHA image contains 4 to 6 letters or digits, upper and lower case. Ignore the background "
    "picture and any lines or dark shapes. Output only the characters exactly, preserving case.",
)
# Promptul pentru stilul neal Wiggles (după izolarea albastrului rămâne text negru pe alb).
WIGGLE_PROMPT = "Read the text. Output only the letters/digits."

SUBMIT_LABELS = ("Check", "Verify", "Submit")
MAX_TRIES = 4


@lru_cache(maxsize=1)
def _crnn():
    """CRNN+CTC al echipei (weights/ocr.pt). Alternativă când Qwen nu e disponibil sau întoarce gol.
    Pe stilul 2captcha/MTCaptcha dă slab (0/5..0/12 pe imagini reale), de aceea e doar plasa de siguranță."""
    from perception.ocr import OCR

    return OCR("weights/ocr.pt")


def _clean(text: str) -> str:
    """Normalizează: chirilic→latin, păstrează doar ASCII alfanumeric, fără spații."""
    return "".join(ch for ch in text.translate(_CYR) if ch.isascii() and ch.isalnum())


def _has_color_noise(crop: Image.Image) -> bool:
    """True dacă imaginea are text colorat peste linii de altă culoare (ex. neal: albastru + linii roșii).
    Pe 2captcha (text gri/negru pe fundal deschis) nu se declanșează."""
    a = np.asarray(crop.convert("RGB")).astype(int)
    r, _, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    red_dom = ((r - b > 25) & (r > 80)).mean()
    blue_dom = ((b - r > 25) & (b > 80)).mean()
    return red_dom > 0.01 and blue_dom > 0.01


def _isolate_blue(crop: Image.Image) -> Image.Image:
    """Izolează textul albastru scoțând liniile roșii (stil neal Wiggles) → text negru pe alb, margine albă."""
    a = np.asarray(crop.convert("RGB")).astype(int)
    mask = ((a[:, :, 2] - a[:, :, 0] > 25) & (a[:, :, 2] > 80)).astype("uint8") * 255
    clean = Image.fromarray(255 - mask).convert("RGB")
    return ImageOps.expand(clean, border=40, fill="white")


def _diff(a, b) -> float:
    return float(np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16)).mean())


def _green_check(img, field: BBox, right: float) -> bool:
    """MTCaptcha: bifa verde apare în locul iconiței refresh, la capătul rândului câmpului.
    Box-ul câmpului de la Qwen acoperă uneori doar placeholder-ul, deci banda merge până la `right`."""
    x1, y1, x2, y2 = field.as_tuple()
    right = max(right, x2)
    band = np.asarray(img.crop((x1, y1, int(right), y2)), np.int16)
    if band.size == 0:
        return False
    r, g, b = band[..., 0], band[..., 1], band[..., 2]
    return int(((g > 150) & (r < 100) & (b < 100)).sum()) > 15


class TextCapability(Capability):
    """Familia TEXT: imagine cu text distorsionat → OCR → scrie în câmp → buton de trimis."""

    family = Family.TEXT

    def __init__(self, grounder: Grounder):
        self.grounder = grounder

    # ---------- localizare (grounding, fără DOM) ----------
    def _locate(self, grounder, img, what: str):
        find = getattr(grounder, "locate_region", grounder.locate)
        boxes = find(img, what)
        return boxes[0] if boxes else None

    def _find_image_box(self, grounder, img, ch: Challenge, field: BBox | None) -> BBox | None:
        """Zona imaginii cu text: ch.region → grounding → crop deasupra câmpului (ca la neal)."""
        if ch.region is not None:
            return ch.region
        for q in ("distorted CAPTCHA text image", "distorted text image", "the captcha text image"):
            box = self._locate(grounder, img, q)
            if box is not None:
                return box
        if field is not None:  # ultima soluție: banda de deasupra câmpului de răspuns (stil neal Wiggles)
            return BBox(field.x1, max(0.0, field.y1 - 220), field.x2, max(1.0, field.y1 - 10))
        return None

    def _find_field(self, grounder, img) -> BBox | None:
        for q in ("text input field", "Answer", "the answer input box"):
            box = self._locate(grounder, img, q)
            if box is not None:
                return box
        return None

    # ---------- OCR ----------
    def _read(self, grounder, crop: Image.Image, attempt: int) -> tuple[str, str]:
        """(text, motor). Qwen-VL cu margine albă (primar); CRNN când Qwen lipsește sau întoarce gol.
        Aplică izolarea canalului albastru când imaginea are linii colorate de zgomot (neal Wiggles).
        Marginea albă e necesară: fără ea Qwen citește „N9H5K” în loc de „W9H5K”."""
        noisy = _has_color_noise(crop)
        if not hasattr(grounder, "ask"):
            return _clean(_crnn().read(_isolate_blue(crop) if noisy else crop)), "crnn"
        if noisy:
            text = grounder.ask(_isolate_blue(crop), WIGGLE_PROMPT, max_tokens=16)
            engine = "qwen-wiggle"
        else:
            prompt = PROMPTS[attempt % len(PROMPTS)]
            text = grounder.ask(ImageOps.expand(crop, border=40, fill="white"), prompt, max_tokens=16)
            engine = f"qwen-p{attempt % len(PROMPTS) + 1}"
        cleaned = _clean(text)
        if not cleaned:  # alternativă: CRNN-ul echipei
            return _clean(_crnn().read(crop)), "crnn"
        return cleaned, engine

    # ---------- submit ----------
    def _submit(self, browser, grounder, ch: Challenge) -> str | None:
        labels = []
        if ch.submit_label:
            labels.append(ch.submit_label)
        labels += [l for l in SUBMIT_LABELS if l != ch.submit_label]
        for lab in labels:
            if click_label(browser, grounder, lab):
                return lab
        return None

    # ---------- solve ----------
    def solve(self, browser, grounder: Grounder, ch: Challenge) -> SolveResult:
        grounder = grounder or self.grounder
        img = browser.screenshot()
        field = self._find_field(grounder, img)
        box = self._find_image_box(grounder, img, ch, field)
        if box is None:
            return SolveResult(success=False, steps=1, error="captcha text image not found")
        if field is None:
            return SolveResult(success=False, steps=1, error="input field not found")

        # iconița refresh (~15px, Qwen n-o vede) e la capătul din dreapta al imaginii (MTCaptcha)
        refresh = (box.x2 - 19, (field.y1 + field.y2) / 2)
        steps, tried = 2, []
        for attempt in range(MAX_TRIES):
            crop = img.crop(box.as_tuple())
            text, engine = self._read(grounder, crop, attempt)
            tried.append(f"{text or '∅'}({engine})")
            steps += 1
            if len(text) < 3:  # citire prea scurtă: cere imagine nouă (MTCaptcha) și reîncearcă
                browser.click(*refresh)
                browser.wait(2.0)
                img = browser.screenshot()
                steps += 1
                continue

            browser.click(*field.center)
            browser.type(text)
            browser.wait(2.5)  # MTCaptcha validează asincron în iframe
            img = browser.screenshot()
            steps += 2

            # MTCaptcha: bifă verde = validat → apasă butonul de pe pagină și gata
            if _green_check(img, field, box.x2):
                lab = self._submit(browser, grounder, ch)
                browser.wait(1.5)
                return SolveResult(success=False, steps=steps + 1,
                                   answer=f"{text} ({engine}, green-check, try {attempt + 1})",
                                   error=None if lab else "submit button not found")

            # imaginea s-a schimbat singură = MTCaptcha a respins (text greșit) → reîncearcă pe noua imagine
            if _diff(crop, img.crop(box.as_tuple())) >= 8:
                continue

            # fără auto-validare (captcha „Normal” clasic): trimite și lasă verificatorul să decidă
            lab = self._submit(browser, grounder, ch)
            browser.wait(1.5)
            from agent import verifier
            verdict = verifier.check(browser)  # mesaj explicit pe pagină (2captcha), dacă există
            if verdict is not None or lab:
                return SolveResult(success=False, steps=steps + 1,
                                   answer=f"{text} ({engine}, submitted via {lab}, try {attempt + 1})",
                                   error=None if lab else "submit button not found")
            # niciun mesaj și nicio schimbare: cere imagine nouă și mai încearcă
            for _ in range(len(text) + 2):
                browser.press("Backspace")
            browser.click(*refresh)
            browser.wait(2.0)
            img = browser.screenshot()
            steps += 1

        return SolveResult(success=False, steps=steps, answer=" ".join(tried),
                           error="no success after retries")
