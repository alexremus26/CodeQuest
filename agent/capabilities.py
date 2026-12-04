"""Contractul universal: provocările sunt pe FAMILII (nu pe site). CONTRACT — nu se schimbă fără acordul echipei.

Un agent universal: detect(familie) → capability.solve() → verificare. Merge pe orice site.
Familiile acoperă 2captcha, neal.fun și orice site nou cu aceleași tipuri de provocări.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from core.types import BBox, Grounder, SolveResult


class Family:
    TEXT = "text"              # text distorsionat de scris (Normal, MTCaptcha, neal Wiggles)
    IMAGE_GRID = "image_grid"  # „select all squares with X” (reCAPTCHA v2, neal Stop Signs/Vegetables)
    CHECKBOX = "checkbox"      # „I'm not a robot” / Turnstile
    ROTATE = "rotate"          # rotește imaginea până e dreaptă (Rotate, neal Rotation)
    CLICK_ORDER = "click_order"  # click pe iconițe într-o ordine (Click captcha)
    PASSIVE = "passive"        # fără provocare vizibilă, doar un buton (reCAPTCHA v3)
    QUESTION = "question"      # întrebare în text de răspuns (Text Captcha: „If tomorrow is…?”)
    UNKNOWN = "unknown"


@dataclass
class Challenge:
    """Ce a detectat agentul pe ecran. `target` = obiectul de selectat/scris, când are sens."""
    family: str
    target: str | None = None
    region: BBox | None = None      # zona provocării (crop pentru solvere/OCR)
    submit_label: str | None = None  # textul butonului de trimis (Check/Verify/Submit), dacă se știe
    conf: float = 0.0
    extra: dict = field(default_factory=dict)


class Capability(ABC):
    """O familie de provocări. Nu știe pe ce site e — primește browser, grounder și Challenge."""
    family: str

    @abstractmethod
    def solve(self, browser, grounder: Grounder, ch: Challenge) -> SolveResult: ...


class QuestionCapability(Capability):
    """Întrebare text → LLM local răspunde → scrie → trimite. Refolosește solvers/text.py (5/5 pe 2captcha)."""
    family = Family.QUESTION

    def __init__(self, grounder: Grounder):
        from solvers.text import TextSolver
        self._s = TextSolver(grounder)

    def solve(self, browser, grounder, ch):
        from core.types import CaptchaType, Detection
        return self._s.solve(browser, Detection(CaptchaType.TEXT, ch.region, ch.conf))


# registry familie → capability, umplut de init_capabilities()
CAPABILITIES: dict[str, Capability] = {}


def register(cap: Capability) -> None:
    CAPABILITIES[cap.family] = cap


def get(family: str) -> Capability | None:
    return CAPABILITIES.get(family)


def init_capabilities(grounder: Grounder) -> None:
    """Înregistrează toate capabilitățile. Fiecare agent își adaugă aici familia lui."""
    from solvers.cap_checkbox import CheckboxCapability
    from solvers.cap_image_grid import ImageGridCapability
    from solvers.cap_passive import PassiveCapability
    from solvers.cap_rotate import RotateCapability
    from solvers.cap_text import TextCapability

    for cap in (TextCapability(grounder), ImageGridCapability(grounder),
                CheckboxCapability(grounder), RotateCapability(grounder),
                PassiveCapability(grounder)):
        register(cap)
    register(QuestionCapability(grounder))
    try:  # click_order e opțional (cel mai fragil)
        from solvers.cap_click_order import ClickOrderCapability
        register(ClickOrderCapability(grounder))
    except Exception:
        pass
