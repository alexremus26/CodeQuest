"""Contractele comune ale proiectului. NU se modifică fără acordul echipei."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

from PIL.Image import Image

if TYPE_CHECKING:
    from browser.session import Browser


class CaptchaType(str, Enum):
    NORMAL = "normal"
    CLICK = "click"
    ROTATE = "rotate"
    TEXT = "text"
    TURNSTILE = "turnstile"
    RECAPTCHA_V2 = "recaptcha_v2"
    RECAPTCHA_V3 = "recaptcha_v3"
    MTCAPTCHA = "mtcaptcha"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class BBox:
    """Coordonate în pixeli de screenshot (= pixeli CSS, device_scale_factor=1)."""
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def as_tuple(self) -> tuple[int, int, int, int]:
        return int(self.x1), int(self.y1), int(self.x2), int(self.y2)


@dataclass
class Detection:
    type: CaptchaType
    bbox: BBox | None
    conf: float


@dataclass
class SolveResult:
    success: bool
    answer: Any = None
    steps: int = 0
    duration: float = 0.0
    error: str | None = None


class Grounder(Protocol):
    def locate(self, img: Image, query: str) -> list[BBox]:
        """Întoarce bbox-urile elementelor descrise de `query` (gol dacă nu găsește)."""
        ...


class Detector(Protocol):
    def detect(self, img: Image) -> list[Detection]:
        """Întoarce widget-urile CAPTCHA găsite pe screenshot, sortate după conf."""
        ...


class Solver(ABC):
    type: CaptchaType

    @abstractmethod
    def solve(self, browser: "Browser", det: Detection) -> SolveResult: ...
