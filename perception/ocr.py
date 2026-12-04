"""OCR pentru CAPTCHA de text.

Conține două familii de implementări:

- ``MockOcr`` / ``TrOCRReader`` — wrapper TrOCR (HuggingFace), fără dependențe
  grele la import. ``MockOcr`` întoarce string gol cât timp nu există weights;
  ``TrOCRReader`` încarcă un model local din ``weights/trocr/``.
- ``OCR`` / ``CRNN`` — model CRNN+CTC antrenat de noi pe ``classic character``
  (``weights/ocr.pt``). Implementarea stă în ``perception/crnn_ocr.py`` și e
  re-exportată aici lazy, ca ``import perception.ocr`` să meargă și pe o
  mașină fără torch.

Exemplu CRNN::

    from perception.ocr import OCR
    OCR("weights/ocr.pt").read(image)     # -> "hIJXnF"
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:  # pragma: no cover - doar pentru type checkers
    from perception.crnn_ocr import (
        CRNN,
        DEFAULT_WEIGHTS,
        IMG_HEIGHT,
        IMG_WIDTH,
        OCR,
        OCRResult,
        chars_to_index,
        greedy_decode,
        greedy_decode_details,
        image_to_tensor,
        images_to_batch,
        prepare_image,
    )

DEFAULT_MODEL_DIR = Path("weights/trocr")

_CRNN_EXPORTS = {
    "IMG_HEIGHT",
    "IMG_WIDTH",
    "DEFAULT_WEIGHTS",
    "prepare_image",
    "image_to_tensor",
    "images_to_batch",
    "CRNN",
    "OCRResult",
    "greedy_decode",
    "greedy_decode_details",
    "chars_to_index",
    "OCR",
}


def __getattr__(name: str):
    """Lazy import of the torch-based CRNN implementation."""
    if name in _CRNN_EXPORTS:
        module = importlib.import_module("perception.crnn_ocr")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


class MockOcr:
    def read(self, image: Image.Image) -> str:
        return ""


class TrOCRReader:
    """Wrapper peste TrOCR (transformers).

    Exemplu:
        ocr = TrOCRReader("weights/trocr")
        text = ocr.read(crop)
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_DIR,
        *,
        device: str = "auto",
        max_new_tokens: int = 32,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._processor = None
        self._model = None

    def _load(self) -> None:
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        except ImportError as exc:  # pragma: no cover - depinde de mediu
            raise RuntimeError(
                "transformers nu e instalat. Rulează: pip install transformers"
            ) from exc

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Nu găsesc modelul OCR: {self.model_path}. "
                "Pune processor-ul și modelul în acel folder."
            )

        import torch

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._processor = TrOCRProcessor.from_pretrained(str(self.model_path))
        self._model = VisionEncoderDecoderModel.from_pretrained(
            str(self.model_path)
        ).to(device)
        self._model.eval()

    def read(self, image: Image.Image) -> str:
        if self._model is None:
            self._load()

        import torch

        pixel_values = self._processor(
            images=image.convert("RGB"), return_tensors="pt"
        ).pixel_values.to(self.device)

        with torch.inference_mode():
            generated_ids = self._model.generate(
                pixel_values, max_new_tokens=self.max_new_tokens
            )
        text = self._processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        return text.strip()

    def read_batch(self, images: list[Image.Image]) -> list[str]:
        if not images:
            return []
        return [self.read(image) for image in images]


__all__ = [
    "MockOcr",
    "TrOCRReader",
    "DEFAULT_MODEL_DIR",
    *_CRNN_EXPORTS,
]
