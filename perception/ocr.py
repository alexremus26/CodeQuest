"""OCR pentru CAPTCHA de text (TrOCR-small).

`MockOcr` întoarce string gol — util cât timp nu există weights.
`TrOCRReader` încarcă un model HuggingFace local din `weights/trocr/`.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

DEFAULT_MODEL_DIR = Path("weights/trocr")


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
