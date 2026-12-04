"""CRNN + CTC OCR for text CAPTCHAs (``classic character`` and friends).

The model is deliberately small (~8.7M parameters) so it fine-tunes and runs
on an 8 GB M2 (MPS) as well as on CPU. It takes a single CAPTCHA crop and
returns its text, e.g. ``"hIJXnF"``.

Training lives in ``training/train_ocr.py`` and produces ``weights/ocr.pt``
(state dict + charset + input size). This module never imports ``training``,
so the agent can use it at runtime.

This file is imported lazily from ``perception/ocr.py`` so that the light
``MockOcr`` / ``TrOCRReader`` wrappers still work on machines without torch.

Usage::

    from PIL import Image
    from perception.ocr import OCR

    reader = OCR("weights/ocr.pt")
    reader.read(Image.open("sample.png"))            # -> "hIJXnF"
    reader.read_result(Image.open("sample.png"))     # -> OCRResult(...)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, ImageOps
from torch import nn

IMG_HEIGHT = 32
IMG_WIDTH = 128
DEFAULT_WEIGHTS = "weights/ocr.pt"


def prepare_image(
    image: Image.Image, height: int = IMG_HEIGHT, width: int = IMG_WIDTH
) -> Image.Image:
    """Grayscale, contrast-normalize and resize/pad a crop for the CRNN.

    The aspect ratio is preserved (no squashing of the letters); the remaining
    space is filled with black, which is what the model saw during training.
    """
    image = ImageOps.autocontrast(image.convert("L"))
    old_width, old_height = image.size
    scale = min(height / max(old_height, 1), width / max(old_width, 1))
    new_width = max(1, int(round(old_width * scale)))
    new_height = max(1, int(round(old_height * scale)))
    resized = image.resize((new_width, new_height), Image.BILINEAR)
    canvas = Image.new("L", (width, height), 0)
    canvas.paste(resized, ((width - new_width) // 2, (height - new_height) // 2))
    return canvas


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    """Prepared PIL image -> normalized ``(1, height, width)`` float tensor."""
    from torchvision.transforms import functional as tf

    tensor = tf.to_tensor(image)
    return tf.normalize(tensor, (0.5,), (0.5,))


def images_to_batch(images: Sequence[Image.Image]) -> torch.Tensor:
    return torch.stack(
        [image_to_tensor(prepare_image(image)) for image in images], dim=0
    )


class CRNN(nn.Module):
    """Convolutional feature extractor + BiLSTM + CTC head.

    Input : ``(B, 1, H, W)``
    Output: ``(T, B, C)`` log-probabilities, ``T = W / 4`` for the default CNN.

    ``aux_length`` adds an optional fixed-position classification head used
    only during training (dense supervision, see ``training/train_ocr.py``).
    """

    def __init__(
        self,
        n_classes: int,
        *,
        hidden_size: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.1,
        aux_length: int | None = None,
    ) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.aux_length = aux_length
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # H/2, W/2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # H/4, W/4
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/8, W/4
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/16, W/4
            nn.Conv2d(512, 512, 2, 1, 0),  # H -> 1, W/4
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(
            512,
            hidden_size,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=False,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size * 2, n_classes)
        self.aux_head = nn.Linear(hidden_size * 2, n_classes) if aux_length else None

    @staticmethod
    def _segment_pool(features: torch.Tensor, length: int) -> torch.Tensor:
        """Average the sequence into ``length`` contiguous, equal-ish segments.

        The outer 12% is skipped because ``prepare_image`` centers the crop and
        pads with black on both sides. Returns ``(length, B, 2*hidden)``.
        """
        time_steps = features.size(0)
        start = int(round(time_steps * 0.12))
        end = time_steps - start
        span = max(end - start, length)
        edges = [start + round(index * span / length) for index in range(length + 1)]
        chunks = [
            features[edges[i] : max(edges[i] + 1, edges[i + 1])].mean(dim=0)
            for i in range(length)
        ]
        return torch.stack(chunks, dim=0)

    def forward(
        self, images: torch.Tensor, aux_length: int | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        features = self.cnn(images)  # (B, 512, 1, T)
        features = features.squeeze(2).permute(2, 0, 1)  # (T, B, 512)
        features, _ = self.rnn(features)
        logits = self.fc(features)  # (T, B, C)
        log_probs = logits.log_softmax(dim=2)
        if aux_length is None or self.aux_head is None:
            return log_probs
        pooled = self._segment_pool(features, aux_length)  # (L, B, 2H)
        aux_logits = self.aux_head(pooled).permute(1, 0, 2)  # (B, L, C)
        return log_probs, aux_logits


@dataclass
class OCRResult:
    text: str
    confidence: float

    def __bool__(self) -> bool:
        return bool(self.text)


def greedy_decode(
    log_probs: torch.Tensor,
    idx_to_char: dict[int, str],
    blank: int = 0,
) -> list[OCRResult]:
    """CTC greedy decode for a batch.

    ``log_probs`` is ``(T, B, C)`` on any device. Repeats are collapsed and
    blanks removed. Confidence is the mean probability of the kept characters.
    """
    probabilities = log_probs.detach().float().exp()  # (T, B, C)
    max_probs, max_idx = probabilities.max(dim=2)  # (T, B)
    max_probs = max_probs.transpose(0, 1)  # (B, T)
    max_idx = max_idx.transpose(0, 1)  # (B, T)

    results: list[OCRResult] = []
    for sequence, scores in zip(max_idx, max_probs):
        chars: list[str] = []
        kept_scores: list[float] = []
        previous = blank
        for index, score in zip(sequence.tolist(), scores.tolist()):
            if index != blank and index != previous:
                chars.append(idx_to_char[index])
                kept_scores.append(score)
            previous = index
        confidence = sum(kept_scores) / len(kept_scores) if kept_scores else 0.0
        results.append(OCRResult("".join(chars), confidence))
    return results


def chars_to_index(chars: str, blank: int = 0) -> dict[str, int]:
    """Character -> class index; index 0 stays reserved for the CTC blank."""
    return {char: index + 1 + blank for index, char in enumerate(chars)}


class OCR:
    """Load ``weights/ocr.pt`` and read text from CAPTCHA crops."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS,
        device: str | torch.device | None = None,
    ) -> None:
        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"OCR weights not found: {weights}. "
                "Train them with: python -m training.train_ocr"
            )
        self.device = self._resolve_device(device)
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        self.chars: str = checkpoint["chars"]
        self.img_height: int = checkpoint.get("img_height", IMG_HEIGHT)
        self.img_width: int = checkpoint.get("img_width", IMG_WIDTH)
        self.idx_to_char = {index + 1: char for index, char in enumerate(self.chars)}
        self.model = CRNN(
            len(self.chars) + 1,
            hidden_size=checkpoint.get("hidden_size", 256),
            lstm_layers=checkpoint.get("lstm_layers", 2),
            aux_length=checkpoint.get("aux_length"),
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device).eval()

    @staticmethod
    def _resolve_device(device: str | torch.device | None) -> torch.device:
        if device is not None:
            return torch.device(device)
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _prepare(self, image: Image.Image) -> torch.Tensor:
        prepared = prepare_image(image, self.img_height, self.img_width)
        return image_to_tensor(prepared).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def read_batch(self, images: Sequence[Image.Image]) -> list[OCRResult]:
        if not images:
            return []
        prepared = [
            prepare_image(image, self.img_height, self.img_width) for image in images
        ]
        batch = torch.stack([image_to_tensor(image) for image in prepared], dim=0)
        log_probs = self.model(batch.to(self.device))
        return greedy_decode(log_probs, self.idx_to_char)

    def read(self, image: Image.Image) -> str:
        return self.read_batch([image])[0].text

    def read_result(self, image: Image.Image) -> OCRResult:
        return self.read_batch([image])[0]
