"""PyTorch Dataset and transforms for the CAPTCHA-type classifier.

This module needs `torch`, `torchvision` and `Pillow`, so it only works on the
machine where you train (RunPod / the ASUS GPU box), not in the base venv.

Pipeline (from the README):

    crop -> resize + pad 224x224 -> ImageNet normalization
         -> EfficientNet-B0 -> Dropout(0.3) -> Linear(1280 -> n_classes)

Augmentations: colour jitter, blur, small crop. **No flip and no rotation** --
they would destroy `inverted-letter` and `rotated-letter`.
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_manifest(path: str | Path, split: str | None = None) -> list[dict[str, str]]:
    """Read the manifest CSV; optionally keep only one split."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    return rows


def class_names(rows: list[dict[str, str]]) -> list[str]:
    """Sorted list of class keys -> the model's output order."""
    return sorted({row["class_key"] for row in rows})


class ResizePad:
    """Resize keeping the aspect ratio, then pad to a square.

    CAPTCHAs are wide and short; squashing them to 224x224 would distort the
    letters. This keeps the shape and fills the rest with black.
    """

    def __init__(self, size: int = 224, fill: int = 0) -> None:
        self.size = size
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        scale = min(self.size / width, self.size / height)
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        resized = image.resize((new_width, new_height), Image.BILINEAR)

        canvas = Image.new(resized.mode, (self.size, self.size), self.fill)
        left = (self.size - new_width) // 2
        top = (self.size - new_height) // 2
        canvas.paste(resized, (left, top))
        return canvas


def build_transforms(train: bool, size: int = 224) -> transforms.Compose:
    """Train transforms include light augmentation; eval transforms do not."""
    if train:
        return transforms.Compose(
            [
                ResizePad(size),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)],
                    p=0.5,
                ),
                transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
                # Small crop only: scale=(0.9, 1.0) keeps almost the whole image.
                transforms.RandomResizedCrop(size, scale=(0.9, 1.0), ratio=(0.95, 1.05)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            ResizePad(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class CaptchaClassificationDataset(Dataset):
    """One item = (image tensor, class index)."""

    def __init__(
        self,
        rows: list[dict[str, str]],
        class_to_idx: dict[str, int],
        *,
        train: bool = False,
        size: int = 224,
    ) -> None:
        self.rows = [row for row in rows if row["image"]]
        self.class_to_idx = class_to_idx
        self.transform = build_transforms(train=train, size=size)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        with Image.open(row["image"]) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        label = self.class_to_idx[row["class_key"]]
        return tensor, label
