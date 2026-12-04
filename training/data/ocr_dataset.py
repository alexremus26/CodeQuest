"""Dataset and transforms for the CRNN+CTC text OCR.

Labels come from the file name (``hIJXnF.png`` -> ``"hIJXnF"``), which is how
``classic character CAPTCHA`` ships. The dataset folder is not in git
(``dataset/`` is ignored); see ``training/README.md`` for the expected layout.

Needs torch / torchvision / Pillow, so run it on the machine where you train.
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from perception.ocr import IMG_HEIGHT, IMG_WIDTH, prepare_image


def scan_samples(folder: str | Path) -> list[tuple[Path, str]]:
    """Return ``(image_path, label)`` for every valid PNG in ``folder``.

    The label is the file stem. Synthetic images use ``<label>__<id>.png`` so
    several images can share the same label; everything before ``__`` is the
    label. Real dataset images (``hIJXnF.png``) are unaffected.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")

    samples: list[tuple[Path, str]] = []
    skipped = 0
    for path in sorted(folder.glob("*.png")):
        label = path.stem.split("__", 1)[0]
        if label.isascii() and label.isalnum() and 1 <= len(label) <= 12:
            samples.append((path, label))
        else:
            skipped += 1
    if skipped:
        print(f"Skipped {skipped} files with non-alphanumeric names")
    if not samples:
        raise SystemExit(f"No labelled images in {folder}")
    return samples


def build_charset(samples: list[tuple[Path, str]]) -> str:
    """Sorted unique characters that appear in the labels (class index 0 = blank)."""
    return "".join(sorted({char for _, label in samples for char in label}))


def split_samples(
    samples: list[tuple[Path, str]],
    *,
    val_fraction: float = 0.05,
    test_fraction: float = 0.05,
    seed: int = 42,
) -> tuple[
    list[tuple[Path, str]],
    list[tuple[Path, str]],
    list[tuple[Path, str]],
]:
    """Shuffle once and carve out val/test; everything else is train."""
    items = list(samples)
    random.Random(seed).shuffle(items)
    n_test = int(round(len(items) * test_fraction))
    n_val = int(round(len(items) * val_fraction))
    test = items[:n_test]
    val = items[n_test : n_test + n_val]
    train = items[n_test + n_val :]
    return train, val, test


class JpegCompression:
    """Random JPEG recompression; the live widget serves a JPEG with artifacts."""

    def __init__(self, p: float = 0.35, quality: tuple[int, int] = (40, 90)) -> None:
        self.p = p
        self.quality = quality

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return image
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=random.randint(*self.quality))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.copy()


def build_train_transforms() -> transforms.Compose:
    """Light augmentation; CAPTCHA letters stay upright.

    No horizontal flip: it would turn letters into mirror images. Rotation is
    limited to a few degrees because the model only has to cope with rendering
    jitter, not the ``rotated-letter`` challenge (that is the classifier's job).
    """
    return transforms.Compose(
        [
            transforms.RandomAffine(
                degrees=4,
                translate=(0.04, 0.04),
                scale=(0.92, 1.08),
                shear=3,
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=0,
            ),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.35, contrast=0.35)], p=0.6
            ),
            transforms.RandomApply([transforms.RandomInvert()], p=0.10),
            JpegCompression(p=0.35, quality=(40, 90)),
            transforms.RandomApply(
                [transforms.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.30
            ),
        ]
    )


class OCRDataset(Dataset):
    """One item = (``(1, H, W)`` normalized tensor, label character indices)."""

    def __init__(
        self,
        samples: list[tuple[Path, str]],
        char_to_idx: dict[str, int],
        *,
        train: bool = False,
        img_height: int = IMG_HEIGHT,
        img_width: int = IMG_WIDTH,
    ) -> None:
        self.samples = samples
        self.char_to_idx = char_to_idx
        self.img_height = img_height
        self.img_width = img_width
        self.augment = build_train_transforms() if train else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[index]
        with Image.open(path) as image:
            prepared = prepare_image(image, self.img_height, self.img_width)
        if self.augment is not None:
            prepared = self.augment(prepared)

        from torchvision.transforms import functional as tf

        tensor = tf.normalize(tf.to_tensor(prepared), (0.5,), (0.5,))
        target = torch.tensor(
            [self.char_to_idx[char] for char in label], dtype=torch.long
        )
        return tensor, target


def collate_ocr_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length targets and return their real lengths for CTC.

    Returns ``(images, padded_targets, target_lengths)``. Padding uses index 0
    (the CTC blank); ``target_lengths`` tells the loss where the real label
    ends, so labels of 4-7 characters can share a batch.
    """
    images, targets = zip(*batch)
    lengths = torch.tensor([target.numel() for target in targets], dtype=torch.long)
    max_length = int(lengths.max())
    padded = torch.zeros((len(targets), max_length), dtype=torch.long)
    for index, target in enumerate(targets):
        padded[index, : target.numel()] = target
    return torch.stack(images, dim=0), padded, lengths
