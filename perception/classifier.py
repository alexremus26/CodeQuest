"""Inferență pentru clasificatorul EfficientNet-B0 (18 clase de dataset).

Modelul a fost antrenat de `training/train_classifier.py`. Aici doar îl
încărcăm și îl punem la treabă pe un crop de CAPTCHA.

Exemplu:
    from perception.classifier import CaptchaClassifier

    clf = CaptchaClassifier()
    result = clf.predict(crop)
    print(result["class_key"], result["confidence"])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from core.types import CaptchaType

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_SIZE = 224

DEFAULT_WEIGHTS = Path("weights/classifier.pt")
DEFAULT_CLASS_MAP = Path("weights/class_map.json")


# Mapare provizorie: clasele din dataset -> tipurile din core/types.py.
# Se confirmă cu A și B înainte de integrarea finală.
DATASET_TO_CAPTCHA_TYPE: dict[str, CaptchaType] = {
    # text
    "classic_character": CaptchaType.TEXT,
    "distorted_word": CaptchaType.TEXT,
    "arithmetic_character": CaptchaType.TEXT,
    # click / grid / selecție
    "grid_3x3_selection": CaptchaType.CLICK,
    "jigsaw_swap_selection": CaptchaType.CLICK,
    "full_image_grid_selection": CaptchaType.CLICK,
    "geometric_shape": CaptchaType.CLICK,
    "hollow_pattern": CaptchaType.CLICK,
    "vowel_selection": CaptchaType.CLICK,
    "inverted_letter": CaptchaType.CLICK,
    "rotated_letter": CaptchaType.CLICK,
    "sequential_letter": CaptchaType.CLICK,
    "arithmetic_selection": CaptchaType.CLICK,
    "color_discrimination": CaptchaType.CLICK,
    "brightness_discrimination": CaptchaType.CLICK,
    # slider / rotire
    "rotation_block": CaptchaType.ROTATE,
    "sliding_block": CaptchaType.CLICK,
    "alignment_sliders": CaptchaType.CLICK,
}


def to_captcha_type(class_key: str) -> CaptchaType:
    """Traduce o clasă de dataset în tipul folosit de agent."""
    return DATASET_TO_CAPTCHA_TYPE.get(class_key, CaptchaType.UNKNOWN)


class ResizePad:
    """Păstrează proporția și umple cu negru până la pătrat (ca la antrenare)."""

    def __init__(self, size: int = DEFAULT_SIZE, fill: int = 0) -> None:
        self.size = size
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        scale = min(self.size / width, self.size / height)
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        resized = image.resize((new_width, new_height), Image.BILINEAR)

        canvas = Image.new(resized.mode, (self.size, self.size), self.fill)
        canvas.paste(
            resized,
            ((self.size - new_width) // 2, (self.size - new_height) // 2),
        )
        return canvas


def build_eval_transform(size: int = DEFAULT_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            ResizePad(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_class_map(path: str | Path = DEFAULT_CLASS_MAP) -> dict[str, int]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not raw:
        raise ValueError(f"Class map gol: {path}")
    return {str(name): int(index) for name, index in raw.items()}


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CaptchaClassifier:
    """Încarcă `weights/classifier.pt` și clasifică un crop."""

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        class_map_path: str | Path = DEFAULT_CLASS_MAP,
        *,
        device: str | torch.device = "auto",
        size: int = DEFAULT_SIZE,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.class_map_path = Path(class_map_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Nu găsesc weights: {self.weights_path}. "
                "Rulează antrenarea sau pune fișierul în weights/."
            )
        if not self.class_map_path.exists():
            raise FileNotFoundError(f"Nu găsesc class map: {self.class_map_path}")

        self.class_to_idx = load_class_map(self.class_map_path)
        self.classes = [
            name for name, _ in sorted(self.class_to_idx.items(), key=lambda kv: kv[1])
        ]
        self.device = resolve_device(device)
        self.size = size
        self.transform = build_eval_transform(size)
        self.model = self._build_model()
        self.model.eval()

    def _build_model(self) -> nn.Module:
        from torchvision.models import efficientnet_b0

        model = efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, len(self.classes)),
        )

        checkpoint = torch.load(self.weights_path, map_location="cpu")
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        model.load_state_dict(checkpoint)
        return model.to(self.device)

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Întoarce clasa, încrederea, toate scorurile și tipul de CAPTCHA."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        confidence, index = probabilities.max(dim=0)
        class_key = self.classes[int(index)]
        return {
            "class_key": class_key,
            "confidence": float(confidence.item()),
            "captcha_type": to_captcha_type(class_key),
            "scores": {
                name: float(probabilities[i].item())
                for i, name in enumerate(self.classes)
            },
        }

    @torch.inference_mode()
    def predict_batch(self, images: list[Image.Image]) -> list[dict[str, Any]]:
        if not images:
            return []
        batch = torch.stack(
            [self.transform(image.convert("RGB")) for image in images]
        ).to(self.device)
        probabilities = torch.softmax(self.model(batch), dim=1)
        results: list[dict[str, Any]] = []
        for row in probabilities:
            confidence, index = row.max(dim=0)
            class_key = self.classes[int(index)]
            results.append(
                {
                    "class_key": class_key,
                    "confidence": float(confidence.item()),
                    "captcha_type": to_captcha_type(class_key),
                }
            )
        return results


_default_classifier: CaptchaClassifier | None = None


def get_default_classifier() -> CaptchaClassifier:
    """Singleton folosit de agent, ca să nu reîncarce modelul la fiecare crop."""
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = CaptchaClassifier()
    return _default_classifier


def classify(image: Image.Image) -> dict[str, Any]:
    """Scurtătură: clasifică un crop cu modelul implicit."""
    return get_default_classifier().predict(image)


def main(argv: list[str] | None = None) -> None:
    """Debug rapid: python -m perception.classifier poza.png"""
    import argparse

    parser = argparse.ArgumentParser(description="Clasifică un crop CAPTCHA.")
    parser.add_argument("image", help="calea către imagine")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--class-map", default=str(DEFAULT_CLASS_MAP))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    classifier = CaptchaClassifier(
        args.weights, args.class_map, device=args.device
    )
    with Image.open(args.image) as image:
        result = classifier.predict(image)

    print(f"class_key:    {result['class_key']}")
    print(f"confidence:   {result['confidence']:.4f}")
    print(f"captcha_type: {result['captcha_type'].value}")
    print("top 3:")
    for name, score in sorted(
        result["scores"].items(), key=lambda item: item[1], reverse=True
    )[:3]:
        print(f"  {name:32} {score:.4f}")


if __name__ == "__main__":
    main()
