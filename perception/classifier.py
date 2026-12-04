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
import math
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
MODEL_META_FILENAME = "model_meta.json"

# Chei acceptate pentru pragul sub care predicția devine "unknown". Prima
# găsită câștigă; `threshold` e păstrat pentru checkpointuri viitoare care
# folosesc un nume mai scurt.
UNKNOWN_THRESHOLD_KEYS = ("unknown_threshold", "confidence_threshold", "threshold")
UNKNOWN_CLASS_KEY = "unknown"
OTHER_CLASS_KEY = "other"

# Singura regulă de decizie suportată de inferență. Metadata care declară o
# altă regulă (ex. unknown_v1 bazată pe P(other) >= prag) este refuzată
# explicit, ca să nu fie interpretată tăcut cu altă semantică.
SUPPORTED_UNKNOWN_RULE = (
    "unknown if argmax == other OR max_softmax < unknown_threshold"
)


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


def _coerce_threshold(value: Any, source: str) -> float:
    """Validează un prag de încredere din constructor sau metadata."""
    if isinstance(value, bool):
        raise ValueError(f"Pragul de încredere din {source} nu poate fi bool: {value!r}")
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Pragul de încredere din {source} nu este numeric: {value!r}"
        ) from exc
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"Pragul de încredere din {source} trebuie să fie în [0, 1], "
            f"primit {threshold!r}"
        )
    return threshold


def _coerce_size(value: Any, source: str) -> int:
    """Validează dimensiunea de input din constructor sau metadata."""
    if isinstance(value, bool):
        raise ValueError(f"Dimensiunea din {source} nu poate fi bool: {value!r}")
    try:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError
        size = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Dimensiunea din {source} nu este un întreg valid: {value!r}"
        ) from exc
    if size <= 0:
        raise ValueError(
            f"Dimensiunea din {source} trebuie să fie pozitivă, primit {size!r}"
        )
    return size


def _metadata_containers(metadata: Any) -> list[dict[str, Any]]:
    """Containerele relevante dintr-un checkpoint sau model_meta."""
    if not isinstance(metadata, dict):
        return []
    containers: list[dict[str, Any]] = [metadata]
    nested = metadata.get("model_meta")
    if isinstance(nested, dict):
        containers.append(nested)
    return containers


def _threshold_from_metadata(metadata: Any) -> float | None:
    """Extrage pragul dintr-un dict de metadata (checkpoint sau model_meta)."""
    for container in _metadata_containers(metadata):
        for key in UNKNOWN_THRESHOLD_KEYS:
            if key not in container:
                continue
            value = container[key]
            if value is None:
                continue
            return _coerce_threshold(value, f"metadata '{key}'")

        # Checkpointurile noi păstrează valoarea și aici.
        threshold_meta = container.get("unknown_threshold_meta")
        if isinstance(threshold_meta, dict):
            value = threshold_meta.get("threshold")
            if value is not None:
                return _coerce_threshold(
                    value, "metadata 'unknown_threshold_meta.threshold'"
                )
    return None


def _size_from_metadata(metadata: Any, source: str) -> int | None:
    """Extrage input_size dintr-un checkpoint sau model_meta."""
    for container in _metadata_containers(metadata):
        if "input_size" not in container:
            continue
        value = container["input_size"]
        if value is None:
            continue
        return _coerce_size(value, f"{source} input_size")
    return None


def _unknown_rules_from_metadata(metadata: Any) -> list[tuple[str, Any]]:
    """Toate declarațiile de regulă unknown găsite în metadata."""
    rules: list[tuple[str, Any]] = []
    for container in _metadata_containers(metadata):
        if "unknown_rule" in container:
            rules.append(("unknown_rule", container["unknown_rule"]))
        threshold_meta = container.get("unknown_threshold_meta")
        if isinstance(threshold_meta, dict) and "rule" in threshold_meta:
            rules.append(("unknown_threshold_meta.rule", threshold_meta["rule"]))
    return rules


def _threshold_metadata_present(metadata: Any) -> bool:
    """True dacă metadata declară efectiv un prag de încredere."""
    for container in _metadata_containers(metadata):
        for key in UNKNOWN_THRESHOLD_KEYS:
            if key in container and container[key] is not None:
                return True
        threshold_meta = container.get("unknown_threshold_meta")
        if isinstance(threshold_meta, dict) and threshold_meta.get("threshold") is not None:
            return True
    return False


def _validate_unknown_rule(metadata: Any, source: str) -> None:
    """Acceptă doar regula v2; refuză regulile vechi și pragurile fără regulă.

    Un prag fără `unknown_rule` este ambiguu (poate fi un checkpoint v1 cu
    semantică ``P(other) >= prag``), deci nu este interpretat tăcut ca v2.
    """
    has_supported_rule = False
    for field, value in _unknown_rules_from_metadata(metadata):
        if value is None:
            continue
        if value != SUPPORTED_UNKNOWN_RULE:
            raise ValueError(
                f"Regula unknown din {source} ({field}) nu este suportată: "
                f"{value!r}. Regula suportată este exact "
                f"{SUPPORTED_UNKNOWN_RULE!r}; regulile vechi de tip "
                "'unknown_v1' (P(other) >= prag) sunt refuzate."
            )
        has_supported_rule = True

    if _threshold_metadata_present(metadata) and not has_supported_rule:
        raise ValueError(
            f"Metadata din {source} declară un prag de încredere fără "
            f"`unknown_rule` suportat. Adaugă exact {SUPPORTED_UNKNOWN_RULE!r} "
            "sau elimină pragul; pragurile fără regulă nu sunt interpretate "
            "ca v2."
        )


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
        size: int | None = None,
        unknown_threshold: float | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.class_map_path = Path(class_map_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Nu găsesc weights: {self.weights_path}. "
                "Rulează antrenarea sau pune fișierul în weights/."
            )

        checkpoint = self._load_checkpoint()
        self.class_to_idx = self._resolve_class_map(checkpoint)
        self.classes = [
            name for name, _ in sorted(self.class_to_idx.items(), key=lambda kv: kv[1])
        ]
        self._validate_checkpoint_classes(checkpoint)

        model_meta = self._load_model_meta()
        _validate_unknown_rule(checkpoint, "checkpoint")
        _validate_unknown_rule(model_meta, MODEL_META_FILENAME)

        self.device = resolve_device(device)
        explicit_size = _coerce_size(size, "constructor") if size is not None else None
        checkpoint_size = _size_from_metadata(checkpoint, "checkpoint")
        if explicit_size is not None:
            self.size = explicit_size
        elif checkpoint_size is not None:
            self.size = checkpoint_size
        else:
            self.size = (
                _size_from_metadata(model_meta, MODEL_META_FILENAME) or DEFAULT_SIZE
            )
        self.transform = build_eval_transform(self.size)

        self.unknown_threshold = self._resolve_unknown_threshold(
            unknown_threshold, checkpoint, model_meta
        )
        self.model = self._build_model(checkpoint)
        self.model.eval()

    def _load_checkpoint(self) -> Any:
        return torch.load(self.weights_path, map_location="cpu", weights_only=True)

    def _embedded_class_map(self, checkpoint: Any) -> dict[str, int] | None:
        if not isinstance(checkpoint, dict):
            return None
        embedded = checkpoint.get("class_map")
        if embedded is None:
            return None
        if not isinstance(embedded, dict) or not embedded:
            raise ValueError(
                "Checkpoint-ul conține un class_map embeduit invalid: "
                f"{embedded!r}."
            )
        try:
            return {str(name): int(index) for name, index in embedded.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Checkpoint-ul conține un class_map embeduit invalid: "
                f"{embedded!r}."
            ) from exc

    def _resolve_class_map(self, checkpoint: Any) -> dict[str, int]:
        """Usează class map-ul extern și validează varianta embeduită.

        Dacă fișierul extern lipsește, checkpointurile noi pot funcționa cu
        `class_map`-ul embeduit. Dacă ambele există și diferă, refuzăm explicit
        pentru a nu produce predicții cu ordinea greșită a claselor.
        """
        embedded = self._embedded_class_map(checkpoint)
        if self.class_map_path.exists():
            external = load_class_map(self.class_map_path)
            if embedded is not None and embedded != external:
                raise ValueError(
                    "class_map-ul embeduit în checkpoint nu corespunde celui "
                    f"extern ({self.class_map_path}): "
                    f"{embedded!r} vs {external!r}."
                )
            return external
        if embedded is not None:
            return embedded
        raise FileNotFoundError(f"Nu găsesc class map: {self.class_map_path}")

    def _load_model_meta(self) -> dict[str, Any] | None:
        """Citește `model_meta.json` de lângă checkpoint, dacă există.

        Dacă metadata declară o listă de clase, aceasta trebuie să coincidă
        exact cu class map-ul încărcat. Altfel un `model_meta.json` rămas de
        la alt model (ex. legacy 18 clase + meta 19 clase) ar aplica un prag
        străin.
        """
        meta_path = self.weights_path.with_name(MODEL_META_FILENAME)
        if not meta_path.exists():
            return None
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # Metadata coruptă nu trebuie să blocheze inferența legacy.
            return None
        if not isinstance(raw, dict):
            return None

        meta_classes = raw.get("classes")
        if meta_classes is None and _threshold_metadata_present(raw):
            raise ValueError(
                f"{MODEL_META_FILENAME} declară un prag de încredere fără "
                "lista de clase; refuz metadata fără identitate de model."
            )
        if meta_classes is not None:
            if not isinstance(meta_classes, (list, tuple)) or [
                str(name) for name in meta_classes
            ] != self.classes:
                raise ValueError(
                    f"{MODEL_META_FILENAME} nu corespunde class map-ului "
                    f"încărcat: classes={meta_classes!r}, "
                    f"class_map={self.classes!r}. Refuz fallback-ul pe "
                    "metadata pentru un alt model."
                )
        return raw

    def _validate_checkpoint_classes(self, checkpoint: Any) -> None:
        """Validează clasele embeduite în checkpoint, când există."""
        if not isinstance(checkpoint, dict):
            return

        embedded_classes = checkpoint.get("classes")
        if embedded_classes is not None:
            if not isinstance(embedded_classes, (list, tuple)) or [
                str(name) for name in embedded_classes
            ] != self.classes:
                raise ValueError(
                    "Clasele embeduite în checkpoint nu corespund class "
                    f"map-ului încărcat: {embedded_classes!r} vs "
                    f"{self.classes!r}."
                )

    def _resolve_unknown_threshold(
        self,
        explicit: float | None,
        checkpoint: Any,
        model_meta: dict[str, Any] | None,
    ) -> float | None:
        """Constructor > metadata din checkpoint > `model_meta.json` > None.

        `None` păstrează comportamentul vechi: orice predicție rămâne clasă
        prezisă, indiferent de încredere.
        """
        if explicit is not None:
            return _coerce_threshold(explicit, "constructor")

        from_checkpoint = _threshold_from_metadata(checkpoint)
        if from_checkpoint is not None:
            return from_checkpoint

        return _threshold_from_metadata(model_meta)

    def _build_model(self, checkpoint: Any) -> nn.Module:
        from torchvision.models import efficientnet_b0

        model = efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, len(self.classes)),
        )

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        model.load_state_dict(checkpoint)
        return model.to(self.device)

    def _result_from_probabilities(
        self, probabilities: torch.Tensor, *, include_scores: bool
    ) -> dict[str, Any]:
        """Construiește rezultatul aplicând regula unknown v2.

        `confidence` rămâne max-softmax brut (probabilitatea clasei prezise),
        inclusiv când unknown este declanșat de clasa "other"; nu este
        rescrisă la prag și nu este înlocuită cu 0.
        """
        confidence, index = probabilities.max(dim=0)
        confidence_value = float(confidence.item())
        predicted_key = self.classes[int(index)]

        is_other = predicted_key.strip().lower() == OTHER_CLASS_KEY
        is_low_confidence = (
            self.unknown_threshold is not None
            and confidence_value < self.unknown_threshold
        )

        if is_other or is_low_confidence:
            class_key = UNKNOWN_CLASS_KEY
            captcha_type = CaptchaType.UNKNOWN
        else:
            class_key = predicted_key
            captcha_type = to_captcha_type(predicted_key)

        result: dict[str, Any] = {
            "class_key": class_key,
            "confidence": confidence_value,
            "captcha_type": captcha_type,
        }
        if include_scores:
            result["scores"] = {
                name: float(probabilities[i].item())
                for i, name in enumerate(self.classes)
            }
        return result

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Întoarce clasa, încrederea, toate scorurile și tipul de CAPTCHA.

        `confidence` este max-softmax brut chiar și când `class_key` devine
        "unknown" (prag sau clasă `other`).
        """
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        return self._result_from_probabilities(probabilities, include_scores=True)

    @torch.inference_mode()
    def predict_batch(self, images: list[Image.Image]) -> list[dict[str, Any]]:
        """Clasifică un batch; `confidence` rămâne max-softmax brut."""
        if not images:
            return []
        batch = torch.stack(
            [self.transform(image.convert("RGB")) for image in images]
        ).to(self.device)
        probabilities = torch.softmax(self.model(batch), dim=1)
        return [
            self._result_from_probabilities(row, include_scores=False)
            for row in probabilities
        ]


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
