"""Eval-only pentru clasificatorul de tipuri CAPTCHA, pe crop-uri reale.

Scopul acestui script este să măsoare cât de bine merge `weights/classifier.pt`
pe crop-uri reale, **separate de dataset-ul de antrenare**. Nu antrenează nimic
și nu scrie în `training/`.

Reguli importante:

* crop-urile din `data/real_eval/` sunt doar pentru test;
* captura publică 2captcha „Normal” este mereu textul `W9H5K` și **nu trebuie
  folosită niciodată la antrenare**;
* eticheta `unknown` înseamnă „nu este una dintre cele 18 clase ale
  clasificatorului” și este folosită pentru a măsura rejection/acceptance.

Exemple:

    .venv/bin/python scripts/eval_classifier_real.py \
        --crops data/real_eval \
        --labels data/real_eval/labels.csv \
        --out-dir runs/real_eval \
        --threshold 0.5

    # Descarcă captura publică Normal (fără browser) și actualizează labels.csv
    .venv/bin/python scripts/eval_classifier_real.py \
        --download-normal data/real_eval

    # Captură prin Playwright/DOM, doar în test (necesită playwright + chromium)
    .venv/bin/python scripts/eval_classifier_real.py \
        --capture-normal data/real_eval \
        --selector 'img[alt="normal captcha example"]'

Formatul etichetelor (CSV cu header, JSON dict sau JSON listă):

    image,class_key,notes,source
    normal_2captcha_w9h5k.jpg,classic_character,"Normal demo, W9H5K; test only",...

    {"normal_2captcha_w9h5k.jpg": "classic_character",
     "unknown_ui.png": "unknown"}

`class_key` poate fi o clasă cunoscută sau `unknown` / `__unknown__` / `?`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence
from urllib.parse import urljoin

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

UNKNOWN_LABEL = "unknown"
UNKNOWN_TOKENS = {
    "",
    "unknown",
    "__unknown__",
    "not_a_class",
    "not_a_known_class",
    "none",
    "null",
    "n/a",
    "na",
    "?",
    "-",
    "other",
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
IMAGE_KEYS = ("image", "file", "filename", "path", "crop")
LABEL_KEYS = ("class_key", "label", "expected", "expected_class", "target")
NOTE_KEYS = ("note", "notes", "description", "comment")
# Dacă modelul însuși întoarce deja o clasă de respingere, o tratăm ca atare,
# indiferent de confidence. `other` este folosit de checkpointurile cu clasă
# separată pentru „niciuna dintre clasele de mai sus”.
MODEL_ABSTAIN_KEYS = {"unknown", "other"}
CHECKPOINT_THRESHOLD_KEYS = (
    "unknown_threshold",
    "confidence_threshold",
    "threshold",
)

NORMAL_DEMO_URL = "https://2captcha.com/demo/normal"
NORMAL_SELECTOR = 'img[alt="normal captcha example"]'
NORMAL_OUTPUT_NAME = "normal_2captcha_w9h5k.jpg"
NORMAL_CLASS_KEY = "classic_character"
NORMAL_NOTE = (
    "2captcha public Normal demo crop; text W9H5K; TEST ONLY, never training"
)
TEST_ONLY_NOTICE = (
    "EVAL ONLY. The public 2captcha Normal crop (text W9H5K) is test-only and "
    "must never be copied into dataset/, training/, or a training manifest."
)
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


# ---------------------------------------------------------------------------
# Date structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LabeledCrop:
    """Un crop real plus eticheta lui (clasă cunoscută sau unknown)."""

    image: Path
    expected: str | None
    note: str = ""
    source: str = ""

    @property
    def is_unknown(self) -> bool:
        return self.expected is None


@dataclass
class Prediction:
    """Rezultatul evaluatorului pentru un crop.

    `predicted`/`confidence` sunt **raw**: argmax și max-softmax din `scores`.
    `model_class_key`/`model_confidence` păstrează ce a întors clasificatorul
    după propriul prag intern, doar pentru diagnostic.
    """

    sample: LabeledCrop
    predicted: str | None
    confidence: float | None
    scores: dict[str, float] = field(default_factory=dict)
    model_class_key: str | None = None
    model_confidence: float | None = None
    error: str | None = None


class Predictor(Protocol):
    """Interfața minimă folosită de evaluator (permite și stub-uri în teste)."""

    classes: Sequence[str]

    def predict(self, image: Image.Image) -> Mapping[str, Any]: ...


# ---------------------------------------------------------------------------
# Etichete
# ---------------------------------------------------------------------------


def normalize_label(value: Any) -> str | None:
    """Normalizează o etichetă; întoarce None pentru „unknown”."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    key = re.sub(r"[\s\-]+", "_", text.lower())
    if key in UNKNOWN_TOKENS:
        return None
    return key


def _get_field(row: Mapping[str, Any], names: Sequence[str]) -> Any:
    """Caută un câmp fără să depindă de majuscule / ordinea coloanelor."""
    lowered = {str(key).strip().lower(): value for key, value in row.items()}
    for name in names:
        if name in lowered and lowered[name] not in (None, ""):
            return lowered[name]
    return None


def _has_field(row: Mapping[str, Any], names: Sequence[str]) -> bool:
    """True dacă header-ul conține măcar unul dintre numele date."""
    lowered = {str(key).strip().lower() for key in row}
    return any(name in lowered for name in names)


def _read_csv_labels(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        return []
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    if not reader.fieldnames:
        raise ValueError(f"Fișierul de etichete nu are header: {path}")
    return [dict(row) for row in reader]


def _read_json_labels(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "samples" in data:
        data = data["samples"]
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Fiecare element JSON trebuie să fie obiect: {path}"
                )
        return [dict(item) for item in data]
    if isinstance(data, dict):
        items: list[dict[str, Any]] = []
        for image, value in data.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("image", image)
            else:
                item = {"image": image, "class_key": value}
            items.append(item)
        return items
    raise ValueError(f"Format JSON de etichete necunoscut: {path}")


def _read_jsonl_labels(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"Linia {line_number} nu este obiect JSON: {path}")
        items.append(item)
    return items


def resolve_image_path(
    crop_dir: str | Path, labels_dir: str | Path, raw: str | Path
) -> Path:
    """Găsește imaginea relativ la directorul de crop-uri sau la labels."""
    raw_path = Path(str(raw)).expanduser()
    if raw_path.is_absolute():
        candidates = [raw_path]
    else:
        candidates = [Path(crop_dir) / raw_path, Path(labels_dir) / raw_path]
    for candidate in candidates:
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTS:
            return candidate.resolve()
    tried = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"Nu găsesc crop-ul {raw!r} (încercat: {tried}). "
        f"Extensii acceptate: {sorted(IMAGE_EXTS)}"
    )


def load_labels(
    labels_path: str | Path,
    crop_dir: str | Path,
    *,
    allow_training_paths: bool = False,
) -> list[LabeledCrop]:
    """Încarcă etichetele CSV/TSV/JSON/JSONL pentru un director de crop-uri."""
    labels_path = Path(labels_path)
    crop_dir = Path(crop_dir)
    if not labels_path.is_file():
        raise FileNotFoundError(f"Nu găsesc fișierul de etichete: {labels_path}")

    suffix = labels_path.suffix.lower()
    if suffix == ".json":
        items = _read_json_labels(labels_path)
    elif suffix in {".jsonl", ".ndjson"}:
        items = _read_jsonl_labels(labels_path)
    else:
        items = _read_csv_labels(labels_path)

    samples: list[LabeledCrop] = []
    seen: dict[Path, str] = {}
    saw_label_field = False
    for index, item in enumerate(items, start=1):
        image_raw = _get_field(item, IMAGE_KEYS)
        if image_raw is None:
            raise ValueError(
                f"Rândul {index} din {labels_path} nu are câmp de imagine "
                f"({', '.join(IMAGE_KEYS)})."
            )
        if _has_field(item, LABEL_KEYS):
            saw_label_field = True
        expected_raw = _get_field(item, LABEL_KEYS)
        expected = normalize_label(expected_raw)
        note = str(_get_field(item, NOTE_KEYS) or "")
        source = str(_get_field(item, ("source", "url", "src")) or "")
        image_path = resolve_image_path(crop_dir, labels_path.parent, image_raw)
        if not allow_training_paths and looks_like_training_path(image_path):
            raise ValueError(
                "Refuz un crop din cale de antrenare/dataset: "
                f"{image_path}. Folosește crop-uri reale separate; dacă știi ce "
                "faci, adaugă --allow-training-paths."
            )
        if image_path in seen:
            raise ValueError(
                f"Crop duplicat în etichete: {image_path} "
                f"(rândurile {seen[image_path]} și {index})."
            )
        seen[image_path] = str(index)
        samples.append(
            LabeledCrop(
                image=image_path,
                expected=expected,
                note=note,
                source=source,
            )
        )

    if not saw_label_field:
        raise ValueError(
            f"Fișierul de etichete nu are coloană de clasă "
            f"({', '.join(LABEL_KEYS)}): {labels_path}"
        )
    if not samples:
        raise ValueError(f"Nu există niciun crop în fișierul de etichete: {labels_path}")
    return samples


def validate_expected_labels(
    samples: Sequence[LabeledCrop],
    class_labels: Sequence[str] | None,
    *,
    allow_unknown_classes: bool = False,
) -> None:
    """Verifică typos-urile: etichetele cunoscute trebuie să existe în model."""
    if not class_labels or allow_unknown_classes:
        return
    expected = {sample.expected for sample in samples if sample.expected is not None}
    missing = sorted(expected - set(class_labels))
    if missing:
        raise ValueError(
            "Etichete care nu există în class_map: "
            + ", ".join(missing)
            + ". Corectează etichetele sau folosește --allow-unknown-classes."
        )


def find_labels_file(crop_dir: str | Path) -> Path:
    """Caută automat labels.csv / labels.json în directorul de crop-uri."""
    crop_dir = Path(crop_dir)
    for name in (
        "labels.csv",
        "labels.tsv",
        "labels.json",
        "labels.jsonl",
        "labels.ndjson",
    ):
        candidate = crop_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Nu găsesc un fișier de etichete în {crop_dir}. "
        "Adaugă labels.csv sau folosește --labels."
    )


# ---------------------------------------------------------------------------
# Guardrails: nu evalua pe dataset-ul de antrenare
# ---------------------------------------------------------------------------


def looks_like_training_path(path: str | Path) -> bool:
    """True pentru `dataset/...` sau `training/data/...`."""
    parts = [part.lower() for part in Path(path).parts]
    if "dataset" in parts:
        return True
    for index in range(len(parts) - 1):
        if parts[index] == "training" and parts[index + 1] == "data":
            return True
    return False


def guard_eval_paths(
    crop_dir: str | Path,
    labels_path: str | Path,
    *,
    allow_training_paths: bool = False,
) -> None:
    """Refuză implicit evaluarea pe date de antrenare (protecție anti-leak)."""
    if allow_training_paths:
        return
    bad = [
        str(path)
        for path in (crop_dir, labels_path)
        if looks_like_training_path(path)
    ]
    if bad:
        raise ValueError(
            "Refuz să evaluez pe căi de antrenare/dataset: "
            + ", ".join(bad)
            + ". Folosește crop-uri reale separate; dacă știi ce faci, "
            "adaugă --allow-training-paths."
        )


# ---------------------------------------------------------------------------
# Predicție și metrici
# ---------------------------------------------------------------------------


def predict_samples(
    classifier: Predictor,
    samples: Sequence[LabeledCrop],
    *,
    continue_on_error: bool = False,
) -> list[Prediction]:
    """Rulează clasificatorul pe fiecare crop și normalizează rezultatul."""
    predictions: list[Prediction] = []
    for sample in samples:
        try:
            with Image.open(sample.image) as image:
                image.load()
                result = classifier.predict(image)

            model_class_key = result.get("class_key")
            model_confidence = result.get("confidence")
            scores = {
                str(name): float(value)
                for name, value in (result.get("scores") or {}).items()
            }
            if scores:
                # Scores-urile sunt softmax-ul brut, independent de pragul
                # intern al modelului. Raw = argmax/max-softmax din ele.
                raw_predicted = max(scores, key=scores.get)
                raw_confidence = float(scores[raw_predicted])
            else:
                # Fallback pentru stub-uri/mini-modele care nu întorc scores.
                if not model_class_key:
                    raise ValueError("predict() nu a întors class_key sau scores")
                if model_confidence is None:
                    raise ValueError("predict() nu a întors confidence sau scores")
                raw_predicted = str(model_class_key)
                raw_confidence = float(model_confidence)

            predictions.append(
                Prediction(
                    sample=sample,
                    predicted=str(raw_predicted),
                    confidence=raw_confidence,
                    scores=scores,
                    model_class_key=(
                        None if model_class_key is None else str(model_class_key)
                    ),
                    model_confidence=(
                        None
                        if model_confidence is None
                        else float(model_confidence)
                    ),
                )
            )
        except Exception as exc:
            if not continue_on_error:
                raise RuntimeError(
                    f"Predicția a eșuat pentru {sample.image}"
                ) from exc
            predictions.append(
                Prediction(
                    sample=sample,
                    predicted=None,
                    confidence=None,
                    scores={},
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    return predictions


def _safe_div(numerator: int | float, denominator: int | float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def _confidence_stats(values: Sequence[float | None]) -> dict[str, float | int | None]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p90": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(clean),
        "mean": _mean(clean),
        "median": _quantile(clean, 0.5),
        "p10": _quantile(clean, 0.1),
        "p90": _quantile(clean, 0.9),
        "min": min(clean),
        "max": max(clean),
    }


def _per_class_metrics(
    expected: Sequence[str], predicted: Sequence[str]
) -> dict[str, dict[str, float | int]]:
    """Precision/recall/F1 per clasă, plus suportul din setul de eval."""
    labels = sorted(set(expected) | set(predicted))
    result: dict[str, dict[str, float | int]] = {}
    for label in labels:
        support = sum(1 for value in expected if value == label)
        predicted_count = sum(1 for value in predicted if value == label)
        true_positive = sum(
            1
            for truth, guess in zip(expected, predicted)
            if truth == label and guess == label
        )
        precision = (
            true_positive / predicted_count if predicted_count else 0.0
        )
        recall = true_positive / support if support else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        result[label] = {
            "support": support,
            "predicted": predicted_count,
            "true_positive": true_positive,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return result


def _is_abstention(prediction: Prediction) -> bool:
    """Modelul a spus explicit unknown/other, nu doar „încredere mică”."""
    return (
        prediction.predicted is not None
        and prediction.predicted.strip().lower() in MODEL_ABSTAIN_KEYS
    )


def _accepted(prediction: Prediction, threshold: float) -> bool:
    return (
        prediction.error is None
        and not _is_abstention(prediction)
        and prediction.confidence is not None
        and prediction.confidence >= threshold
    )


def summarize(
    predictions: Sequence[Prediction],
    *,
    threshold: float,
    include_details: bool = True,
) -> dict[str, Any]:
    """Calculează metricile pentru un singur prag de încredere."""
    valid = [prediction for prediction in predictions if prediction.error is None]
    errored = [prediction for prediction in predictions if prediction.error is not None]
    known = [prediction for prediction in valid if prediction.sample.expected is not None]
    unknown = [prediction for prediction in valid if prediction.sample.expected is None]

    known_accepted = [p for p in known if _accepted(p, threshold)]
    known_correct_raw = [
        p for p in known if p.predicted == p.sample.expected
    ]
    known_correct_accepted = [
        p
        for p in known_accepted
        if p.predicted == p.sample.expected
    ]
    unknown_rejected = [p for p in unknown if not _accepted(p, threshold)]
    unknown_accepted = [p for p in unknown if _accepted(p, threshold)]

    expected = [p.sample.expected for p in known if p.sample.expected is not None]
    predicted = [p.predicted for p in known if p.predicted is not None]
    per_class = _per_class_metrics(expected, predicted)

    macro_f1 = _mean([row["f1"] for row in per_class.values()])
    supported_f1 = [
        row["f1"] for row in per_class.values() if row["support"] > 0
    ]
    supported_recall = [
        row["recall"] for row in per_class.values() if row["support"] > 0
    ]

    counts = {
        "total": len(predictions),
        "known": len(known),
        "unknown": len(unknown),
        "errors": len(errored),
        "error_rate": _safe_div(len(errored), len(predictions)),
    }

    metrics = {
        "threshold": threshold,
        "known_total": len(known),
        "known_correct": len(known_correct_raw),
        "known_top1_accuracy": _safe_div(len(known_correct_raw), len(known)),
        "raw_top1_correct": len(known_correct_raw),
        "raw_top1_accuracy": _safe_div(len(known_correct_raw), len(known)),
        "known_accepted": len(known_accepted),
        "known_correct_accepted": len(known_correct_accepted),
        "known_acceptance_rate": _safe_div(len(known_accepted), len(known)),
        "known_rejection_rate": (
            None
            if not known
            else 1.0 - len(known_accepted) / len(known)
        ),
        "selective_accuracy": _safe_div(
            len(known_correct_accepted), len(known_accepted)
        ),
        "unknown_total": len(unknown),
        "unknown_rejected": len(unknown_rejected),
        "unknown_rejection_rate": _safe_div(
            len(unknown_rejected), len(unknown)
        ),
        "unknown_acceptance_rate": _safe_div(
            len(unknown_accepted), len(unknown)
        ),
        "unknown_false_accepts": len(unknown_accepted),
        "decision_accuracy": _safe_div(
            len(known_correct_accepted) + len(unknown_rejected),
            len(known) + len(unknown),
        ),
        "macro_f1": macro_f1,
        "macro_f1_supported": _mean(supported_f1),
        "balanced_accuracy": _mean(supported_recall),
    }

    confidence = {
        "all": _confidence_stats([p.confidence for p in valid]),
        "known": _confidence_stats([p.confidence for p in known]),
        "known_correct": _confidence_stats(
            [p.confidence for p in known_correct_raw]
        ),
        "known_incorrect": _confidence_stats(
            [
                p.confidence
                for p in known
                if p.predicted != p.sample.expected
            ]
        ),
        "unknown": _confidence_stats([p.confidence for p in unknown]),
        "unknown_rejected": _confidence_stats(
            [p.confidence for p in unknown_rejected]
        ),
        "unknown_accepted": _confidence_stats(
            [p.confidence for p in unknown_accepted]
        ),
    }

    result: dict[str, Any] = {
        "counts": counts,
        "metrics": metrics,
        "per_class": per_class,
        "confidence": confidence,
    }

    if include_details:
        result["errors"] = [
            {
                "image": str(p.sample.image),
                "expected": p.sample.expected or UNKNOWN_LABEL,
                "error": p.error,
            }
            for p in errored
        ]
        result["false_accepts"] = [
            {
                "image": str(p.sample.image),
                "predicted": p.predicted,
                "confidence": p.confidence,
            }
            for p in unknown_accepted
        ]
        result["misclassified_known"] = [
            {
                "image": str(p.sample.image),
                "expected": p.sample.expected,
                "predicted": p.predicted,
                "confidence": p.confidence,
                "accepted": _accepted(p, threshold),
            }
            for p in known
            if p.predicted != p.sample.expected
        ]

    return result


def evaluate(
    predictions: Sequence[Prediction],
    *,
    threshold: float,
    thresholds: Sequence[float] | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Metricile principale + un sweep de praguri de încredere."""
    summary = summarize(predictions, threshold=threshold)
    sweep = []
    for current in thresholds or []:
        current_summary = summarize(
            predictions, threshold=current, include_details=False
        )
        current_metrics = current_summary["metrics"]
        sweep.append(
            {
                "threshold": current,
                "known_top1_accuracy": current_metrics["known_top1_accuracy"],
                "raw_top1_accuracy": current_metrics["raw_top1_accuracy"],
                "selective_accuracy": current_metrics["selective_accuracy"],
                "known_acceptance_rate": current_metrics["known_acceptance_rate"],
                "unknown_rejection_rate": current_metrics[
                    "unknown_rejection_rate"
                ],
                "unknown_acceptance_rate": current_metrics[
                    "unknown_acceptance_rate"
                ],
                "decision_accuracy": current_metrics["decision_accuracy"],
            }
        )
    summary["threshold_sweep"] = sweep
    if config is not None:
        summary["config"] = dict(config)
    return summary


# ---------------------------------------------------------------------------
# Raportare
# ---------------------------------------------------------------------------


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _ratio_text(value: float | None, numerator: int, denominator: int) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f} ({numerator}/{denominator})"


def _display_path(path: str | Path, base: str | Path | None) -> str:
    if base is None:
        return str(path)
    try:
        return str(Path(path).resolve().relative_to(Path(base).resolve()))
    except ValueError:
        return str(path)


def _top_scores(prediction: Prediction, limit: int = 3) -> list[tuple[str, float]]:
    if prediction.scores:
        return sorted(
            prediction.scores.items(), key=lambda item: item[1], reverse=True
        )[:limit]
    if prediction.predicted is not None and prediction.confidence is not None:
        return [(prediction.predicted, prediction.confidence)]
    return []


def _markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def format_report(
    summary: Mapping[str, Any],
    predictions: Sequence[Prediction],
    *,
    crop_dir: str | Path | None = None,
) -> str:
    """Raport Markdown lizibil, cu toate metricile și predicțiile."""
    config = summary.get("config", {})
    counts = summary.get("counts", {})
    metrics = summary.get("metrics", {})
    confidence = summary.get("confidence", {})
    threshold = float(metrics.get("threshold", 0.0))
    known_total = int(metrics.get("known_total", 0))
    unknown_total = int(metrics.get("unknown_total", 0))
    known_accepted = int(metrics.get("known_accepted", 0))
    known_correct = int(metrics.get("known_correct", 0))
    known_correct_accepted = int(metrics.get("known_correct_accepted", 0))
    unknown_rejected = int(metrics.get("unknown_rejected", 0))

    lines: list[str] = []
    lines.append("# Real-crop classifier evaluation")
    lines.append("")
    lines.append(f"> **{TEST_ONLY_NOTICE}**")
    lines.append("")
    lines.append(f"- Generated: `{summary.get('generated_at', 'n/a')}`")
    lines.append(
        f"- Crops: `{config.get('crop_dir', crop_dir or 'n/a')}`"
    )
    lines.append(f"- Labels: `{config.get('labels_path', 'n/a')}`")
    lines.append(f"- Weights: `{config.get('weights', 'n/a')}`")
    lines.append(f"- Class map: `{config.get('class_map', 'n/a')}`")
    lines.append(f"- Device: `{config.get('device', 'n/a')}`")
    lines.append(
        "- Input size: checkpoint "
        f"`{_fmt(config.get('checkpoint_input_size'))}` "
        f"({config.get('checkpoint_input_size_source') or 'n/a'}) / effective "
        f"`{_fmt(config.get('size'))}` / CLI override "
        f"`{_fmt(config.get('size_override'))}`"
    )
    lines.append(
        "- Checkpoint unknown threshold: "
        f"`{_fmt(config.get('checkpoint_unknown_threshold'))}` "
        f"({config.get('checkpoint_threshold_source') or 'n/a'})"
    )
    lines.append(
        "- Evaluator override threshold: "
        f"`{_fmt(config.get('evaluator_override_threshold'))}` "
        "(internal confidence threshold disabled)"
    )
    lines.append(
        "- Applied CLI threshold: "
        f"`{_fmt(config.get('applied_threshold', threshold))}`"
    )
    lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(
        f"| Samples | {counts.get('total', 0)} |"
    )
    lines.append(
        "| Known / unknown / errors | "
        f"{counts.get('known', 0)} / {counts.get('unknown', 0)} / "
        f"{counts.get('errors', 0)} |"
    )
    lines.append(
        "| Raw top-1 accuracy (argmax din scores) | "
        f"{_ratio_text(metrics.get('raw_top1_accuracy'), known_correct, known_total)} |"
    )
    lines.append(
        "| Selective accuracy (accepted known) | "
        f"{_ratio_text(metrics.get('selective_accuracy'), known_correct_accepted, known_accepted)} |"
    )
    lines.append(
        "| Known acceptance / coverage | "
        f"{_ratio_text(metrics.get('known_acceptance_rate'), known_accepted, known_total)} |"
    )
    lines.append(
        "| Unknown rejection rate | "
        f"{_ratio_text(metrics.get('unknown_rejection_rate'), unknown_rejected, unknown_total)} |"
    )
    lines.append(
        f"| Unknown acceptance / false accepts | "
        f"{_ratio_text(metrics.get('unknown_acceptance_rate'), metrics.get('unknown_false_accepts', 0), unknown_total)} |"
    )
    lines.append(
        "| Decision accuracy (known accepted + unknown rejected) | "
        f"{_ratio_text(metrics.get('decision_accuracy'), known_correct_accepted + unknown_rejected, known_total + unknown_total)} |"
    )
    lines.append(f"| Macro-F1 | {_fmt(metrics.get('macro_f1'))} |")
    lines.append(
        f"| Macro-F1 (supported classes only) | {_fmt(metrics.get('macro_f1_supported'))} |"
    )
    lines.append(
        f"| Balanced accuracy | {_fmt(metrics.get('balanced_accuracy'))} |"
    )
    lines.append(
        f"| Mean / median confidence (all valid) | "
        f"{_fmt(confidence.get('all', {}).get('mean'))} / "
        f"{_fmt(confidence.get('all', {}).get('median'))} |"
    )
    lines.append(
        f"| Mean confidence (known correct / incorrect) | "
        f"{_fmt(confidence.get('known_correct', {}).get('mean'))} / "
        f"{_fmt(confidence.get('known_incorrect', {}).get('mean'))} |"
    )
    lines.append(
        f"| Error rate | {_fmt(counts.get('error_rate'))} |"
    )
    lines.append("")

    lines.append("## Threshold sweep")
    lines.append("")
    lines.append(
        "| Threshold | Raw top-1 (const) | Selective acc. | Known accept | "
        "Unknown reject | Decision acc. |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for row in summary.get("threshold_sweep", []):
        lines.append(
            "| {threshold:.2f} | {known} | {selective} | {accept} | "
            "{reject} | {decision} |".format(
                threshold=float(row.get("threshold", 0.0)),
                known=_fmt(row.get("raw_top1_accuracy")),
                selective=_fmt(row.get("selective_accuracy")),
                accept=_fmt(row.get("known_acceptance_rate")),
                reject=_fmt(row.get("unknown_rejection_rate")),
                decision=_fmt(row.get("decision_accuracy")),
            )
        )
    lines.append("")

    lines.append("## Per-class metrics (known crops, raw top-1)")
    lines.append("")
    lines.append(
        "| Class | Support | Predicted | Precision | Recall | F1 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for label, row in sorted(summary.get("per_class", {}).items()):
        lines.append(
            f"| {_markdown_cell(label)} | {row['support']} | {row['predicted']} | "
            f"{_fmt(row['precision'])} | {_fmt(row['recall'])} | {_fmt(row['f1'])} |"
        )
    if not summary.get("per_class"):
        lines.append("| _n/a_ | 0 | 0 | n/a | n/a | n/a |")
    lines.append("")

    lines.append("## Predictions")
    lines.append("")
    lines.append(
        "| # | Image | Expected | Raw predicted | Raw conf. | Model class | "
        "Accepted | Correct |"
    )
    lines.append("| ---: | --- | --- | --- | ---: | --- | --- | --- |")
    max_rows = 100
    for index, prediction in enumerate(predictions, start=1):
        if index > max_rows:
            lines.append(
                f"| ... | _({len(predictions) - max_rows} more rows in predictions.csv)_ "
                "| | | | | |"
            )
            break
        expected = prediction.sample.expected or UNKNOWN_LABEL
        predicted = prediction.predicted or ""
        accepted = "yes" if _accepted(prediction, threshold) else "no"
        if prediction.error:
            correct = "error"
        elif prediction.sample.expected is None:
            correct = ""
        else:
            correct = "yes" if prediction.predicted == prediction.sample.expected else "no"
        lines.append(
            "| {index} | {image} | {expected} | {predicted} | {confidence} | "
            "{model_class} | {accepted} | {correct} |".format(
                index=index,
                image=_markdown_cell(
                    _display_path(prediction.sample.image, crop_dir)
                ),
                expected=_markdown_cell(expected),
                predicted=_markdown_cell(predicted),
                confidence=_fmt(prediction.confidence),
                model_class=_markdown_cell(
                    prediction.model_class_key or ""
                ),
                accepted=accepted,
                correct=correct,
            )
        )
        if prediction.error:
            lines.append(
                f"| | _error: {_markdown_cell(prediction.error)}_ | | | | | | |"
            )
    lines.append("")

    if summary.get("false_accepts"):
        lines.append("## Unknown false accepts")
        lines.append("")
        lines.append("| Image | Predicted | Confidence |")
        lines.append("| --- | --- | ---: |")
        for row in summary["false_accepts"]:
            lines.append(
                f"| {_markdown_cell(_display_path(row['image'], crop_dir))} | "
                f"{_markdown_cell(row['predicted'])} | {_fmt(row['confidence'])} |"
            )
        lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Unknown metrics are `n/a` when the eval set has no `unknown` crops. "
        "Add real crops from outside the 18 classes (label `unknown`) to measure rejection."
    )
    lines.append(
        "- Macro-F1 is computed over the union of expected/predicted known classes. "
        "With a single class it is trivially 1.0 or 0.0; use a diverse eval set before quoting it."
    )
    lines.append(
        "- `Predicted`/`Raw conf.` are argmax/max-softmax from brute `scores`, "
        "independent of the classifier's internal threshold. `Model class` is "
        "what the classifier returned after its own rule; the CLI threshold is "
        "applied exactly once by this evaluator."
    )
    lines.append(
        "- `checkpoint_unknown_threshold` is the model's original checkpoint/"
        "model_meta threshold. `evaluator_override_threshold=0.0` only disables "
        "the internal confidence cut for raw evaluation; it is not the "
        "checkpoint threshold. The applied CLI threshold is separate."
    )
    lines.append(
        "- Confidence is the softmax max; it is not calibrated. The threshold is a "
        "decision rule, not a probability guarantee."
    )
    lines.append(
        "- No numbers are copied from `weights/model_meta.json`; only this run's "
        "predictions are reported."
    )
    lines.append(
        "- The 2captcha Normal demo is always `W9H5K`. It is test-only and must "
        "never enter training or the dataset manifest."
    )
    lines.append("")
    return "\n".join(lines)


def write_outputs(
    out_dir: str | Path,
    summary: Mapping[str, Any],
    predictions: Sequence[Prediction],
    *,
    crop_dir: str | Path | None = None,
    save_scores: bool = False,
) -> dict[str, str]:
    """Scrie predictions.csv, summary.json și report.md."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(summary.get("metrics", {}).get("threshold", 0.0))

    fieldnames = [
        "image",
        "expected",
        "kind",
        "predicted",
        "confidence",
        "model_class_key",
        "model_confidence",
        "accepted",
        "correct",
        "top3",
        "note",
        "error",
    ]
    if save_scores:
        fieldnames.append("scores_json")

    rows: list[dict[str, Any]] = []
    for prediction in predictions:
        if prediction.sample.expected is None:
            correct = ""
            kind = "unknown"
        else:
            kind = "known"
            if prediction.error:
                correct = "false"
            else:
                correct = (
                    "true"
                    if prediction.predicted == prediction.sample.expected
                    else "false"
                )
        accepted = (
            "false"
            if prediction.error
            else ("true" if _accepted(prediction, threshold) else "false")
        )
        top3 = "; ".join(
            f"{name}:{score:.4f}"
            for name, score in _top_scores(prediction, 3)
        )
        row: dict[str, Any] = {
            "image": _display_path(prediction.sample.image, crop_dir),
            "expected": prediction.sample.expected or UNKNOWN_LABEL,
            "kind": kind,
            "predicted": prediction.predicted or "",
            "confidence": (
                "" if prediction.confidence is None else f"{prediction.confidence:.6f}"
            ),
            "model_class_key": prediction.model_class_key or "",
            "model_confidence": (
                ""
                if prediction.model_confidence is None
                else f"{prediction.model_confidence:.6f}"
            ),
            "accepted": accepted,
            "correct": correct,
            "top3": top3,
            "note": prediction.sample.note,
            "error": prediction.error or "",
        }
        if save_scores:
            row["scores_json"] = json.dumps(
                prediction.scores, ensure_ascii=False, sort_keys=True
            )
        rows.append(row)

    predictions_path = out_dir / "predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    report_path = out_dir / "report.md"
    report_path.write_text(
        format_report(summary, predictions, crop_dir=crop_dir),
        encoding="utf-8",
    )

    return {
        "predictions": str(predictions_path),
        "summary": str(summary_path),
        "report": str(report_path),
    }


# ---------------------------------------------------------------------------
# Captură publică Normal (test-only)
# ---------------------------------------------------------------------------


def extract_normal_crop_url(html: str) -> str:
    """Găsește URL-ul imaginii Normal în HTML-ul paginii 2captcha demo."""
    patterns = (
        r'<img[^>]+alt=["\']normal captcha example["\'][^>]+src=["\']([^"\']+)["\']',
        r'<img[^>]+src=["\']([^"\']+)["\'][^>]+alt=["\']normal captcha example["\']',
        r'<img[^>]+class=["\'][^"\']*captchaImage[^"\']*["\'][^>]+src=["\']([^"\']+)["\']',
    )
    for pattern in patterns:
        match = re.search(pattern, html, re.IGNORECASE | re.DOTALL)
        if match:
            return unescape(match.group(1))
    raise ValueError(
        "Nu găsesc imaginea Normal în HTML. Markup-ul demo-ului s-a schimbat; "
        "folosește --capture-normal cu un selector actualizat sau descarcă manual."
    )


def append_label_row(
    labels_path: str | Path,
    image_name: str,
    class_key: str,
    *,
    note: str = "",
    source: str = "",
) -> bool:
    """Adaugă o linie în labels.csv dacă imaginea nu există deja."""
    labels_path = Path(labels_path)
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    existing: list[dict[str, Any]] = []
    fieldnames: list[str] = ["image", "class_key", "notes", "source"]
    if labels_path.is_file() and labels_path.stat().st_size > 0:
        with labels_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            existing = [dict(row) for row in reader]
            if reader.fieldnames:
                fieldnames = list(reader.fieldnames)
        if any(row.get("image") == image_name for row in existing):
            return False
    for field in ("image", "class_key", "notes", "source"):
        if field not in fieldnames:
            fieldnames.append(field)

    with labels_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, extrasaction="ignore"
        )
        writer.writeheader()
        for row in existing:
            writer.writerow(row)
        writer.writerow(
            {
                "image": image_name,
                "class_key": class_key,
                "notes": note,
                "source": source,
            }
        )
    return True


def _verify_image(path: Path) -> None:
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise RuntimeError(f"Fișierul descărcat nu este o imagine validă: {exc}") from exc


def _fetch_bytes(
    url: str,
    *,
    timeout: float,
    session: Any | None = None,
) -> bytes:
    """Fetch bytes via stdlib urllib, or a session-like test double."""
    headers = {"User-Agent": USER_AGENT}
    if session is not None:
        response = session.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        return response.content
    import urllib.request

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def download_normal_crop(
    out_dir: str | Path,
    *,
    page_url: str = NORMAL_DEMO_URL,
    label: str = NORMAL_CLASS_KEY,
    timeout: float = 30.0,
    session: Any | None = None,
) -> tuple[Path, str]:
    """Descarcă imaginea publică Normal (fără browser) și scrie/actualizează labels.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    page_bytes = _fetch_bytes(page_url, timeout=timeout, session=session)
    image_url = urljoin(
        page_url,
        extract_normal_crop_url(page_bytes.decode("utf-8", errors="replace")),
    )
    image_bytes = _fetch_bytes(image_url, timeout=timeout, session=session)
    if not image_bytes:
        raise RuntimeError("Răspunsul pentru imagine este gol.")
    out_path = out_dir / NORMAL_OUTPUT_NAME
    out_path.write_bytes(image_bytes)
    _verify_image(out_path)

    append_label_row(
        out_dir / "labels.csv",
        out_path.name,
        label,
        note=NORMAL_NOTE,
        source=image_url,
    )
    return out_path, image_url


def capture_normal_crop(
    out_dir: str | Path,
    *,
    page_url: str = NORMAL_DEMO_URL,
    selector: str = NORMAL_SELECTOR,
    label: str = NORMAL_CLASS_KEY,
    headless: bool = True,
    timeout_ms: int = 30_000,
    output_name: str = "normal_2captcha_playwright.png",
) -> Path:
    """Capturează crop-ul real prin Playwright/DOM. Doar pentru test, nu în agent."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright nu este instalat. Rulează: "
            "'.venv/bin/pip install playwright' și "
            "'.venv/bin/playwright install chromium' (browserul e mare; "
            "instalează-l doar dacă ai nevoie de captură live)."
        ) from exc

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / output_name
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=headless)
            try:
                page = browser.new_page(
                    viewport={"width": 1280, "height": 900},
                    device_scale_factor=1,
                )
                page.goto(page_url, wait_until="domcontentloaded", timeout=timeout_ms)
                locator = page.locator(selector).first
                locator.wait_for(state="visible", timeout=timeout_ms)
                locator.screenshot(path=str(out_path))
            finally:
                browser.close()
    except Exception as exc:
        raise RuntimeError(
            "Captura Playwright a eșuat. Verifică selectorul și instalează "
            "browserul cu '.venv/bin/playwright install chromium'. "
            f"Detaliu: {exc}"
        ) from exc

    _verify_image(out_path)
    append_label_row(
        out_dir / "labels.csv",
        out_path.name,
        label,
        note=NORMAL_NOTE + " (Playwright element screenshot)",
        source=page_url,
    )
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _read_json_file(path: str | Path) -> Any | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _threshold_from_metadata(
    metadata: Any,
    *,
    container_name: str = "checkpoint",
) -> tuple[float | None, str | None]:
    """Extrage pragul original din checkpoint / model_meta, dacă există."""
    if not isinstance(metadata, dict):
        return None, None
    containers: list[tuple[str, dict[str, Any]]] = [(container_name, metadata)]
    nested = metadata.get("model_meta")
    if isinstance(nested, dict):
        containers.append(("checkpoint.model_meta", nested))
    for container_name, container in containers:
        for key in CHECKPOINT_THRESHOLD_KEYS:
            if key not in container:
                continue
            value = container[key]
            if isinstance(value, bool):
                continue
            try:
                threshold = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(threshold) and 0.0 <= threshold <= 1.0:
                return threshold, f"{container_name}.{key}"
    return None, None


def _input_size_from_metadata(
    metadata: Any,
    *,
    container_name: str = "checkpoint",
) -> tuple[int | None, str | None]:
    if not isinstance(metadata, dict):
        return None, None
    containers: list[tuple[str, dict[str, Any]]] = [(container_name, metadata)]
    nested = metadata.get("model_meta")
    if isinstance(nested, dict):
        containers.append((f"{container_name}.model_meta", nested))
    for source, container in containers:
        value = container.get("input_size")
        if isinstance(value, int) and value > 0:
            return value, f"{source}.input_size"
    return None, None


def read_checkpoint_provenance(
    weights_path: str | Path,
    *,
    checkpoint: Any | None = None,
) -> dict[str, Any]:
    """Citește pragul original și input_size fără a modifica checkpointul.

    `checkpoint_unknown_threshold` este valoarea din checkpoint/model_meta
    (ex. v3 `.8882`). Override-ul evaluatorului (`0.0`) este raportat separat.
    """
    weights_path = Path(weights_path)
    meta_path = weights_path.with_name("model_meta.json")
    meta = _read_json_file(meta_path)

    threshold, source = _threshold_from_metadata(checkpoint)
    if threshold is None:
        meta_threshold, meta_key = _threshold_from_metadata(
            meta, container_name="model_meta.json"
        )
        if meta_threshold is not None:
            threshold = meta_threshold
            source = meta_key

    input_size, input_size_source = _input_size_from_metadata(checkpoint)
    if input_size is None:
        input_size, input_size_source = _input_size_from_metadata(
            meta, container_name="model_meta.json"
        )

    return {
        "weights": str(weights_path),
        "model_meta": str(meta_path) if meta_path.is_file() else None,
        "checkpoint_unknown_threshold": threshold,
        "checkpoint_threshold_source": source,
        "checkpoint_input_size": input_size,
        "checkpoint_input_size_source": input_size_source,
    }


def load_checkpoint_metadata(weights_path: str | Path) -> Any | None:
    """Încarcă checkpointul doar ca să citim metadata, dacă este posibil."""
    try:
        import torch

        return torch.load(
            Path(weights_path), map_location="cpu", weights_only=True
        )
    except Exception:
        return None


def resolve_checkpoint_provenance(weights_path: str | Path) -> dict[str, Any]:
    """Read checkpoint metadata first, then fall back to sibling model_meta.

    The checkpoint is authoritative for `input_size` and `unknown_threshold`;
    a stale sibling `model_meta.json` must not override it.
    """
    checkpoint_meta = load_checkpoint_metadata(weights_path)
    if checkpoint_meta is not None:
        return read_checkpoint_provenance(weights_path, checkpoint=checkpoint_meta)
    return read_checkpoint_provenance(weights_path)


def resolve_input_size(
    cli_size: int | None, checkpoint_input_size: int | None
) -> int | None:
    """CLI explicit câștigă; altfel folosim input_size din checkpoint."""
    if cli_size is not None:
        return cli_size
    return checkpoint_input_size


def build_eval_config(
    *,
    crop_dir: str | Path,
    labels_path: str | Path,
    weights: str | Path,
    class_map: str | Path,
    device: str,
    classifier_size: int | None,
    size_override: int | None,
    applied_threshold: float,
    thresholds: Sequence[float],
    class_labels: Sequence[str],
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Config cu provenance explicită: checkpoint vs override vs prag aplicat."""
    return {
        "crop_dir": str(crop_dir),
        "labels_path": str(labels_path),
        "weights": str(Path(weights).resolve()),
        "class_map": str(Path(class_map).resolve()),
        "model_meta": provenance.get("model_meta"),
        "device": str(device),
        "size": classifier_size,
        "size_override": size_override,
        "checkpoint_input_size": provenance.get("checkpoint_input_size"),
        "checkpoint_input_size_source": provenance.get(
            "checkpoint_input_size_source"
        ),
        "checkpoint_unknown_threshold": provenance.get(
            "checkpoint_unknown_threshold"
        ),
        "checkpoint_threshold_source": provenance.get(
            "checkpoint_threshold_source"
        ),
        "evaluator_override_threshold": 0.0,
        "applied_threshold": applied_threshold,
        "threshold": applied_threshold,
        "thresholds": list(thresholds),
        "class_labels": list(class_labels),
    }


def parse_thresholds(primary: float, raw: str | None) -> list[float]:
    values = [float(primary)]
    if raw:
        for chunk in str(raw).split(","):
            chunk = chunk.strip()
            if chunk:
                values.append(float(chunk))
    for value in values:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Pragul de încredere trebuie în [0, 1]: {value}")
    return sorted(set(values))


def load_classifier(
    weights: str | Path,
    class_map: str | Path,
    *,
    device: str = "auto",
    size: int | None = None,
) -> Predictor:
    """Importă modelul real doar când rulează CLI-ul (testele folosesc stub).

    `unknown_threshold=0.0` dezactivează pragul intern de confidence al
    clasificatorului. Evaluatorul aplică pragul CLI exact o dată, pe raw
    max-softmax; altfel sweep-ul ar fi artificial identic. Argmax `other`
    rămâne respingere prin regula din `MODEL_ABSTAIN_KEYS`.

    `size=None` nu trimite `size` către clasificator; `main` îl rezolvă din
    `model_meta.input_size` și îl trimite doar dacă există. Un `--size` explicit
    este singurul override.
    """
    from perception.classifier import CaptchaClassifier

    kwargs: dict[str, Any] = {
        "device": device,
        "unknown_threshold": 0.0,
    }
    if size is not None:
        kwargs["size"] = int(size)
    return CaptchaClassifier(weights, class_map, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Eval-only: clasificatorul pe crop-uri reale, cu accuracy, "
            "unknown rejection/acceptance, macro-F1 și confidence."
        )
    )
    parser.add_argument("--crops", help="directorul cu crop-uri reale de test")
    parser.add_argument(
        "--labels",
        help="labels.csv/tsv/json/jsonl (implicit: labels.* din --crops)",
    )
    parser.add_argument("--out-dir", default="runs/real_eval")
    parser.add_argument("--weights", default="weights/classifier.pt")
    parser.add_argument("--class-map", default="weights/class_map.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help=(
            "override explicit pentru input size; implicit se folosește "
            "input_size din checkpoint/model_meta"
        ),
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--thresholds",
        default="0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
        help="praguri pentru sweep, separate prin virgulă",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--allow-training-paths", action="store_true")
    parser.add_argument("--allow-unknown-classes", action="store_true")
    parser.add_argument("--save-scores", action="store_true")
    parser.add_argument("--print-json", action="store_true")

    parser.add_argument(
        "--download-normal",
        metavar="DIR",
        help="descarcă imaginea publică Normal (W9H5K) în DIR și iese",
    )
    parser.add_argument(
        "--capture-normal",
        metavar="DIR",
        help="capturează Normal prin Playwright/DOM în DIR și iese (test-only)",
    )
    parser.add_argument("--url", default=NORMAL_DEMO_URL)
    parser.add_argument("--selector", default=NORMAL_SELECTOR)
    parser.add_argument("--capture-class-key", default=NORMAL_CLASS_KEY)
    parser.add_argument("--headful", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser


def _run_download(args: argparse.Namespace) -> int:
    out_dir = Path(args.download_normal).resolve()
    try:
        guard_eval_paths(
            out_dir,
            out_dir / "labels.csv",
            allow_training_paths=args.allow_training_paths,
        )
        path, image_url = download_normal_crop(
            out_dir,
            page_url=args.url,
            label=args.capture_class_key,
            timeout=args.timeout,
        )
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 2
    print(f"Downloaded Normal demo crop: {path}")
    print(f"  source: {image_url}")
    print(f"  labels: {out_dir / 'labels.csv'}")
    print("  TEST ONLY: never copy this crop into dataset/ or training/.")
    return 0


def _run_capture(args: argparse.Namespace) -> int:
    out_dir = Path(args.capture_normal).resolve()
    try:
        guard_eval_paths(
            out_dir,
            out_dir / "labels.csv",
            allow_training_paths=args.allow_training_paths,
        )
        path = capture_normal_crop(
            out_dir,
            page_url=args.url,
            selector=args.selector,
            label=args.capture_class_key,
            headless=not args.headful,
            timeout_ms=int(args.timeout * 1000),
        )
    except Exception as exc:
        print(f"Capture failed: {exc}", file=sys.stderr)
        return 2
    print(f"Captured Normal demo crop: {path}")
    print(f"  labels: {out_dir / 'labels.csv'}")
    print("  TEST ONLY: DOM/Playwright is not part of the agent.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.download_normal and args.capture_normal:
        parser.error("Folosește doar una dintre --download-normal / --capture-normal.")
    if args.download_normal:
        return _run_download(args)
    if args.capture_normal:
        return _run_capture(args)
    if not args.crops:
        parser.error("--crops este obligatoriu (sau folosește --download-normal / --capture-normal).")

    crop_dir = Path(args.crops).resolve()
    if args.labels:
        labels_candidate = Path(args.labels)
        if not labels_candidate.is_file():
            labels_candidate = crop_dir / args.labels
        labels_path = labels_candidate.resolve()
    else:
        labels_path = find_labels_file(crop_dir)
    guard_eval_paths(
        crop_dir,
        labels_path,
        allow_training_paths=args.allow_training_paths,
    )
    samples = load_labels(
        labels_path,
        crop_dir,
        allow_training_paths=args.allow_training_paths,
    )
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    weights_path = Path(args.weights)
    provenance = resolve_checkpoint_provenance(weights_path)
    effective_size = resolve_input_size(
        args.size, provenance["checkpoint_input_size"]
    )

    classifier = load_classifier(
        args.weights,
        args.class_map,
        device=args.device,
        size=effective_size,
    )
    class_labels = list(getattr(classifier, "classes", []) or [])
    validate_expected_labels(
        samples,
        class_labels,
        allow_unknown_classes=args.allow_unknown_classes,
    )
    predictions = predict_samples(
        classifier,
        samples,
        continue_on_error=args.continue_on_error,
    )
    thresholds = parse_thresholds(args.threshold, args.thresholds)
    config = build_eval_config(
        crop_dir=crop_dir,
        labels_path=labels_path,
        weights=args.weights,
        class_map=args.class_map,
        device=str(getattr(classifier, "device", args.device)),
        classifier_size=getattr(classifier, "size", None),
        size_override=args.size,
        applied_threshold=args.threshold,
        thresholds=thresholds,
        class_labels=class_labels,
        provenance=provenance,
    )
    summary = evaluate(
        predictions,
        threshold=args.threshold,
        thresholds=thresholds,
        config=config,
    )
    summary["tool"] = "scripts/eval_classifier_real.py"
    summary["eval_only"] = True
    summary["test_only_notice"] = TEST_ONLY_NOTICE
    summary["generated_at"] = datetime.now(timezone.utc).isoformat()

    paths = write_outputs(
        args.out_dir,
        summary,
        predictions,
        crop_dir=crop_dir,
        save_scores=args.save_scores,
    )

    counts = summary["counts"]
    metrics = summary["metrics"]
    print("Eval-only real-crop classifier evaluation")
    print(f"  crops:   {crop_dir}")
    print(f"  labels:  {labels_path}")
    print(
        f"  samples: {counts['total']} "
        f"(known={counts['known']}, unknown={counts['unknown']}, "
        f"errors={counts['errors']})"
    )
    print(f"  applied threshold: {args.threshold:.6f}")
    print(
        "  checkpoint unknown threshold: "
        f"{_fmt(config.get('checkpoint_unknown_threshold'))} "
        f"({config.get('checkpoint_threshold_source') or 'n/a'})"
    )
    print("  evaluator override threshold: 0.0 (internal cut disabled)")
    print(
        "  input size: checkpoint "
        f"{_fmt(config.get('checkpoint_input_size'))} / effective "
        f"{_fmt(config.get('size'))} / CLI override "
        f"{_fmt(config.get('size_override'))}"
    )
    print(
        f"  raw top-1 accuracy:   {_fmt(metrics['raw_top1_accuracy'])} "
        f"({metrics['raw_top1_correct']}/{metrics['known_total']})"
    )
    print(
        f"  selective accuracy:   {_fmt(metrics['selective_accuracy'])} "
        f"(accepted known={metrics['known_accepted']})"
    )
    print(
        f"  unknown rejection:    {_fmt(metrics['unknown_rejection_rate'])} "
        f"(total unknown={metrics['unknown_total']})"
    )
    print(f"  macro-F1:             {_fmt(metrics['macro_f1'])}")
    print(f"  report:   {paths['report']}")
    print(f"  summary:  {paths['summary']}")
    print(f"  preds:    {paths['predictions']}")
    print("  TEST ONLY: the Normal 2captcha crop (W9H5K) never enters training.")
    if args.print_json:
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
