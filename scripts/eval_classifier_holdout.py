"""Eval-only holdout metrics for the CAPTCHA classifier with `other`.

Applies the inference contract exactly:

    unknown = (argmax == other) OR (max_softmax < unknown_threshold)

The threshold is read from the checkpoint (or sibling model_meta.json) unless
``--threshold`` is explicitly supplied.  No threshold tuning happens here: this
script never looks at test labels to choose a threshold.

Test rows come from the manifest split (default: ``test``) plus optional extra
`other` images (e.g. the synthetic ``other_synth/test`` folder of a run).

Example for unknown_v2:

    .venv/bin/python scripts/eval_classifier_holdout.py \
        --weights weights/unknown_v2/classifier.pt \
        --class-map weights/unknown_v2/class_map.json \
        --manifest training/data/manifest_dedup.csv \
        --split test \
        --other-dir runs/unknown_v2/other_synth/test \
        --out-dir runs/unknown_v2/holdout_selective \
        --expect-total 5550 \
        --batch-size 128 --workers 4 --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.data.datasets import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResizePad,
)

OTHER_CLASS = "other"
UNKNOWN = "unknown"
RULE = "unknown if argmax == other OR max_softmax < unknown_threshold"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# ---------------------------------------------------------------------------
# Pure decision/metric helpers (unit-tested)
# ---------------------------------------------------------------------------


def apply_decision(
    raw_predictions: Sequence[str],
    max_probabilities: Sequence[float],
    threshold: float,
    *,
    other_class: str = OTHER_CLASS,
    unknown: str = UNKNOWN,
) -> list[str]:
    """Exact inference rule: argmax other OR max_softmax < threshold."""
    final: list[str] = []
    for prediction, probability in zip(raw_predictions, max_probabilities):
        if prediction == other_class or probability < threshold:
            final.append(unknown)
        else:
            final.append(prediction)
    return final


def expected_decision(class_key: str, *, other_class: str = OTHER_CLASS, unknown: str = UNKNOWN) -> str:
    """`other` is the ground-truth unknown; CAPTCHA classes stay as-is."""
    return unknown if class_key == other_class else class_key


def compute_metrics(
    expected: Sequence[str],
    raw_predictions: Sequence[str],
    final_predictions: Sequence[str],
    *,
    other_class: str = OTHER_CLASS,
    unknown: str = UNKNOWN,
) -> dict[str, Any]:
    """All requested holdout metrics."""
    expected = list(expected)
    raw_predictions = list(raw_predictions)
    final_predictions = list(final_predictions)
    expected_final = [expected_decision(value, other_class=other_class, unknown=unknown) for value in expected]

    total = len(expected)
    if not (len(raw_predictions) == len(final_predictions) == total):
        raise ValueError("expected/raw/final lengths differ")

    raw_accuracy = (
        sum(int(pred == truth) for pred, truth in zip(raw_predictions, expected)) / total
        if total
        else None
    )
    decision_accuracy = (
        sum(int(pred == truth) for pred, truth in zip(final_predictions, expected_final)) / total
        if total
        else None
    )

    known_mask = [value != other_class for value in expected]
    other_mask = [not value for value in known_mask]
    known_total = sum(known_mask)
    other_total = sum(other_mask)

    accepted = [pred != unknown for pred in final_predictions]
    known_accepted_mask = [is_known and is_accepted for is_known, is_accepted in zip(known_mask, accepted)]
    known_rejected_mask = [is_known and not is_accepted for is_known, is_accepted in zip(known_mask, accepted)]
    known_accepted = sum(known_accepted_mask)
    known_rejected = sum(known_rejected_mask)

    known_acceptance_rate = known_accepted / known_total if known_total else None
    known_rejection_rate = known_rejected / known_total if known_total else None

    selective_correct = sum(
        int(pred == truth)
        for pred, truth, keep in zip(final_predictions, expected, known_accepted_mask)
        if keep
    )
    selective_accuracy = selective_correct / known_accepted if known_accepted else None

    other_rejected = sum(
        int(pred == unknown)
        for pred, is_other in zip(final_predictions, other_mask)
        if is_other
    )
    other_rejection_rate = other_rejected / other_total if other_total else None
    other_false_accepts = sum(
        int(pred != unknown)
        for pred, is_other in zip(final_predictions, other_mask)
        if is_other
    )

    macro_f1 = None
    per_class: dict[str, Any] = {}
    labels = sorted(set(expected_final))
    try:
        from sklearn.metrics import classification_report, f1_score

        macro_f1 = float(
            f1_score(
                expected_final,
                final_predictions,
                average="macro",
                labels=labels,
                zero_division=0,
            )
        )
        report_dict = classification_report(
            expected_final,
            final_predictions,
            labels=labels,
            target_names=labels,
            zero_division=0,
            output_dict=True,
        )
        per_class = {
            label: report_dict[label]
            for label in labels
            if isinstance(report_dict.get(label), dict)
        }
    except ImportError:
        report_dict = {}

    support: dict[str, int] = {}
    for label in labels:
        support[label] = sum(1 for value in expected_final if value == label)

    return {
        "total": total,
        "known_total": known_total,
        "other_total": other_total,
        "raw_accuracy": raw_accuracy,
        "decision_accuracy": decision_accuracy,
        "known_accepted": known_accepted,
        "known_rejected": known_rejected,
        "known_acceptance_rate": known_acceptance_rate,
        "known_rejection_rate": known_rejection_rate,
        "selective_accuracy_known_accepted": selective_accuracy,
        "other_rejected": other_rejected,
        "other_rejection_rate": other_rejection_rate,
        "other_false_accepts": other_false_accepts,
        "macro_f1_final": macro_f1,
        "support": support,
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# Model / data loading
# ---------------------------------------------------------------------------


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _strip_module_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if state and all(key.startswith("module.") for key in state):
        return {key[7:]: value for key, value in state.items()}
    return state


def load_checkpoint(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        metadata = {key: value for key, value in checkpoint.items() if key != "state_dict"}
        return _strip_module_prefix(checkpoint["state_dict"]), metadata
    return _strip_module_prefix(checkpoint), {}


def _metadata_containers(metadata: Any) -> list[dict[str, Any]]:
    if not isinstance(metadata, dict):
        return []
    containers: list[dict[str, Any]] = [metadata]
    nested = metadata.get("model_meta")
    if isinstance(nested, dict):
        containers.append(nested)
    return containers


def _metadata_rules(metadata: Any, source: str) -> list[tuple[str, str]]:
    rules: list[tuple[str, str]] = []
    for index, container in enumerate(_metadata_containers(metadata)):
        prefix = source if index == 0 else f"{source}.model_meta"
        if container.get("unknown_rule") is not None:
            rules.append((f"{prefix}.unknown_rule", str(container["unknown_rule"])))
        nested = container.get("unknown_threshold_meta")
        if isinstance(nested, dict) and nested.get("rule") is not None:
            rules.append(
                (f"{prefix}.unknown_threshold_meta.rule", str(nested["rule"]))
            )
    return rules


def _metadata_has_threshold(metadata: Any) -> bool:
    for container in _metadata_containers(metadata):
        for key in ("unknown_threshold", "confidence_threshold", "threshold"):
            if key in container and container[key] is not None:
                return True
        nested = container.get("unknown_threshold_meta")
        if isinstance(nested, dict) and nested.get("threshold") is not None:
            return True
    return False


def validate_unknown_rule(
    checkpoint_meta: dict[str, Any], model_meta: dict[str, Any]
) -> str:
    """Refuse legacy/v1 semantics and thresholds without an exact v2 rule.

    The check is per metadata source: a checkpoint threshold cannot borrow a
    rule from a sibling model_meta.json, because that would silently reinterpret
    a v1 checkpoint with v2 semantics.
    """
    all_rules: list[tuple[str, str]] = []
    for source, metadata in (
        ("checkpoint", checkpoint_meta),
        ("model_meta", model_meta),
    ):
        rules = _metadata_rules(metadata, source)
        if _metadata_has_threshold(metadata) and not any(
            value == RULE for _, value in rules
        ):
            raise ValueError(
                f"{source} declares an unknown threshold without the exact "
                f"supported unknown_rule. Expected exactly: {RULE!r}"
            )
        all_rules.extend(rules)

    if not all_rules:
        raise ValueError(
            "unknown_rule is missing; legacy/v1 checkpoints are not supported. "
            f"Expected exactly: {RULE!r}"
        )
    mismatches = [(source, value) for source, value in all_rules if value != RULE]
    if mismatches:
        detail = ", ".join(f"{source}={value!r}" for source, value in mismatches)
        raise ValueError(
            "unknown_rule does not match perception semantics. "
            f"Expected exactly {RULE!r}; got {detail}. "
            "This likely means a v1 checkpoint with P(other)>=threshold semantics."
        )
    return RULE


def _embedded_metadata(metadata: dict[str, Any], key: str) -> Any:
    if key in metadata:
        return metadata[key]
    nested = metadata.get("model_meta")
    if isinstance(nested, dict) and key in nested:
        return nested[key]
    return None


def resolve_class_map(
    path: Path | None, checkpoint_meta: dict[str, Any]
) -> dict[str, int]:
    """Use/validate embedded class_map + classes, comparing to a file if given."""
    embedded = _embedded_metadata(checkpoint_meta, "class_map")
    file_map = None
    if path is not None and path.exists():
        file_map = _read_json(path)

    embedded_map = (
        {str(name): int(index) for name, index in embedded.items()}
        if isinstance(embedded, dict) and embedded
        else None
    )
    file_class_map = (
        {str(name): int(index) for name, index in file_map.items()}
        if isinstance(file_map, dict) and file_map
        else None
    )

    if embedded_map is not None and file_class_map is not None:
        if embedded_map != file_class_map:
            raise ValueError(
                f"class_map mismatch between checkpoint and {path}: "
                f"embedded={embedded_map}, file={file_class_map}"
            )
    class_map = embedded_map or file_class_map
    if class_map is None:
        raise FileNotFoundError(f"Missing embedded class_map and file: {path}")

    embedded_classes = _embedded_metadata(checkpoint_meta, "classes")
    if embedded_classes is not None:
        expected_classes = [
            name
            for name, _ in sorted(class_map.items(), key=lambda item: item[1])
        ]
        if list(embedded_classes) != expected_classes:
            raise ValueError(
                "classes mismatch: checkpoint classes "
                f"{list(embedded_classes)} != class_map order {expected_classes}"
            )
    return class_map


def validate_model_meta_classes(
    model_meta: Any, class_map: dict[str, int]
) -> None:
    """Refuse a sibling model_meta.json that belongs to a different model."""
    if not isinstance(model_meta, dict):
        raise ValueError("model_meta must be a JSON object")
    classes = model_meta.get("classes")
    if classes is None:
        if _metadata_has_threshold(model_meta):
            raise ValueError(
                "model_meta declares an unknown threshold but no classes"
            )
        return
    expected = [
        name for name, _ in sorted(class_map.items(), key=lambda item: item[1])
    ]
    if not isinstance(classes, (list, tuple)) or [
        str(name) for name in classes
    ] != expected:
        raise ValueError(
            "model_meta classes do not match the checkpoint class map: "
            f"{classes!r} vs {expected!r}"
        )


def resolve_input_size(
    explicit: int | None, checkpoint_meta: dict[str, Any]
) -> int:
    embedded = _embedded_metadata(checkpoint_meta, "input_size")
    if explicit is not None:
        if embedded is not None and int(embedded) != int(explicit):
            raise ValueError(
                f"input_size mismatch: checkpoint={embedded}, CLI --size={explicit}"
            )
        return int(explicit)
    if embedded is None:
        raise ValueError(
            "input_size is not embedded in the checkpoint; pass --size explicitly."
        )
    return int(embedded)


def _coerce_threshold(value: Any, source: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"threshold from {source} must not be bool: {value!r}")
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"threshold from {source} is not numeric: {value!r}"
        ) from exc
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"threshold from {source} must be finite and in [0, 1], got {value!r}"
        )
    return threshold


def resolve_threshold(
    explicit: float | None,
    checkpoint_meta: dict[str, Any],
    model_meta: dict[str, Any],
) -> tuple[float, str]:
    if explicit is not None:
        return _coerce_threshold(explicit, "cli"), "cli"
    for metadata, source in ((checkpoint_meta, "checkpoint"), (model_meta, "model_meta")):
        value = metadata.get("unknown_threshold")
        if value is not None:
            return _coerce_threshold(value, f"{source}.unknown_threshold"), source
        threshold_meta = metadata.get("unknown_threshold_meta")
        if isinstance(threshold_meta, dict) and threshold_meta.get("threshold") is not None:
            return _coerce_threshold(
                threshold_meta["threshold"],
                f"{source}.unknown_threshold_meta.threshold",
            ), f"{source}.unknown_threshold_meta"
    raise SystemExit(
        "No unknown_threshold in checkpoint/model_meta; pass --threshold explicitly."
    )


def build_model(
    weights_path: Path,
    state_dict: dict[str, torch.Tensor],
    n_classes: int,
    device: torch.device,
) -> nn.Module:
    from torchvision.models import efficientnet_b0

    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, n_classes),
    )
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def build_transform(size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            ResizePad(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _manifest_rows(path: Path, split: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("split") == split]
    if not rows:
        raise SystemExit(f"No rows with split={split!r} in {path}")
    return rows


def _extra_other_rows(directory: Path) -> list[dict[str, str]]:
    if not directory.exists():
        raise SystemExit(f"--other-dir does not exist: {directory}")
    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        raise SystemExit(f"--other-dir has no images: {directory}")
    return [
        {
            "image": str(path),
            "class_key": OTHER_CLASS,
            "split": "test",
            "source": f"other_dir:{path}",
        }
        for path in files
    ]


class HoldoutDataset(Dataset):
    def __init__(self, rows: Sequence[dict[str, str]], transform: transforms.Compose) -> None:
        self.rows = list(rows)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        with Image.open(row["image"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, index


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Eval-only selective holdout metrics with the exact unknown rule."
    )
    parser.add_argument("--weights", required=True)
    parser.add_argument("--class-map", default=None)
    parser.add_argument("--model-meta", default=None)
    parser.add_argument("--manifest", default="training/data/manifest_dedup.csv")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--other-dir",
        default=None,
        help="optional directory of extra `other` images for the holdout",
    )
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="override; default is read from checkpoint/model_meta (never tuned here)",
    )
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="CUDA mixed precision (default: on)",
    )
    parser.add_argument(
        "--expect-total",
        type=int,
        default=None,
        help="fail if the holdout row count differs (e.g. 5550)",
    )
    args = parser.parse_args(argv)

    weights_path = _resolve(args.weights)
    if not weights_path.exists():
        raise SystemExit(f"Missing weights: {weights_path}")
    run_name = weights_path.parent.name
    out_dir = (
        _resolve(args.out_dir)
        if args.out_dir
        else _resolve(Path("runs") / run_name / "holdout_selective")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    class_map_path = (
        _resolve(args.class_map)
        if args.class_map
        else weights_path.parent / "class_map.json"
    )
    model_meta_path = (
        _resolve(args.model_meta)
        if args.model_meta
        else weights_path.parent / "model_meta.json"
    )

    state_dict, checkpoint_meta = load_checkpoint(weights_path)
    model_meta = _read_json(model_meta_path) if model_meta_path.exists() else {}
    if not isinstance(model_meta, dict):
        raise SystemExit(f"{model_meta_path} must contain a JSON object")

    try:
        validate_unknown_rule(checkpoint_meta, model_meta)
        class_to_idx = resolve_class_map(class_map_path, checkpoint_meta)
        validate_model_meta_classes(model_meta, class_to_idx)
        input_size = resolve_input_size(args.size, checkpoint_meta)
        threshold, threshold_source = resolve_threshold(
            args.threshold, checkpoint_meta, model_meta
        )
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"Checkpoint validation failed: {exc}") from exc

    classes = [
        name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
    ]
    if OTHER_CLASS not in class_to_idx:
        raise SystemExit(f"Model class map has no {OTHER_CLASS!r}: {class_map_path}")

    manifest_path = _resolve(args.manifest)
    manifest_rows = _manifest_rows(manifest_path, args.split)
    extra_rows = _extra_other_rows(_resolve(args.other_dir)) if args.other_dir else []
    rows = manifest_rows + extra_rows
    if args.expect_total is not None and len(rows) != args.expect_total:
        raise SystemExit(
            f"Holdout size {len(rows)} != --expect-total {args.expect_total} "
            f"(manifest={len(manifest_rows)}, extra_other={len(extra_rows)})"
        )

    for row in rows:
        if row["class_key"] not in class_to_idx:
            raise SystemExit(
                f"Unknown expected class {row['class_key']!r} in {row['image']}"
            )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    amp = bool(args.amp and device.type == "cuda")

    transform = build_transform(input_size)
    dataset = HoldoutDataset(rows, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    model = build_model(weights_path, state_dict, len(classes), device)

    print(
        f"weights={weights_path}\n"
        f"device={device} amp={amp} threshold={threshold} ({threshold_source})\n"
        f"rows={len(rows)} (manifest={len(manifest_rows)} extra_other={len(extra_rows)})"
    )

    started = time.time()
    raw_predictions: list[str] = []
    max_probabilities: list[float] = []
    indices: list[int] = []

    with torch.inference_mode():
        for images, batch_indices in loader:
            images = images.to(device, non_blocking=True)
            context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if amp
                else torch.autocast(device_type=device.type, enabled=False)
            )
            with context:
                logits = model(images)
            probabilities = torch.softmax(logits.float(), dim=1).cpu()
            confidence, predicted = probabilities.max(dim=1)
            raw_predictions.extend(classes[int(index)] for index in predicted)
            max_probabilities.extend(float(value) for value in confidence)
            indices.extend(int(index) for index in batch_indices)

    # Restore dataset order even if a custom sampler is ever added.
    ordered = sorted(zip(indices, raw_predictions, max_probabilities))
    raw_predictions = [item[1] for item in ordered]
    max_probabilities = [item[2] for item in ordered]
    expected = [row["class_key"] for row in rows]
    final_predictions = apply_decision(
        raw_predictions, max_probabilities, threshold
    )
    metrics = compute_metrics(expected, raw_predictions, final_predictions)

    # Artifacts
    predictions_path = out_dir / "predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image",
                "expected_class",
                "expected_final",
                "raw_prediction",
                "max_probability",
                "argmax_other",
                "final_prediction",
                "correct_raw",
                "correct_decision",
                "is_other_expected",
                "accepted",
                "source",
            ],
        )
        writer.writeheader()
        for row, truth, raw, probability, final in zip(
            rows, expected, raw_predictions, max_probabilities, final_predictions
        ):
            expected_final = expected_decision(truth)
            writer.writerow(
                {
                    "image": row["image"],
                    "expected_class": truth,
                    "expected_final": expected_final,
                    "raw_prediction": raw,
                    "max_probability": f"{probability:.8f}",
                    "argmax_other": int(raw == OTHER_CLASS),
                    "final_prediction": final,
                    "correct_raw": int(raw == truth),
                    "correct_decision": int(final == expected_final),
                    "is_other_expected": int(truth == OTHER_CLASS),
                    "accepted": int(final != UNKNOWN),
                    "source": row.get("source", ""),
                }
            )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_only": True,
        "weights": str(weights_path),
        "class_map": str(class_map_path),
        "model_meta": str(model_meta_path) if model_meta_path.exists() else None,
        "manifest": str(manifest_path),
        "split": args.split,
        "other_dir": str(_resolve(args.other_dir)) if args.other_dir else None,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "threshold_rule": RULE,
        "threshold_criterion": model_meta.get("unknown_criterion")
        or checkpoint_meta.get("unknown_criterion"),
        "threshold_metadata": model_meta.get("unknown_threshold_meta")
        or checkpoint_meta.get("unknown_threshold_meta"),
        "input_size": input_size,
        "embedded_metadata_validated": True,
        "device": str(device),
        "amp": amp,
        "batch_size": args.batch_size,
        "dataset": {
            "manifest_rows": len(manifest_rows),
            "extra_other_rows": len(extra_rows),
            "total": len(rows),
        },
        "metrics": metrics,
        "artifacts": {
            "predictions_csv": str(predictions_path),
            "summary_json": str(out_dir / "summary.json"),
            "classification_report_final_txt": str(
                out_dir / "classification_report_final.txt"
            ),
            "confusion_matrix_final_npy": str(
                out_dir / "confusion_matrix_final.npy"
            ),
        },
        "elapsed_seconds": round(time.time() - started, 3),
    }

    # Classification report + confusion matrix on final decisions.
    labels = sorted(set(expected_decision(value) for value in expected))
    try:
        from sklearn.metrics import classification_report, confusion_matrix

        final_expected = [expected_decision(value) for value in expected]
        report = classification_report(
            final_expected,
            final_predictions,
            labels=labels,
            target_names=labels,
            zero_division=0,
        )
        matrix = confusion_matrix(final_expected, final_predictions, labels=labels)
        np.save(out_dir / "confusion_matrix_final.npy", matrix)
        (out_dir / "classification_report_final.txt").write_text(
            report, encoding="utf-8"
        )
        summary["artifacts"]["labels"] = labels
    except ImportError:
        pass

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps({
        "raw_accuracy": metrics["raw_accuracy"],
        "decision_accuracy": metrics["decision_accuracy"],
        "known_acceptance_rate": metrics["known_acceptance_rate"],
        "known_rejection_rate": metrics["known_rejection_rate"],
        "selective_accuracy_known_accepted": metrics["selective_accuracy_known_accepted"],
        "other_rejection_rate": metrics["other_rejection_rate"],
        "other_false_accepts": metrics["other_false_accepts"],
        "macro_f1_final": metrics["macro_f1_final"],
        "total": metrics["total"],
        "known_total": metrics["known_total"],
        "other_total": metrics["other_total"],
    }, indent=2))
    print(f"Saved: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
