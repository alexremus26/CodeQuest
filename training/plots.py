"""Learning curves, confusion matrix and metric summary for the presentation.

These are the 8 points for "curbe de învățare" in the README, so do not skip
them. Run after `training/train_classifier.py`:

    python -m training.plots \
        --log runs/classifier_log.csv \
        --cm runs/confusion_matrix.npy \
        --classes weights/class_map.json \
        --metrics runs/test_metrics.json \
        --out runs/plots
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def plot_curves(log_path: str | Path, out_path: str | Path) -> None:
    """Loss and accuracy per epoch, with a vertical line where phase 2 starts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Path(log_path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"Empty log file: {log_path}")

    epochs = list(range(1, len(rows) + 1))
    train_loss = [float(row["train_loss"]) for row in rows]
    val_loss = [float(row["val_loss"]) for row in rows]
    train_acc = [float(row["train_acc"]) for row in rows]
    val_acc = [float(row["val_acc"]) for row in rows]

    phase_changes = [
        index + 1
        for index in range(1, len(rows))
        if rows[index]["phase"] != rows[index - 1]["phase"]
    ]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, marker="o", label="train")
    axes[0].plot(epochs, val_loss, marker="o", label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="train")
    axes[1].plot(epochs, val_acc, marker="o", label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    for boundary in phase_changes:
        for axis in axes:
            axis.axvline(boundary - 0.5, linestyle="--", color="gray", alpha=0.7)

    figure.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    print(f"Saved learning curves: {out_path}")


def plot_ocr_curves(log_path: str | Path, out_path: str | Path) -> None:
    """Loss, exact-match and character error rate per epoch for the OCR model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Path(log_path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"Empty log file: {log_path}")

    epochs = list(range(1, len(rows) + 1))
    train_loss = [float(row["train_loss"]) for row in rows]
    val_loss = [float(row["val_loss"]) for row in rows]
    train_em = [float(row["train_em"]) for row in rows]
    val_em = [float(row["val_em"]) for row in rows]
    val_cer = [float(row["val_cer"]) for row in rows]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, marker="o", label="train")
    axes[0].plot(epochs, val_loss, marker="o", label="val")
    axes[0].set_title("CTC loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_em, marker="o", label="train exact-match")
    axes[1].plot(epochs, val_em, marker="o", label="val exact-match")
    axes[1].plot(epochs, val_cer, marker="s", label="val CER")
    axes[1].set_title("Exact-match / character error rate")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    figure.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    print(f"Saved OCR curves: {out_path}")


def plot_confusion(
    cm_path: str | Path, classes_path: str | Path, out_path: str | Path
) -> None:
    """Confusion matrix heatmap with class names on both axes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = np.load(cm_path)
    class_to_idx = json.loads(Path(classes_path).read_text(encoding="utf-8"))
    names = [name for name, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]

    figure, axis = plt.subplots(figsize=(11, 10))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    axis.set_xticks(range(len(names)))
    axis.set_yticks(range(len(names)))
    axis.set_xticklabels(names, rotation=90, fontsize=8)
    axis.set_yticklabels(names, fontsize=8)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title("Confusion matrix (test split)")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            if value:
                axis.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if value > threshold else "black",
                )

    figure.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    print(f"Saved confusion matrix: {out_path}")


def print_metrics(metrics_path: str | Path) -> None:
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    print("Test metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Make training plots.")
    parser.add_argument("--log", default="runs/classifier_log.csv")
    parser.add_argument("--cm", default="runs/confusion_matrix.npy")
    parser.add_argument("--classes", default="weights/class_map.json")
    parser.add_argument("--metrics", default="runs/test_metrics.json")
    parser.add_argument("--out", default="runs/plots")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_curves(args.log, out_dir / "learning_curves.png")
    if Path(args.cm).exists() and Path(args.classes).exists():
        plot_confusion(args.cm, args.classes, out_dir / "confusion_matrix.png")
    else:
        print(f"Skipping confusion matrix (missing {args.cm} or {args.classes})")
    if Path(args.metrics).exists():
        print_metrics(args.metrics)


if __name__ == "__main__":
    main()
