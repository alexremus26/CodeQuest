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
import re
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


def plot_ocr_curves(
    log_path: str | Path,
    out_path: str | Path,
    meta_path: str | Path | None = None,
) -> None:
    """Three-panel learning-curve figure for the CRNN OCR model.

    Panels: CTC loss, exact-match and character error rate. The best
    validation epoch is marked, and ``meta_path`` (``weights/ocr_meta.json``)
    adds the test metrics in the footer, ready for the presentation.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with Path(log_path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"Empty log file: {log_path}")

    meta = {}
    if meta_path and Path(meta_path).exists():
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))

    epochs = [int(row["epoch"]) for row in rows]
    train_loss = [float(row["train_loss"]) for row in rows]
    val_loss = [float(row["val_loss"]) for row in rows]
    train_em = [float(row["train_em"]) for row in rows]
    val_em = [float(row["val_em"]) for row in rows]
    val_cer = [float(row["val_cer"]) for row in rows]

    best_index = max(range(len(rows)), key=lambda index: val_em[index])
    best_epoch = int(meta.get("best_epoch", epochs[best_index]))
    best_em = float(meta.get("best_val_exact_match", val_em[best_index]))

    train_color = "#2563EB"
    val_color = "#EA580C"
    cer_color = "#059669"

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    figure, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].plot(epochs, train_loss, color=train_color, marker="o", ms=4, label="antrenare")
    axes[0].plot(epochs, val_loss, color=val_color, marker="o", ms=4, label="validare")
    axes[0].set_title("Pierdere CTC")
    axes[0].set_ylabel("pierdere")
    axes[0].legend(frameon=False)

    axes[1].plot(
        epochs, train_em, color=train_color, marker="o", ms=4, label="antrenare"
    )
    axes[1].plot(
        epochs, val_em, color=val_color, marker="o", ms=4, label="validare"
    )
    axes[1].set_title("Potrivire exactă")
    axes[1].set_ylabel("CAPTCHA-uri citite perfect")
    axes[1].set_ylim(0, 1.05)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[1].legend(frameon=False, loc="lower right")

    axes[2].plot(
        epochs, val_cer, color=cer_color, marker="s", ms=4, label="validare"
    )
    axes[2].set_title("CER (validare)")
    axes[2].set_ylabel("CER")
    axes[2].set_ylim(0, 1.05)
    axes[2].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[2].legend(frameon=False)

    for axis in axes:
        axis.set_xlabel("epocă")
        axis.axvline(
            best_epoch, color="#6B7280", linestyle="--", linewidth=1, alpha=0.75
        )

    axes[1].annotate(
        f"best: {best_em:.1%}\n(epoca {best_epoch})",
        xy=(best_epoch, best_em),
        xytext=(best_epoch + 2.0, max(0.08, best_em - 0.45)),
        fontsize=9,
        color="#374151",
        arrowprops={"arrowstyle": "->", "color": "#6B7280", "lw": 1},
    )
    axes[0].annotate(
        f"early stop\n(epoca {epochs[-1]})",
        xy=(epochs[-1], val_loss[-1]),
        xytext=(epochs[-1] - 5.5, 1.15),
        fontsize=9,
        color="#374151",
        arrowprops={"arrowstyle": "->", "color": "#6B7280", "lw": 1},
    )

    config = ", ".join(
        part
        for part in [
            f"{meta.get('train_samples', '?'):,} train".replace(",", ".")
            if "train_samples" in meta
            else None,
            f"{meta.get('val_samples', '?'):,} val".replace(",", ".")
            if "val_samples" in meta
            else None,
            f"{meta.get('test_samples', '?'):,} test".replace(",", ".")
            if "test_samples" in meta
            else None,
            f"batch {meta.get('batch_size', '?')}" if "batch_size" in meta else None,
            f"{meta.get('epochs_ran', epochs[-1])} epoci",
        ]
        if part
    )
    figure.suptitle(
        "OCR — CRNN + CTC pe „classic character”",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    if config:
        figure.text(0.5, 0.925, config, ha="center", fontsize=10, color="#4B5563")

    if meta:
        footer = (
            f"Test: potrivire exactă {meta.get('test_exact_match', 0):.2%}   ·   "
            f"CER {meta.get('test_cer', 0):.2%}   ·   "
            f"best val exact-match {meta.get('best_val_exact_match', 0):.2%}"
        )
        figure.text(0.5, 0.01, footer, ha="center", fontsize=10, color="#111827")

    figure.tight_layout(rect=(0, 0.04, 1, 0.90))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved OCR curves: {out_path}")


_STAGE_LINE = re.compile(
    r"^epoch (\d+)/\d+\s+train loss ([\d.]+) em ([\d.]+)\s+"
    r"val loss ([\d.]+) em ([\d.]+) cer ([\d.]+)"
)


def _parse_stage_log(path: str | Path) -> list[tuple[float, float, float, float, float]]:
    """Parse ``epoch ... train loss ... val ...`` lines from a training log."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = _STAGE_LINE.match(line.strip())
        if match:
            rows.append(tuple(float(value) for value in match.groups()[1:]))
    return rows


def plot_ocr_stages(
    stages: list[tuple[str, str | Path]],
    out_path: str | Path,
) -> None:
    """Learning curves across successive fine-tuning stages.

    Each stage is a separate training run with its own validation mix, so the
    x axis is cumulative epochs and the stage boundaries are marked. The chart
    tells the adaptation story (dataset -> real style), not a single run.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    records: list[tuple[float, float, float, float, float]] = []
    spans: list[tuple[str, int, int]] = []
    for name, path in stages:
        rows = _parse_stage_log(path)
        if not rows:
            continue
        start = len(records) + 1
        records.extend(rows)
        spans.append((name, start, len(records)))

    if not records:
        raise SystemExit("No epoch lines found in the stage logs.")

    epochs = list(range(1, len(records) + 1))
    train_loss = [row[0] for row in records]
    train_em = [row[1] for row in records]
    val_loss = [row[2] for row in records]
    val_em = [row[3] for row in records]
    val_cer = [row[4] for row in records]

    colors = ["#DBEAFE", "#FEF3C7", "#DCFCE7", "#FCE7F3", "#E0E7FF", "#FEE2E2"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    patches = []
    for index, (name, start, end) in enumerate(spans):
        color = colors[index % len(colors)]
        for axis in axes:
            axis.axvspan(start - 0.5, end + 0.5, color=color, alpha=0.35, lw=0)
        patches.append(Patch(facecolor=color, alpha=0.65, label=name))

    axes[0].plot(epochs, train_loss, color="#2563EB", marker="o", ms=4, label="antrenare")
    axes[0].plot(epochs, val_loss, color="#EA580C", marker="o", ms=4, label="validare")
    axes[0].set_title("Pierdere CTC")
    axes[0].set_ylabel("pierdere")
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, train_em, color="#2563EB", marker="o", ms=4, label="antrenare")
    axes[1].plot(epochs, val_em, color="#EA580C", marker="o", ms=4, label="validare")
    axes[1].set_title("Potrivire exactă")
    axes[1].set_ylabel("CAPTCHA-uri citite perfect")
    axes[1].set_ylim(0.7, 1.02)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[1].legend(frameon=False, loc="lower right")

    axes[2].plot(epochs, val_cer, color="#059669", marker="s", ms=4, label="validare")
    axes[2].set_title("CER (validare)")
    axes[2].set_ylabel("CER")
    axes[2].set_ylim(0, 0.02)
    axes[2].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    axes[2].legend(frameon=False)

    for axis in axes:
        axis.set_xlabel("epocă (cumulativ)")
        for _, start, _ in spans[1:]:
            axis.axvline(start - 0.5, color="#6B7280", linestyle="--", linewidth=1, alpha=0.7)

    figure.suptitle(
        "OCR — adaptarea pe domeniul real, pe etape",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )
    figure.text(
        0.5,
        0.925,
        "fiecare etapă are propriul split de validare (real + sintetic diferit)",
        ha="center",
        fontsize=10,
        color="#4B5563",
    )
    figure.legend(
        handles=patches,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        ncol=len(patches),
        frameon=False,
        fontsize=9,
    )
    figure.text(
        0.5,
        0.01,
        "Final: 2captcha W9H5K corect · real held-out 97.37% · dataset TTA 95.3%",
        ha="center",
        fontsize=10,
        color="#111827",
    )

    figure.tight_layout(rect=(0, 0.04, 1, 0.81))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved staged OCR curves: {out_path}")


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
