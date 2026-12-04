"""Fine-tune EfficientNet-B0 on the 18 CAPTCHA classes.

Two phases (from the README):

    Phase 1: frozen backbone, train only the head. 2-3 epochs, LR 1e-3.
    Phase 2: unfreeze everything. 5-8 epochs, LR 1e-4, AdamW + cosine.

Outputs:
    weights/classifier.pt          best model weights
    weights/class_map.json         class_key -> output index
    weights/model_meta.json        input size, classes, val/test accuracy
    runs/classifier_log.csv        one row per epoch (for the learning curves)
    runs/confusion_matrix.npy      test confusion matrix (for plots.py)
    runs/test_metrics.json         test accuracy + macro-F1
    runs/classification_report.txt per-class precision/recall/F1

Usage (from the repo root, on a GPU machine):

    python -m training.train_classifier \
        --manifest training/data/manifest.csv \
        --epochs1 3 --epochs2 8
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from training.data.datasets import (
    CaptchaClassificationDataset,
    class_names,
    load_manifest,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(n_classes: int) -> nn.Module:
    """EfficientNet-B0 with a fresh 1280 -> n_classes head."""
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, n_classes),
    )
    return model


def make_loader(
    rows: list[dict[str, str]],
    class_to_idx: dict[str, int],
    *,
    train: bool,
    batch_size: int,
    workers: int,
    size: int,
) -> DataLoader:
    dataset = CaptchaClassificationDataset(
        rows, class_to_idx, train=train, size=size
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    *,
    train: bool,
) -> tuple[float, float]:
    """One pass over the loader. Returns (mean loss, accuracy)."""
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(train):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, targets)

            if train and optimizer is not None:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def train_phase(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    phase: str,
    log_path: Path,
    best_acc: float,
    best_state: dict[str, torch.Tensor] | None,
) -> tuple[float, dict[str, torch.Tensor] | None]:
    """Train one phase and keep the best validation checkpoint."""
    criterion = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )

    write_header = not log_path.exists()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        started = time.time()
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, None, device, train=False
        )
        scheduler.step()

        print(
            f"[{phase}] epoch {epoch}/{epochs}  "
            f"train loss {train_loss:.4f} acc {train_acc:.4f}  "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}  "
            f"({time.time() - started:.1f}s)"
        )

        with log_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(
                    ["epoch", "phase", "train_loss", "train_acc", "val_loss", "val_acc", "lr"]
                )
                write_header = False
            writer.writerow(
                [
                    epoch,
                    phase,
                    f"{train_loss:.6f}",
                    f"{train_acc:.6f}",
                    f"{val_loss:.6f}",
                    f"{val_acc:.6f}",
                    f"{optimizer.param_groups[0]['lr']:.8f}",
                ]
            )

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            print(f"           new best val accuracy: {best_acc:.4f}")

    return best_acc, best_state


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, list[int], list[int]]:
    """Return (accuracy, true labels, predicted labels)."""
    model.eval()
    correct = 0
    total = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        predictions = logits.argmax(dim=1).cpu()
        y_true.extend(targets.tolist())
        y_pred.extend(predictions.tolist())
        correct += (predictions == targets).sum().item()
        total += targets.size(0)

    return correct / max(total, 1), y_true, y_pred


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the CAPTCHA classifier.")
    parser.add_argument("--manifest", default="training/data/manifest.csv")
    parser.add_argument("--out-dir", default="weights")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs1", type=int, default=3)
    parser.add_argument("--epochs2", type=int, default=8)
    parser.add_argument("--lr1", type=float, default=1e-3)
    parser.add_argument("--lr2", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args(argv)

    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cpu":
        print(
            "WARNING: training on CPU. EfficientNet-B0 will be very slow.\n"
            "         Use RunPod or a GPU machine (cloud GPU is allowed)."
        )

    rows = load_manifest(args.manifest)
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    test_rows = [row for row in rows if row["split"] == "test"]

    if not train_rows:
        raise SystemExit(
            f"No training rows in {args.manifest}. "
            "Run: python -m training.data.split"
        )

    names = class_names(rows)
    class_to_idx = {name: index for index, name in enumerate(names)}

    print(
        f"device={device}  classes={len(names)}  "
        f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}"
    )

    train_loader = make_loader(
        train_rows,
        class_to_idx,
        train=True,
        batch_size=args.batch_size,
        workers=args.workers,
        size=args.size,
    )
    val_loader = make_loader(
        val_rows,
        class_to_idx,
        train=False,
        batch_size=args.batch_size,
        workers=args.workers,
        size=args.size,
    )
    test_loader = make_loader(
        test_rows,
        class_to_idx,
        train=False,
        batch_size=args.batch_size,
        workers=args.workers,
        size=args.size,
    )

    model = build_model(len(names)).to(device)
    out_dir = Path(args.out_dir)
    runs_dir = Path(args.runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / "classifier_log.csv"
    if log_path.exists():
        log_path.unlink()

    # ---- Phase 1: freeze the backbone, train only the head -----------------
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    best_acc = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    best_acc, best_state = train_phase(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs1,
        lr=args.lr1,
        device=device,
        phase="head",
        log_path=log_path,
        best_acc=best_acc,
        best_state=best_state,
    )

    # ---- Phase 2: unfreeze everything -------------------------------------
    for parameter in model.features.parameters():
        parameter.requires_grad = True

    best_acc, best_state = train_phase(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs2,
        lr=args.lr2,
        device=device,
        phase="finetune",
        log_path=log_path,
        best_acc=best_acc,
        best_state=best_state,
    )

    # ---- Save the best model ----------------------------------------------
    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(model.state_dict(), out_dir / "classifier.pt")
    (out_dir / "class_map.json").write_text(
        json.dumps(class_to_idx, indent=2), encoding="utf-8"
    )

    # ---- Test set metrics --------------------------------------------------
    test_acc, y_true, y_pred = evaluate(model, test_loader, device)
    print(f"\nTest accuracy: {test_acc:.4f}")

    try:
        from sklearn.metrics import classification_report, confusion_matrix, f1_score

        macro_f1 = f1_score(y_true, y_pred, average="macro")
        matrix = confusion_matrix(y_true, y_pred)
        report = classification_report(
            y_true, y_pred, target_names=names, zero_division=0
        )
        import numpy as np

        np.save(runs_dir / "confusion_matrix.npy", matrix)
        (runs_dir / "classification_report.txt").write_text(report, encoding="utf-8")
        (runs_dir / "test_metrics.json").write_text(
            json.dumps(
                {"test_accuracy": test_acc, "macro_f1": float(macro_f1)},
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Macro-F1: {macro_f1:.4f}")
        print(report)
    except ImportError:
        print("scikit-learn not installed: skipping F1 / confusion matrix.")
        macro_f1 = None

    (out_dir / "model_meta.json").write_text(
        json.dumps(
            {
                "input_size": args.size,
                "classes": names,
                "best_val_accuracy": best_acc,
                "test_accuracy": test_acc,
                "macro_f1": None if macro_f1 is None else float(macro_f1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nWeights: {out_dir / 'classifier.pt'}")
    print(f"Logs:    {runs_dir}")


if __name__ == "__main__":
    main()
