"""Fine-tune EfficientNet-B0 on the CAPTCHA classes (plus an `other` class).

Two phases (from the README):

    Phase 1: frozen backbone, train only the head. 2-3 epochs, LR 1e-3.
    Phase 2: unfreeze everything. 5-8 epochs, LR 1e-4, AdamW + cosine.

`other` = non-CAPTCHA crops (page screenshots, buttons, icons, dialogs).  It is
collected from ``--other-dir`` when available, otherwise from a deterministic
PIL screenshot generator.  CAPTCHA images are rejected as `other`.

Fast warm-start: ``--init-from weights/classifier.pt`` loads the old backbone
and every old head row whose class name still exists.  Only the new `other`
output row is freshly initialised, so a short 1+2 epoch run is useful.

AMP: mixed precision is enabled by default on CUDA (``--amp`` /
``--no-amp``).  Large batches can use ``--grad-accum-steps`` in addition to
``--batch-size``.

Outputs:
    weights/classifier.pt          best model + class map + metadata (checkpoint dict)
    weights/class_map.json         class_key -> output index
    weights/model_meta.json        input size, classes, val/test accuracy, unknown threshold
    runs/classifier_log.csv        one row per epoch (for the learning curves)
    runs/confusion_matrix.npy      test confusion matrix (for plots.py)
    runs/test_metrics.json         test accuracy + macro-F1
    runs/classification_report.txt per-class precision/recall/F1

Unknown threshold: a deterministic, group-aware calibration split is carved
out of the training rows before fitting.  **Validation is used only for early
stopping/model selection**; the unknown threshold is selected **only on
calibration**, matching the inference rule
``unknown if argmax == other OR max_softmax < threshold``.  The criterion is
balanced accuracy between `other` and CAPTCHA samples.  The value, criterion,
counts and split role are written to both the checkpoint and
``model_meta.json``.

Usage (from the repo root, on a GPU machine):

    python -m training.train_classifier \
        --manifest training/data/manifest.csv \
        --other-dir screenshots/ \
        --init-from weights/classifier.pt \
        --epochs1 1 --epochs2 2 --batch-size 64 --amp

The full-manifest hash check is opt-in (``--check-leakage``) so the legacy
``training/data/manifest.csv`` remains trainable.  For a strict, leak-free run,
build ``training/data/manifest_dedup.csv`` with
``python -m training.data.split --dedupe ...`` and pass both
``--manifest training/data/manifest_dedup.csv --check-leakage``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from training.data.datasets import (
    CaptchaClassificationDataset,
    class_names,
    load_manifest,
)
from training.data.other import (
    DEFAULT_SYNTH_OTHER,
    OTHER_CLASS_KEY,
    check_split_leakage,
    collect_other_rows,
    count_image_files,
)
from training.data.split import _file_hash

UNKNOWN_CRITERION = "balanced_accuracy_on_calibration"
UNKNOWN_RULE = "unknown if argmax == other OR max_softmax < unknown_threshold"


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


def _autocast(device: torch.device, enabled: bool):
    """Return an autocast context; only CUDA has useful fp16 AMP here."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def make_grad_scaler(device: torch.device, enabled: bool):
    """Compatibility wrapper for the AMP GradScaler."""
    enabled = bool(enabled and device.type == "cuda")
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def make_loader(
    rows: list[dict[str, str]],
    class_to_idx: dict[str, int],
    *,
    train: bool,
    batch_size: int,
    workers: int,
    size: int,
    drop_last: bool = False,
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
        drop_last=drop_last,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    *,
    train: bool,
    amp: bool = False,
    scaler: Any | None = None,
    grad_accum_steps: int = 1,
    freeze_backbone: bool = False,
) -> tuple[float, float]:
    """One pass over the loader. Returns (mean loss, accuracy).

    ``freeze_backbone`` keeps frozen features in eval mode so BatchNorm running
    statistics cannot drift during the head-only phase.  This matters after a
    warm start: ``model.train()`` alone would update BN stats even when all
    feature parameters have ``requires_grad=False``.
    """
    model.train(train)
    if train and freeze_backbone and hasattr(model, "features"):
        model.features.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    grad_accum_steps = max(1, int(grad_accum_steps))

    if train and optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    with torch.set_grad_enabled(train), _autocast(device, amp):
        for step, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)

            if train and optimizer is not None:
                scaled_loss = loss / grad_accum_steps
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                should_step = (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader)
                if should_step:
                    if scaler is not None and scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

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
    amp: bool = False,
    grad_accum_steps: int = 1,
    freeze_backbone: bool = False,
) -> tuple[float, dict[str, torch.Tensor] | None]:
    """Train one phase and keep the best validation checkpoint."""
    criterion = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    scaler = make_grad_scaler(device, amp)

    write_header = not log_path.exists()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        started = time.time()
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            train=True,
            amp=amp,
            scaler=scaler,
            grad_accum_steps=grad_accum_steps,
            freeze_backbone=freeze_backbone,
        )
        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
            train=False,
            amp=amp,
        )
        # Log the LR actually used for this epoch, before the scheduler moves.
        epoch_lr = optimizer.param_groups[0]["lr"]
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
                    [
                        "epoch",
                        "phase",
                        "train_loss",
                        "train_acc",
                        "val_loss",
                        "val_acc",
                        "lr",
                    ]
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
                    f"{epoch_lr:.8f}",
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
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    amp: bool = False,
) -> tuple[float, list[int], list[int]]:
    """Return (accuracy, true labels, predicted labels)."""
    model.eval()
    correct = 0
    total = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    with _autocast(device, amp):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            predictions = logits.argmax(dim=1).cpu()
            y_true.extend(targets.tolist())
            y_pred.extend(predictions.tolist())
            correct += (predictions == targets).sum().item()
            total += targets.size(0)

    return correct / max(total, 1), y_true, y_pred


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    amp: bool = False,
) -> tuple[list[int], np.ndarray]:
    """Return (true labels, softmax probabilities) for a loader."""
    model.eval()
    labels: list[int] = []
    chunks: list[torch.Tensor] = []

    with _autocast(device, amp):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            chunks.append(torch.softmax(logits, dim=1).float().cpu())
            labels.extend(targets.tolist())

    if not chunks:
        return labels, np.zeros((0, 0), dtype=np.float32)
    return labels, torch.cat(chunks).numpy()


def select_unknown_threshold(
    y_true: Iterable[int],
    probabilities: np.ndarray,
    other_index: int,
    *,
    criterion: str = UNKNOWN_CRITERION,
    selected_on: str = "calibration",
) -> dict[str, Any]:
    """Pick the unknown threshold on the calibration split only.

    This mirrors the inference contract exactly:
    ``unknown = (argmax == other) or (max_softmax < threshold)``.

    ``threshold`` only affects samples whose argmax is a CAPTCHA class: those
    with a low top-1 probability become unknown.  The selected threshold
    maximises balanced accuracy ``(recall_other + recall_captcha) / 2`` on the
    calibration split.  Ties prefer higher CAPTCHA recall, then the **lower**
    threshold (fewer unnecessary abstentions).  Candidate 1.0 is excluded: for
    the max-softmax rule it degenerates into rejecting every non-perfect
    prediction and is not a useful calibrated operating point.
    """
    labels = np.asarray(list(y_true), dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)

    base = {
        "criterion": criterion,
        "criterion_description": (
            "maximise (recall_other + recall_captcha) / 2 on the calibration "
            "split under the inference rule: argmax==other OR "
            "max_softmax < threshold"
        ),
        "rule": UNKNOWN_RULE,
        "selected_on": selected_on,
        "score": "max_softmax_with_argmax_other_shortcut",
        "threshold": None,
        "balanced_accuracy": None,
        "other_recall": None,
        "captcha_recall": None,
        "n_calibration": int(labels.size),
        "n_calibration_other": int((labels == other_index).sum()),
        "n_calibration_captcha": int((labels != other_index).sum()),
    }

    if labels.size == 0 or probs.ndim != 2 or probs.shape[1] <= other_index:
        base["reason"] = "empty calibration set or invalid other index"
        return base

    positive = labels == other_index
    n = labels.size
    total_pos = int(positive.sum())
    total_neg = n - total_pos

    if total_pos == 0 or total_neg == 0:
        base["reason"] = "calibration split needs both `other` and CAPTCHA samples"
        return base

    predicted_other = probs.argmax(axis=1) == other_index
    max_probability = probs.max(axis=1)

    # Exclude threshold 1.0 and anything above it: with `<`, 1.0 rejects every
    # sample whose max probability is not exactly 1.  Keep 0.0 as a valid point.
    usable = max_probability[max_probability < 1.0]
    candidates = np.unique(np.concatenate(([0.0], usable)))
    candidates = np.clip(candidates, 0.0, np.nextafter(1.0, 0.0))

    other_recall = np.empty(candidates.size, dtype=np.float64)
    captcha_recall = np.empty(candidates.size, dtype=np.float64)
    for index, threshold in enumerate(candidates):
        unknown = predicted_other | (max_probability < threshold)
        true_pos = int(np.count_nonzero(unknown & positive))
        true_neg = int(np.count_nonzero(~unknown & ~positive))
        other_recall[index] = true_pos / total_pos
        captcha_recall[index] = true_neg / total_neg

    balanced = 0.5 * (other_recall + captcha_recall)
    # Primary: balanced accuracy; then CAPTCHA recall; then lower threshold.
    best = int(
        np.lexsort((-candidates, captcha_recall, balanced))[-1]
    )
    base.update(
        {
            "threshold": float(candidates[best]),
            "balanced_accuracy": float(balanced[best]),
            "other_recall": float(other_recall[best]),
            "captcha_recall": float(captcha_recall[best]),
            "predicted_other_shortcut": True,
            "threshold_1_excluded": True,
        }
    )
    return base


def _checkpoint_parts(path: str | Path) -> tuple[dict[str, torch.Tensor], Any, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
        class_map = checkpoint.get("class_map")
        classes = checkpoint.get("classes")
    else:
        state = checkpoint
        class_map = None
        classes = None

    if isinstance(state, dict) and state and all(
        key.startswith("module.") for key in state
    ):
        state = {key[7:]: value for key, value in state.items()}
    return state, class_map, classes


def warm_start_from_checkpoint(
    model: nn.Module,
    init_from: str | Path,
    *,
    class_to_idx: dict[str, int],
) -> dict[str, Any]:
    """Load an old classifier, keeping matching backbone + head rows.

    Old class indices are mapped by **class name**.  Classes that do not exist
    any more are dropped, and new classes (typically `other`) keep the fresh
    head initialisation.  If a sibling ``class_map.json`` exists it is used;
    otherwise the checkpoint's embedded map/classes, or a sorted fallback that
    removes `other` from the new class list, is used.
    """
    path = Path(init_from)
    if not path.exists():
        raise FileNotFoundError(f"--init-from checkpoint not found: {path}")

    old_state, old_map, old_classes = _checkpoint_parts(path)
    if old_map is None:
        sibling = path.parent / "class_map.json"
        if sibling.exists():
            old_map = json.loads(sibling.read_text(encoding="utf-8"))
    if old_map is None and old_classes:
        old_map = {str(name): index for index, name in enumerate(old_classes)}
    old_map = (
        {str(name): int(index) for name, index in old_map.items()}
        if isinstance(old_map, dict)
        else None
    )

    head_weight_key = next(
        (key for key in old_state if key.endswith("classifier.1.weight")), None
    )
    head_bias_key = next(
        (key for key in old_state if key.endswith("classifier.1.bias")), None
    )

    old_head_rows = (
        int(old_state[head_weight_key].shape[0]) if head_weight_key else None
    )
    if old_map is None and old_head_rows is not None:
        # Backwards-compatible fallback for old 18-class checkpoints: the old
        # classes were sorted and `other` is the newly inserted name.
        new_names = [
            name
            for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
            if name != OTHER_CLASS_KEY
        ]
        if len(new_names) == old_head_rows:
            old_map = {name: index for index, name in enumerate(new_names)}

    current = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    copied_keys = 0
    skipped_keys: list[str] = []
    copied_classes: list[str] = []
    copied_new_indices: set[int] = set()

    for key, value in old_state.items():
        if key not in current:
            skipped_keys.append(key)
            continue

        if key == head_weight_key:
            # Always map the head by class NAME, even when n_classes matches.
            # Old {a,b} -> new {a,c} must leave c fresh and never copy b->c.
            new_head = current[key].clone()
            if old_map is not None:
                for name, old_index in old_map.items():
                    if name not in class_to_idx:
                        continue
                    new_index = class_to_idx[name]
                    if old_index >= value.shape[0] or new_index >= new_head.shape[0]:
                        continue
                    new_head[new_index] = value[old_index]
                    copied_new_indices.add(new_index)
                    copied_classes.append(name)
            elif current[key].shape == value.shape:
                new_head = value.detach().clone()
                copied_new_indices.update(range(new_head.shape[0]))
                copied_classes.extend(
                    name
                    for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
                )
            current[key] = new_head
            copied_keys += 1
            continue

        if key == head_bias_key:
            new_bias = current[key].clone()
            if old_map is not None:
                for name, old_index in old_map.items():
                    if name not in class_to_idx:
                        continue
                    new_index = class_to_idx[name]
                    if old_index >= value.shape[0] or new_index >= new_bias.shape[0]:
                        continue
                    new_bias[new_index] = value[old_index]
                    copied_new_indices.add(new_index)
                    copied_classes.append(name)
            elif current[key].shape == value.shape:
                new_bias = value.detach().clone()
                copied_new_indices.update(range(new_bias.shape[0]))
                copied_classes.extend(
                    name
                    for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
                )
            current[key] = new_bias
            copied_keys += 1
            continue

        if current[key].shape == value.shape:
            current[key] = value.detach().clone()
            copied_keys += 1
        else:
            skipped_keys.append(key)

    if head_weight_key is None:
        head_mode = "no-head"
    elif len(copied_new_indices) == len(class_to_idx):
        head_mode = "full"
    else:
        head_mode = "partial"

    initialized_classes = [
        name
        for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
        if class_to_idx[name] not in copied_new_indices
    ]

    model.load_state_dict(current, strict=True)
    return {
        "path": str(path),
        "head_mode": head_mode,
        "copied_keys": copied_keys,
        "copied_classes": sorted(set(copied_classes)),
        "initialized_classes": sorted(set(initialized_classes)),
        "old_num_classes": old_head_rows,
        "new_num_classes": len(class_to_idx),
        "skipped_keys": sorted(skipped_keys),
    }


def build_checkpoint(
    model: nn.Module,
    *,
    class_to_idx: dict[str, int],
    classes: list[str],
    input_size: int,
    unknown_meta: dict[str, Any],
    model_meta: dict[str, Any],
) -> dict[str, Any]:
    """Checkpoint payload understood by perception.classifier (state_dict key)."""
    return {
        "state_dict": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
        "class_map": dict(class_to_idx),
        "classes": list(classes),
        "input_size": int(input_size),
        "unknown_threshold": unknown_meta.get("threshold"),
        "unknown_criterion": unknown_meta.get("criterion"),
        "unknown_threshold_meta": unknown_meta,
        "model_meta": model_meta,
    }


def validate_image_paths(rows: Iterable[dict[str, str]], *, context: str) -> None:
    """Fail clearly before any hashing/open when manifest images are missing."""
    missing: list[tuple[str, str]] = []
    for row in rows:
        image = row.get("image")
        if not image:
            continue
        if not Path(image).is_file():
            missing.append((row.get("class_key", "?"), image))
    if missing:
        examples = ", ".join(f"{class_key}: {path}" for class_key, path in missing[:5])
        raise SystemExit(
            f"{context}: {len(missing)} image path(s) do not exist: {examples}. "
            "Rebuild/copy the dataset or fix the manifest before training."
        )


def split_calibration_rows(
    rows: Iterable[dict[str, str]],
    *,
    fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Split a group-aware calibration set out of the *training* rows.

    Groups are byte-identical images (hash), so a hash can never appear in both
    fit and calibration.  Groups are assigned per class to keep both CAPTCHA
    and `other` represented.  The input is normally only rows with
    ``split == "train"``; val/test are never touched here.
    Classes with a single duplicate group are simply kept in training.

    Returns ``(fit_rows, calibration_rows)`` and mutates the rows' ``split``
    field to ``"train"`` / ``"calibration"``.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("calibration fraction must be in (0, 1)")

    rows = list(rows)
    validate_image_paths(rows, context="calibration split")
    fit_rows: list[dict[str, str]] = []
    calibration_rows: list[dict[str, str]] = []
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if not row.get("image"):
            row["split"] = "train"
            fit_rows.append(row)
            continue
        digest = _file_hash(row["image"])
        groups.setdefault(digest, []).append(row)

    by_class: dict[str, list[list[dict[str, str]]]] = {}
    mixed_groups: list[list[dict[str, str]]] = []
    for digest in sorted(groups):
        group = groups[digest]
        class_keys = {row["class_key"] for row in group}
        if len(class_keys) != 1:
            # A mixed-class duplicate group cannot be split by class safely.
            mixed_groups.append(group)
            continue
        by_class.setdefault(next(iter(class_keys)), []).append(group)

    rng = random.Random(seed)

    for class_key in sorted(by_class):
        class_groups = by_class[class_key]
        rng.shuffle(class_groups)
        total = sum(len(group) for group in class_groups)
        chosen: list[list[dict[str, str]]] = []
        if len(class_groups) >= 2:
            target = max(1, min(int(round(total * fraction)), total - 1))
            count = 0
            for group in class_groups:
                if chosen and count >= target:
                    break
                chosen.append(group)
                count += len(group)
            while chosen and sum(len(group) for group in chosen) >= total:
                chosen.pop()

        chosen_ids = {id(group) for group in chosen}
        for group in chosen:
            for row in group:
                row["split"] = "calibration"
                calibration_rows.append(row)
        for group in class_groups:
            if id(group) in chosen_ids:
                continue
            for row in group:
                row["split"] = "train"
                fit_rows.append(row)

    for group in mixed_groups:
        for row in group:
            row["split"] = "train"
            fit_rows.append(row)

    return fit_rows, calibration_rows


def filter_other_rows(
    rows: Iterable[dict[str, str]], *, drop_other: bool
) -> tuple[list[dict[str, str]], int]:
    """Drop manifest `other` rows when training explicitly without `other`.

    Returns (kept_rows, dropped_count).  ``--no-other`` is therefore a clear
    "remove the class entirely" switch, not just "do not add new rows".
    """
    rows = list(rows)
    if not drop_other:
        return rows, 0
    kept = [row for row in rows if row.get("class_key") != OTHER_CLASS_KEY]
    return kept, len(rows) - len(kept)


def maybe_split_calibration(
    rows: Iterable[dict[str, str]],
    *,
    enabled: bool,
    fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]], bool, str]:
    """Split calibration only when enabled and both classes are available.

    If calibration is disabled (e.g. ``--no-other``) or the group structure
    cannot produce CAPTCHA+other calibration rows, training rows are returned
    unchanged and no error is raised for single-group classes.
    """
    rows = list(rows)
    if not enabled:
        return rows, [], False, "disabled"

    fit_rows, calibration_rows = split_calibration_rows(
        rows, fraction=fraction, seed=seed
    )
    calibration_classes = {row["class_key"] for row in calibration_rows}
    if (
        not calibration_rows
        or OTHER_CLASS_KEY not in calibration_classes
        or len(calibration_classes) < 2
    ):
        # Restore training rows exactly as they were before the split attempt.
        for row in rows:
            row["split"] = "train"
        return rows, [], False, "calibration unavailable (needs other + captcha groups)"
    return fit_rows, calibration_rows, True, "ok"


def collect_other_mixture(
    *,
    other_dir: str | Path | None,
    cache_dir: str | Path | None,
    synth_count: int,
    captcha_rows: Iterable[dict[str, Any]],
    dataset_root: str | Path | None,
    real_eval_dir: str | Path | None,
    seed: int,
) -> tuple[list[dict[str, str]], str, dict[str, int]]:
    """Collect real screenshots and synthetic screenshots independently.

    Each source gets its own leakage-free train/val/test split.  When both are
    requested they are concatenated; the global leakage check then runs over
    the merged rows (and later over manifest + calibration).
    """
    real_rows, _ = collect_other_rows(
        other_dir=other_dir,
        cache_dir=cache_dir,
        synth_count=0,
        captcha_rows=captcha_rows,
        dataset_root=dataset_root,
        real_eval_dir=real_eval_dir,
        seed=seed,
    )
    synthetic_rows, _ = collect_other_rows(
        other_dir=None,
        cache_dir=cache_dir,
        synth_count=synth_count,
        captcha_rows=captcha_rows,
        dataset_root=dataset_root,
        real_eval_dir=real_eval_dir,
        seed=seed,
    )
    rows = real_rows + synthetic_rows
    if real_rows and synthetic_rows:
        source = "real+synthetic"
    elif real_rows:
        source = "real"
    elif synthetic_rows:
        source = "synthetic"
    else:
        source = "none"
    return rows, source, {
        "real": len(real_rows),
        "synthetic": len(synthetic_rows),
    }


def _split_counts(rows: Iterable[dict[str, str]]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {
        "train": {},
        "val": {},
        "test": {},
    }
    for row in rows:
        counts.setdefault(row["split"], {})
        counts[row["split"]][row["class_key"]] = (
            counts[row["split"]].get(row["class_key"], 0) + 1
        )
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train the CAPTCHA classifier (with an `other` class)."
    )
    parser.add_argument("--manifest", default="training/data/manifest.csv")
    parser.add_argument("--out-dir", default="weights")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=None,
        help="batch size for validation/test (default: --batch-size)",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="gradient accumulation; effective batch = batch-size * this",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs1", type=int, default=3)
    parser.add_argument("--epochs2", type=int, default=8)
    parser.add_argument(
        "--calibration-fraction",
        type=float,
        default=0.1,
        help=(
            "group-aware fraction of training rows held out for unknown-threshold "
            "calibration (default: 0.1); val stays for early stopping"
        ),
    )
    parser.add_argument("--lr1", type=float, default=1e-3)
    parser.add_argument("--lr2", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"]
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="CUDA mixed precision (default: on)",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="warm-start checkpoint, e.g. weights/classifier.pt",
    )

    parser.add_argument(
        "--other-dir",
        default=None,
        help="directory with real non-CAPTCHA screenshots (buttons/icons/pages)",
    )
    parser.add_argument(
        "--other-synth",
        type=int,
        default=None,
        help=(
            "number of synthetic `other` images to generate; default: "
            f"{DEFAULT_SYNTH_OTHER} when --other-dir is missing/empty, otherwise 0. "
            "If both --other-dir and an explicit count are given, real and "
            "synthetic are combined."
        ),
    )
    parser.add_argument(
        "--other-cache-dir",
        default=None,
        help="where synthetic `other` images are cached (default: <runs-dir>/other_synth)",
    )
    parser.add_argument(
        "--dataset-root",
        default="dataset/dataset",
        help="CAPTCHA dataset root; files under it are rejected as `other`",
    )
    parser.add_argument(
        "--real-eval-dir",
        default="data/real_eval",
        help="real-eval fixture root; it and byte-identical copies are rejected as `other`",
    )
    parser.add_argument(
        "--no-other",
        action="store_true",
        help="train without `other`: drop existing other rows from the manifest and add none",
    )
    parser.add_argument(
        "--check-leakage",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "opt-in full-manifest hash check for split leakage and CAPTCHA "
            "images used as `other`; use with manifest_dedup.csv (default: off, "
            "backward-compatible with the legacy manifest)"
        ),
    )
    args = parser.parse_args(argv)

    if not args.check_leakage:
        print(
            "Leakage check: off (backward-compatible default). "
            "Use --check-leakage with manifest_dedup.csv for strict training."
        )

    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if device.type == "cpu":
        print(
            "WARNING: training on CPU. EfficientNet-B0 will be very slow.\n"
            "         Use RunPod or a GPU machine (cloud GPU is allowed)."
        )

    rows = load_manifest(args.manifest)
    if not rows:
        raise SystemExit(f"No rows in {args.manifest}.")

    rows, dropped_other = filter_other_rows(rows, drop_other=args.no_other)
    if args.no_other:
        print(
            f"--no-other: dropped {dropped_other} existing `other` row(s); "
            "the model will have no `other` class."
        )

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_other = [
        row for row in rows if row["class_key"] == OTHER_CLASS_KEY
    ]
    other_source = "disabled" if args.no_other else "manifest"
    other_counts = {"real": 0, "synthetic": 0}
    if not args.no_other and not existing_other:
        real_other_count = count_image_files(args.other_dir)
        if args.other_synth is not None:
            synth_count = args.other_synth
        elif real_other_count > 0:
            synth_count = 0
        else:
            synth_count = DEFAULT_SYNTH_OTHER
            if args.other_dir:
                print(
                    f"--other-dir has no images ({args.other_dir}); "
                    f"falling back to {synth_count} synthetic screenshot(s)."
                )

        cache_dir = Path(args.other_cache_dir) if args.other_cache_dir else (
            runs_dir / "other_synth"
        )
        other_rows, other_source, other_counts = collect_other_mixture(
            other_dir=args.other_dir,
            cache_dir=cache_dir,
            synth_count=synth_count,
            captcha_rows=rows,
            dataset_root=args.dataset_root,
            real_eval_dir=args.real_eval_dir,
            seed=args.seed,
        )
        if other_rows:
            rows = rows + other_rows
            print(
                f"Added {len(other_rows)} `other` rows: "
                f"real={other_counts['real']} synthetic={other_counts['synthetic']} "
                f"source={other_source}. "
                f"cache={cache_dir if other_counts['synthetic'] else '-'}"
            )
        else:
            print("WARNING: no `other` rows added; model will only know CAPTCHA classes.")
    elif existing_other:
        other_counts = {
            "manifest": len(existing_other),
            "real": 0,
            "synthetic": 0,
        }
        print(f"Manifest already contains {len(existing_other)} `other` rows.")
        if args.other_dir or args.other_synth:
            print("Ignoring --other-dir/--other-synth because `other` is in the manifest.")

    raw_train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if not raw_train_rows:
        raise SystemExit(
            f"No training rows in {args.manifest}. "
            "Run: python -m training.data.split"
        )
    if not val_rows:
        raise SystemExit(
            "No validation rows: validation is needed for early stopping/model selection."
        )

    validate_image_paths(rows, context=args.manifest)
    has_other = any(row["class_key"] == OTHER_CLASS_KEY for row in rows)
    calibration_requested = not args.no_other and has_other

    # P1.4: calibration is carved out of TRAINING rows before fitting, group-
    # aware by exact image hash. Val is never used for threshold selection.
    # With --no-other (or no usable calibration groups) training stays intact.
    train_rows, calibration_rows, calibration_enabled, calibration_reason = (
        maybe_split_calibration(
            raw_train_rows,
            enabled=calibration_requested,
            fraction=args.calibration_fraction,
            seed=args.seed,
        )
    )
    if calibration_enabled and not train_rows:
        raise SystemExit("Calibration split consumed all training rows.")
    if not calibration_enabled:
        print(
            f"Calibration: skipped ({calibration_reason}); "
            "training rows are unchanged and no unknown threshold will be fitted."
        )

    if args.check_leakage:
        try:
            check_split_leakage(rows)
        except ValueError as exc:
            raise SystemExit(f"Dataset/split validation failed: {exc}") from exc

    names = class_names(rows)
    class_to_idx = {name: index for index, name in enumerate(names)}
    other_index = class_to_idx.get(OTHER_CLASS_KEY)
    counts = _split_counts(rows)

    print(
        f"device={device}  amp={bool(args.amp and device.type == 'cuda')}  "
        f"classes={len(names)}  "
        f"fit={len(train_rows)} calibration={len(calibration_rows)} "
        f"val={len(val_rows)} test={len(test_rows)}"
    )
    if other_index is not None:
        print(
            "other counts: "
            f"fit={counts['train'].get(OTHER_CLASS_KEY, 0)} "
            f"calibration={counts.get('calibration', {}).get(OTHER_CLASS_KEY, 0)} "
            f"val={counts['val'].get(OTHER_CLASS_KEY, 0)} "
            f"test={counts['test'].get(OTHER_CLASS_KEY, 0)}"
        )

    eval_batch_size = args.eval_batch_size or args.batch_size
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
        batch_size=eval_batch_size,
        workers=args.workers,
        size=args.size,
    )
    calibration_loader = (
        make_loader(
            calibration_rows,
            class_to_idx,
            train=False,
            batch_size=eval_batch_size,
            workers=args.workers,
            size=args.size,
        )
        if calibration_rows
        else None
    )
    test_loader = make_loader(
        test_rows,
        class_to_idx,
        train=False,
        batch_size=eval_batch_size,
        workers=args.workers,
        size=args.size,
    )

    model = build_model(len(names))
    warm_start_info: dict[str, Any] | None = None
    if args.init_from:
        try:
            warm_start_info = warm_start_from_checkpoint(
                model, args.init_from, class_to_idx=class_to_idx
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            raise SystemExit(f"Warm start failed: {exc}") from exc
        print(
            f"Warm start: {warm_start_info['path']}  "
            f"head={warm_start_info['head_mode']}  "
            f"copied={len(warm_start_info['copied_classes'])} classes  "
            f"fresh={warm_start_info['initialized_classes']}"
        )
    model = model.to(device)

    log_path = runs_dir / "classifier_log.csv"
    if log_path.exists():
        log_path.unlink()

    # ---- Phase 1: freeze the backbone, train only the head -----------------
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    best_acc = -1.0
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
        amp=args.amp,
        grad_accum_steps=args.grad_accum_steps,
        freeze_backbone=True,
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
        amp=args.amp,
        grad_accum_steps=args.grad_accum_steps,
    )

    # ---- Save the best model ----------------------------------------------
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # ---- Unknown threshold: CALIBRATION ONLY (val is early stopping) ------
    unknown_meta: dict[str, Any] = {
        "threshold": None,
        "criterion": UNKNOWN_CRITERION,
        "rule": UNKNOWN_RULE,
        "selected_on": "calibration" if calibration_rows else None,
        "reason": (
            "model has no `other` class"
            if other_index is None
            else "calibration split unavailable"
        ),
    }
    if other_index is not None and calibration_loader is not None:
        calibration_labels, calibration_probs = predict_probabilities(
            model, calibration_loader, device, amp=args.amp
        )
        unknown_meta = select_unknown_threshold(
            calibration_labels, calibration_probs, other_index
        )
        if unknown_meta["threshold"] is not None:
            print(
                f"Unknown threshold (calibration only): "
                f"{unknown_meta['threshold']:.4f}  "
                f"balanced_acc={unknown_meta['balanced_accuracy']:.4f}  "
                f"other_recall={unknown_meta['other_recall']:.4f}  "
                f"captcha_recall={unknown_meta['captcha_recall']:.4f}"
            )
        else:
            print(f"Unknown threshold not calibrated: {unknown_meta.get('reason')}")
    elif other_index is not None:
        print(
            "Unknown threshold not calibrated: no calibration split "
            "(single-group classes or --no-other)."
        )

    # ---- Test set metrics --------------------------------------------------
    test_acc, y_true, y_pred = evaluate(
        model, test_loader, device, amp=args.amp
    )
    print(f"\nTest accuracy: {test_acc:.4f}")

    macro_f1 = None
    try:
        from sklearn.metrics import (
            classification_report,
            confusion_matrix,
            f1_score,
        )

        labels = list(range(len(names)))
        macro_f1 = float(
            f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        )
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=names,
            zero_division=0,
        )
        np.save(runs_dir / "confusion_matrix.npy", matrix)
        (runs_dir / "classification_report.txt").write_text(
            report, encoding="utf-8"
        )
        (runs_dir / "test_metrics.json").write_text(
            json.dumps(
                {"test_accuracy": test_acc, "macro_f1": macro_f1},
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Macro-F1: {macro_f1:.4f}")
        print(report)
    except ImportError:
        print("scikit-learn not installed: skipping F1 / confusion matrix.")

    meta = {
        "input_size": args.size,
        "classes": names,
        "num_classes": len(names),
        "has_other": other_index is not None,
        "other_class_index": other_index,
        "other_source": other_source if other_index is not None else None,
        "other_counts": other_counts if other_index is not None else None,
        "split_counts": counts,
        "calibration": {
            "enabled": calibration_enabled,
            "reason": calibration_reason,
            "fraction": args.calibration_fraction,
            "seed": args.seed,
            "rows": len(calibration_rows),
            "counts": counts.get("calibration", {}),
            "selected_on": "calibration" if calibration_enabled else None,
            "purpose": "unknown-threshold selection only",
        },
        "validation_purpose": "early stopping and model selection only",
        "best_val_accuracy": best_acc,
        "test_accuracy": test_acc,
        "macro_f1": macro_f1,
        "unknown_threshold": unknown_meta.get("threshold"),
        "unknown_criterion": unknown_meta.get("criterion"),
        "unknown_rule": unknown_meta.get("rule"),
        "unknown_threshold_meta": unknown_meta,
        "warm_start": warm_start_info,
        "amp": bool(args.amp and device.type == "cuda"),
        "batch_size": args.batch_size,
        "eval_batch_size": eval_batch_size,
        "grad_accum_steps": args.grad_accum_steps,
    }

    (out_dir / "class_map.json").write_text(
        json.dumps(class_to_idx, indent=2), encoding="utf-8"
    )
    (out_dir / "model_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    checkpoint = build_checkpoint(
        model,
        class_to_idx=class_to_idx,
        classes=names,
        input_size=args.size,
        unknown_meta=unknown_meta,
        model_meta=meta,
    )
    torch.save(checkpoint, out_dir / "classifier.pt")

    print(f"\nWeights: {out_dir / 'classifier.pt'}")
    print(f"Class map: {out_dir / 'class_map.json'}")
    print(f"Meta:      {out_dir / 'model_meta.json'}")
    print(f"Logs:      {runs_dir}")


if __name__ == "__main__":
    main()
