"""Fine-tune the CRNN+CTC OCR reader on ``classic character CAPTCHA``.

Small enough for an 8 GB Apple M2: the CNN runs on MPS, the CTC loss is
computed on CPU when PyTorch's MPS backend does not implement it.

Outputs::

    weights/ocr.pt                  best model + charset + input size
    weights/ocr_chars.json          {"blank": 0, "chars": "..."}
    weights/ocr_meta.json           test exact-match / character error rate
    runs/ocr_log.csv                one row per epoch (learning curves)
    runs/ocr_test_predictions.csv   truth vs prediction on the test split
    runs/plots/ocr_curves.png       loss / exact-match / CER curves

Usage (from the repo root)::

    python -m training.train_ocr \
        --root "dataset/dataset/classic character CAPTCHA" \
        --epochs 25 --batch-size 64
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from perception.ocr import (
    CRNN,
    IMG_HEIGHT,
    IMG_WIDTH,
    chars_to_index,
    greedy_decode,
)
from training.data.ocr_dataset import (
    OCRDataset,
    build_charset,
    collate_ocr_batch,
    scan_samples,
    split_samples,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def check_model_device(
    model: nn.Module,
    device: torch.device,
    *,
    img_height: int = IMG_HEIGHT,
    img_width: int = IMG_WIDTH,
) -> torch.device:
    """Fall back to CPU if the backend cannot run the configured input size."""
    if device.type != "mps":
        return device
    try:
        with torch.no_grad():
            model(torch.zeros(1, 1, img_height, img_width, device=device))
        return device
    except RuntimeError as error:
        print(f"WARNING: MPS cannot run this model ({error}); using CPU.")
        model.to("cpu")
        return torch.device("cpu")


def choose_ctc_device(device: torch.device) -> torch.device:
    """CTCLoss is missing on some MPS builds; do it on CPU in that case."""
    if device.type != "mps":
        return device
    try:
        logits = torch.randn(10, 2, 8, device=device)
        lengths = torch.full((2,), 10, dtype=torch.long, device=device)
        target_lengths = torch.ones(2, dtype=torch.long, device=device)
        targets = torch.tensor([[1], [2]], dtype=torch.long, device=device)
        F.ctc_loss(
            logits.log_softmax(2), targets, lengths, target_lengths, blank=0
        )
        return device
    except RuntimeError:
        print("CTCLoss is not implemented on MPS; computing the loss on CPU.")
        return torch.device("cpu")


def levenshtein(a: str, b: str) -> int:
    """Character-level edit distance (small strings, no dependency needed)."""
    if a == b:
        return 0
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            cost = 0 if char_a == char_b else 1
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + cost)
            )
        previous = current
    return previous[-1]


def make_loader(
    samples: list[tuple[Path, str]],
    char_to_idx: dict[str, int],
    *,
    train: bool,
    batch_size: int,
    workers: int,
    img_height: int,
    img_width: int,
) -> DataLoader:
    dataset = OCRDataset(
        samples,
        char_to_idx,
        train=train,
        img_height=img_height,
        img_width=img_width,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        drop_last=train,
        collate_fn=collate_ocr_batch,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    ctc_device: torch.device,
    idx_to_char: dict[int, str],
    *,
    train: bool,
    log_every: int = 0,
    epoch_label: str = "",
    aux_weight: float = 0.0,
    aux_length: int | None = None,
) -> dict[str, float]:
    """One pass over the loader; returns loss, exact-match and CER."""
    model.train(train)
    total_loss = 0.0
    seen = 0
    exact = 0
    aux_exact = 0
    edits = 0
    target_chars = 0
    started = time.time()

    with torch.set_grad_enabled(train):
        for step, (images, targets, target_lengths) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(ctc_device, non_blocking=True)
            target_lengths = target_lengths.to(ctc_device, non_blocking=True)
            batch_size = images.size(0)

            aux_logits = None
            if aux_weight and aux_length:
                log_probs, aux_logits = model(images, aux_length=aux_length)
            else:
                log_probs = model(images)
            time_steps = log_probs.size(0)
            input_lengths = torch.full(
                (batch_size,), time_steps, dtype=torch.long, device=ctc_device
            )
            loss = criterion(
                log_probs.to(ctc_device),
                targets,
                input_lengths,
                target_lengths,
            )
            if aux_logits is not None:
                aux_loss = F.cross_entropy(
                    aux_logits.reshape(-1, model.n_classes),
                    targets.reshape(-1),
                )
                loss = loss + aux_weight * aux_loss
                aux_exact += int(
                    (aux_logits.argmax(dim=-1) == targets).all(dim=1).sum()
                )

            if train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            results = greedy_decode(log_probs.detach().cpu(), idx_to_char)
            for result, row, length in zip(
                results,
                targets.detach().cpu().tolist(),
                target_lengths.detach().cpu().tolist(),
            ):
                truth = "".join(idx_to_char[index] for index in row[:length])
                exact += int(result.text == truth)
                edits += levenshtein(result.text, truth)
                target_chars += len(truth)

            total_loss += loss.item() * batch_size
            seen += batch_size

            if log_every and step % log_every == 0:
                elapsed = time.time() - started
                rate = seen / max(elapsed, 1e-9)
                remaining = (len(loader.dataset) - seen) / max(rate, 1e-9)
                print(
                    f"  {epoch_label} step {step}/{len(loader)}  "
                    f"loss {total_loss / seen:.4f}  em {exact / seen:.3f}  "
                    f"{rate:.0f} img/s  eta {remaining / 60:.1f} min",
                    flush=True,
                )

    return {
        "loss": total_loss / max(seen, 1),
        "exact_match": exact / max(seen, 1),
        "aux_exact_match": aux_exact / max(seen, 1),
        "cer": edits / max(target_chars, 1),
        "seconds": time.time() - started,
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    charset: str,
    *,
    img_height: int,
    img_width: int,
    hidden_size: int,
    lstm_layers: int,
    aux_length: int | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "crnn",
            "state_dict": model.state_dict(),
            "chars": charset,
            "img_height": img_height,
            "img_width": img_width,
            "hidden_size": hidden_size,
            "lstm_layers": lstm_layers,
            "aux_length": aux_length,
        },
        path,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the CRNN OCR reader.")
    parser.add_argument(
        "--root",
        default="dataset/dataset/classic character CAPTCHA",
        help="folder with the CAPTCHA images (labels are the file names)",
    )
    parser.add_argument(
        "--extra-root",
        action="append",
        default=[],
        help="additional image folder(s) to mix in, e.g. synthetic real-style "
        "CAPTCHAs (repeatable)",
    )
    parser.add_argument("--limit", type=int, default=0, help="0 = all images")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--img-height", type=int, default=IMG_HEIGHT)
    parser.add_argument("--img-width", type=int, default=IMG_WIDTH)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.03)
    parser.add_argument("--test-fraction", type=float, default=0.03)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument(
        "--aux-weight",
        type=float,
        default=0.5,
        help="weight of the fixed-position CE loss that bootstraps CTC "
        "(0 disables it; only used when every label has the same length)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--init",
        default=None,
        help="checkpoint to start from (e.g. weights/ocr_best.pt from a stopped run)",
    )
    parser.add_argument("--out-dir", default="weights")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "cuda":
        # Fixed input size -> let cuDNN pick the fastest kernels.
        torch.backends.cudnn.benchmark = True

    samples = scan_samples(args.root)
    for extra_root in args.extra_root:
        samples.extend(scan_samples(extra_root))
    if args.limit and args.limit < len(samples):
        samples = random.Random(args.seed).sample(samples, args.limit)
    train_samples, val_samples, test_samples = split_samples(
        samples,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    chars = build_charset(samples)
    char_to_idx = chars_to_index(chars)
    idx_to_char = {index: char for char, index in char_to_idx.items()}

    print(
        f"device={device}  chars={len(chars)}  "
        f"train={len(train_samples)} val={len(val_samples)} test={len(test_samples)}"
    )
    print(f"charset: {chars}")

    aux_length: int | None = None
    if args.aux_weight > 0:
        label_lengths = {len(label) for _, label in train_samples}
        if len(label_lengths) == 1:
            aux_length = label_lengths.pop()
            print(f"auxiliary fixed-position head: {aux_length} characters")
        else:
            print("Labels have different lengths; auxiliary head disabled.")

    train_loader = make_loader(
        train_samples,
        char_to_idx,
        train=True,
        batch_size=args.batch_size,
        workers=args.workers,
        img_height=args.img_height,
        img_width=args.img_width,
    )
    val_loader = make_loader(
        val_samples,
        char_to_idx,
        train=False,
        batch_size=args.batch_size,
        workers=args.workers,
        img_height=args.img_height,
        img_width=args.img_width,
    )
    test_loader = make_loader(
        test_samples,
        char_to_idx,
        train=False,
        batch_size=args.batch_size,
        workers=args.workers,
        img_height=args.img_height,
        img_width=args.img_width,
    )

    model = CRNN(
        len(chars) + 1,
        hidden_size=args.hidden_size,
        lstm_layers=args.lstm_layers,
        aux_length=aux_length,
    )
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu", weights_only=True)
        if checkpoint.get("chars") != chars:
            raise SystemExit(
                f"Charset in {args.init} does not match the dataset charset."
            )
        missing, unexpected = model.load_state_dict(
            checkpoint["state_dict"], strict=False
        )
        if missing or unexpected:
            print(
                f"Initialized with missing={len(missing)} "
                f"unexpected={len(unexpected)} keys (aux head changes are fine)."
            )
        print(f"Initialized weights from {args.init}")
    model.to(device)
    device = check_model_device(
        model,
        device,
        img_height=args.img_height,
        img_width=args.img_width,
    )
    ctc_device = choose_ctc_device(device)

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.02
    )

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / "ocr_log.csv"
    log_path.write_text(
        "epoch,train_loss,train_em,val_loss,val_em,val_cer,lr,seconds\n",
        encoding="utf-8",
    )

    best_em = -1.0
    best_cer = 1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            ctc_device,
            idx_to_char,
            train=True,
            log_every=args.log_every,
            epoch_label=f"epoch {epoch}",
            aux_weight=args.aux_weight,
            aux_length=aux_length,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
            ctc_device,
            idx_to_char,
            train=False,
        )
        scheduler.step()

        print(
            f"epoch {epoch}/{args.epochs}  "
            f"train loss {train_metrics['loss']:.4f} em {train_metrics['exact_match']:.4f}  "
            f"val loss {val_metrics['loss']:.4f} em {val_metrics['exact_match']:.4f} "
            f"cer {val_metrics['cer']:.4f}  "
            f"(aux em {train_metrics['aux_exact_match']:.3f}, "
            f"{time.time() - started:.0f}s)",
            flush=True,
        )

        with log_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                [
                    epoch,
                    f"{train_metrics['loss']:.6f}",
                    f"{train_metrics['exact_match']:.6f}",
                    f"{val_metrics['loss']:.6f}",
                    f"{val_metrics['exact_match']:.6f}",
                    f"{val_metrics['cer']:.6f}",
                    f"{optimizer.param_groups[0]['lr']:.8f}",
                    f"{time.time() - started:.1f}",
                ]
            )

        improved = (
            val_metrics["exact_match"] > best_em
            or (
                val_metrics["exact_match"] == best_em
                and val_metrics["cer"] < best_cer
            )
        )
        if improved:
            best_em = val_metrics["exact_match"]
            best_cer = val_metrics["cer"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
            # Save immediately so an interrupted run still leaves a usable model.
            save_checkpoint(
                Path(args.out_dir) / "ocr_best.pt",
                model,
                chars,
                img_height=args.img_height,
                img_width=args.img_width,
                hidden_size=args.hidden_size,
                lstm_layers=args.lstm_layers,
                aux_length=aux_length,
            )
            print(f"  new best val exact-match: {best_em:.4f} (cer {best_cer:.4f})")
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping after {args.patience} epochs without improvement.")
                break

    if best_state is None:
        raise SystemExit("Training produced no checkpoint (empty loaders?).")

    model.load_state_dict(best_state)
    test_metrics = run_epoch(
        model,
        test_loader,
        criterion,
        None,
        device,
        ctc_device,
        idx_to_char,
        train=False,
    )

    out_dir = Path(args.out_dir)
    weights_path = out_dir / "ocr.pt"
    save_checkpoint(
        weights_path,
        model,
        chars,
        img_height=args.img_height,
        img_width=args.img_width,
        hidden_size=args.hidden_size,
        lstm_layers=args.lstm_layers,
        aux_length=aux_length,
    )
    (out_dir / "ocr_chars.json").write_text(
        json.dumps({"blank": 0, "chars": chars}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    meta = {
        "test_exact_match": test_metrics["exact_match"],
        "test_cer": test_metrics["cer"],
        "test_loss": test_metrics["loss"],
        "best_val_exact_match": best_em,
        "best_val_cer": best_cer,
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
        "charset_size": len(chars),
        "aux_length": aux_length,
        "aux_weight": args.aux_weight,
        "img_height": args.img_height,
        "img_width": args.img_width,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "extra_roots": args.extra_root,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "device": device.type,
        "ctc_device": ctc_device.type,
    }
    (out_dir / "ocr_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    # Keep a few concrete test predictions for the report / slides.
    predictions_path = runs_dir / "ocr_test_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "truth", "prediction", "confidence", "correct"])
        model.eval()
        offset = 0
        with torch.inference_mode():
            for images, targets, target_lengths in test_loader:
                results = greedy_decode(
                    model(images.to(device)).cpu(), idx_to_char
                )
                batch_paths = test_samples[offset : offset + images.size(0)]
                offset += images.size(0)
                for result, row, length, (path, _) in zip(
                    results,
                    targets.tolist(),
                    target_lengths.tolist(),
                    batch_paths,
                ):
                    truth = "".join(idx_to_char[index] for index in row[:length])
                    writer.writerow(
                        [str(path), truth, result.text, f"{result.confidence:.4f}",
                         int(result.text == truth)]
                    )

    print(
        f"test exact-match {test_metrics['exact_match']:.4f}  "
        f"CER {test_metrics['cer']:.4f}  -> {weights_path}"
    )

    try:
        from training.plots import plot_ocr_curves

        plot_ocr_curves(
            log_path,
            runs_dir / "plots" / "ocr_curves.png",
            out_dir / "ocr_meta.json",
        )
    except Exception as error:  # plotting must never lose the trained model
        print(f"Could not draw the curves: {error}")


if __name__ == "__main__":
    main()
