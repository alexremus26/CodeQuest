"""Evaluate an OCR checkpoint on a labelled folder.

Labels are the file names (``hIJXnF.png`` or ``hIJXnF__000123.png``).

Examples::

    # original dataset test split (same split as training, seed 42)
    python -m scripts.eval_ocr --weights weights/ocr.pt \
        --root "dataset/dataset/classic character CAPTCHA" --split test

    # same split, 3-view TTA
    python -m scripts.eval_ocr --weights weights/ocr.pt \
        --root "dataset/dataset/classic character CAPTCHA" --split test --tta

    # real-only rows from a combined real + synthetic split
    python -m scripts.eval_ocr --weights weights/ocr.pt \
        --root "dataset/dataset/classic character CAPTCHA" \
        --extra-root data/synthetic_style --split test --domain real --tta

    # all rows from the combined split
    python -m scripts.eval_ocr --weights weights/ocr.pt \
        --root "dataset/dataset/classic character CAPTCHA" \
        --extra-root data/synthetic_style --split test --domain all

    # a standalone synthetic holdout folder
    python -m scripts.eval_ocr --weights weights/ocr.pt \
        --root data/synthetic_eval --split all --tta

    # one image with a known answer (the single-image path uses TTA)
    python -m scripts.eval_ocr --weights weights/ocr.pt \
        --image path/to/crop.png --answer hIJXnF

``--domain`` is applied after the train/validation/test split. ``real`` means
images under ``--root``; ``synthetic`` means images under one of the
``--extra-root`` folders. For a standalone synthetic folder use the default
``--domain all``.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

# Allow ``python scripts/eval_ocr.py`` as well as ``python -m scripts.eval_ocr``.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from perception.ocr import OCR
from training.data.ocr_dataset import scan_samples, split_samples
from training.train_ocr import levenshtein


def _is_under(path: Path, root: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
    except ValueError:
        return False
    return True


def collect_samples(
    root: str | Path, extra_roots: list[str] | tuple[str, ...] = ()
) -> list[tuple[Path, str]]:
    """Scan the main folder, then append every extra root in order."""
    samples = scan_samples(root)
    for extra_root in extra_roots:
        samples.extend(scan_samples(extra_root))
    return samples


def filter_samples(
    samples: list[tuple[Path, str]],
    *,
    root: str | Path,
    extra_roots: list[str] | tuple[str, ...] = (),
    domain: str = "all",
) -> list[tuple[Path, str]]:
    """Keep real (``root``) or synthetic (``extra_roots``) rows.

    ``all`` returns every row. Filtering happens after the split so a combined
    run reproduces the exact same train/val/test assignment as training.
    """
    if domain == "all":
        return list(samples)
    if domain not in {"real", "synthetic"}:
        raise ValueError(f"Unknown domain: {domain!r}")

    extra_paths = [Path(extra) for extra in extra_roots]
    selected: list[tuple[Path, str]] = []
    for path, label in samples:
        is_synthetic = any(_is_under(path, extra) for extra in extra_paths)
        in_domain = is_synthetic if domain == "synthetic" else _is_under(path, Path(root))
        if in_domain:
            selected.append((path, label))
    return selected


def prepare_samples(
    root: str | Path,
    extra_roots: list[str] | tuple[str, ...] = (),
    *,
    split: str = "all",
    domain: str = "all",
    val_fraction: float = 0.03,
    test_fraction: float = 0.03,
    seed: int = 42,
    limit: int = 0,
) -> list[tuple[Path, str]]:
    """Collect, split and domain-filter samples in the training order."""
    samples = collect_samples(root, extra_roots)
    if split != "all":
        train, val, test = split_samples(
            samples,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            seed=seed,
        )
        samples = {"train": train, "val": val, "test": test}[split]
    samples = filter_samples(
        samples, root=root, extra_roots=extra_roots, domain=domain
    )
    if limit and limit < len(samples):
        samples = samples[:limit]
    if not samples:
        raise SystemExit(
            f"No samples left for split={split!r}, domain={domain!r}. "
            "Check --root/--extra-root and the split fractions."
        )
    return samples


def evaluate_folder(
    reader: OCR,
    samples: list[tuple[Path, str]],
    *,
    batch_size: int,
    out_csv: Path | None,
    tta: bool = False,
) -> dict[str, float]:
    exact = 0
    edits = 0
    chars = 0
    started = time.time()
    rows: list[tuple[str, str, str, float, int]] = []
    by_length: dict[int, list[int]] = defaultdict(lambda: [0, 0])

    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        images: list[Image.Image] = []
        for path, _ in chunk:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        if tta:
            results = reader.read_batch_tta(images)
        else:
            results = reader.read_batch(images)
        for (path, truth), result in zip(chunk, results):
            ok = int(result.text == truth)
            exact += ok
            edits += levenshtein(result.text, truth)
            chars += len(truth)
            by_length[len(truth)][0] += ok
            by_length[len(truth)][1] += 1
            rows.append((str(path), truth, result.text, result.confidence, ok))

    elapsed = time.time() - started
    total = len(samples)
    metrics = {
        "n": total,
        "exact_match": exact / max(total, 1),
        "cer": edits / max(chars, 1),
        "seconds": elapsed,
        "images_per_second": total / max(elapsed, 1e-9),
    }

    mode = "tta" if tta else "single"
    print(
        f"n={total}  mode={mode}  exact-match {metrics['exact_match']:.4f}  "
        f"CER {metrics['cer']:.4f}  ({metrics['images_per_second']:.0f} img/s)"
    )
    for length in sorted(by_length):
        correct, count = by_length[length]
        print(f"  length {length}: {correct}/{count} = {correct / count:.2%}")

    if out_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "truth", "prediction", "confidence", "correct"])
            writer.writerows(rows)
        print(f"predictions -> {out_csv}")

    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the OCR checkpoint.")
    parser.add_argument("--weights", default="weights/ocr.pt")
    parser.add_argument("--root", default=None, help="folder with labelled images")
    parser.add_argument(
        "--extra-root",
        action="append",
        default=[],
        help="additional labelled folder(s), e.g. synthetic data (repeatable)",
    )
    parser.add_argument(
        "--domain",
        default="all",
        choices=["all", "real", "synthetic"],
        help="post-split filter: real=--root, synthetic=--extra-root(s)",
    )
    parser.add_argument(
        "--split", default="all", choices=["all", "train", "val", "test"]
    )
    parser.add_argument("--val-fraction", type=float, default=0.03)
    parser.add_argument("--test-fraction", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--tta",
        action="store_true",
        help="use the 3-view TTA path for folder evaluation",
    )
    parser.add_argument("--out", default=None, help="CSV with predictions")
    parser.add_argument("--image", default=None, help="single image to read")
    parser.add_argument("--answer", default=None, help="expected text for --image")
    args = parser.parse_args(argv)

    reader = OCR(args.weights, device=args.device)

    if args.image:
        with Image.open(args.image) as image:
            result = reader.read_result(image.convert("RGB"))
        print(f"prediction: {result.text!r}  confidence {result.confidence:.4f}")
        if args.answer is not None:
            print(f"expected:   {args.answer!r}")
            print("MATCH" if result.text == args.answer else "MISMATCH")
        return

    if not args.root:
        raise SystemExit("Pass --root or --image.")

    samples = prepare_samples(
        args.root,
        args.extra_root,
        split=args.split,
        domain=args.domain,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        limit=args.limit,
    )
    print(f"domain={args.domain}  samples={len(samples)}")

    evaluate_folder(
        reader,
        samples,
        batch_size=args.batch_size,
        out_csv=Path(args.out) if args.out else None,
        tta=args.tta,
    )


if __name__ == "__main__":
    main()
