"""Evaluate an OCR checkpoint on a labelled folder.

Labels are the file names (``hIJXnF.png`` or ``hIJXnF__000123.png``).

Examples::

    # original dataset test split (same split as training, seed 42)
    python -m scripts.eval_ocr --root "dataset/dataset/classic character CAPTCHA" \
        --split test

    # synthetic real-style holdout (all images)
    python -m scripts.eval_ocr --root data/synthetic_eval --split all

    # one image with a known answer (e.g. the live 2captcha crop)
    python -m scripts.eval_ocr --image /tmp/2captcha_normal.jpg --answer W9H5K
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

from perception.ocr import OCR
from training.data.ocr_dataset import scan_samples, split_samples
from training.train_ocr import levenshtein


def evaluate_folder(
    reader: OCR,
    samples: list[tuple[Path, str]],
    *,
    batch_size: int,
    out_csv: Path | None,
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

    print(
        f"n={total}  exact-match {metrics['exact_match']:.4f}  "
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
        "--split", default="all", choices=["all", "train", "val", "test"]
    )
    parser.add_argument("--val-fraction", type=float, default=0.03)
    parser.add_argument("--test-fraction", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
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

    samples = scan_samples(args.root)
    if args.split != "all":
        train, val, test = split_samples(
            samples,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            seed=args.seed,
        )
        samples = {"train": train, "val": val, "test": test}[args.split]
    if args.limit and args.limit < len(samples):
        samples = samples[: args.limit]

    evaluate_folder(
        reader,
        samples,
        batch_size=args.batch_size,
        out_csv=Path(args.out) if args.out else None,
    )


if __name__ == "__main__":
    main()
