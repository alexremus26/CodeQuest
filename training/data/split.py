"""Build a manifest and a stratified train/val/test split.

The manifest is a CSV with one row per sample:

    image, class_key, label_json, instruction, source, meta_json, split

It is the single file the training loop reads. Everything class-specific is
already flattened by `training/data/parsers.py`.

Usage (from the repo root):

    python -m training.data.split \
        --root dataset/dataset \
        --out training/data/manifest.csv \
        --cap 3000

`--cap` limits each class to N images. This matters a lot: `classic_character`
has ~100k images and would otherwise dominate the classifier.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from training.data.parsers import Sample, iter_samples

FIELDS = [
    "image",
    "class_key",
    "label_json",
    "instruction",
    "source",
    "meta_json",
    "split",
]


def build_rows(
    root: str | Path,
    *,
    cap: int | None = 3000,
    seed: int = 42,
    include_text: bool = False,
) -> list[dict[str, Any]]:
    """Parse the dataset and return manifest rows (without the split column yet)."""
    rng = random.Random(seed)
    buckets: dict[str, list[Sample]] = defaultdict(list)

    for sample in iter_samples(root, include_text=include_text):
        if sample.image is None and not include_text:
            continue
        buckets[sample.class_key].append(sample)

    rows: list[dict[str, Any]] = []
    for class_key in sorted(buckets):
        samples = buckets[class_key]
        rng.shuffle(samples)
        if cap is not None:
            samples = samples[:cap]
        for sample in samples:
            rows.append(
                {
                    "image": "" if sample.image is None else str(sample.image),
                    "class_key": class_key,
                    "label_json": json.dumps(sample.label, ensure_ascii=False),
                    "instruction": sample.instruction or "",
                    "source": "" if sample.source is None else str(sample.source),
                    "meta_json": json.dumps(sample.meta, ensure_ascii=False),
                }
            )
    return rows


def assign_splits(
    rows: list[dict[str, Any]],
    *,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Add a `split` column, stratified by class (each class split separately)."""
    if len(ratios) != 3:
        raise ValueError("ratios must be (train, val, test)")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1.0")

    rng = random.Random(seed)
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_class[row["class_key"]].append(row)

    for group in by_class.values():
        rng.shuffle(group)
        total = len(group)
        n_train = int(total * ratios[0])
        n_val = int(total * ratios[1])

        # Keep at least one sample in val/test when the class is big enough.
        if total >= 3:
            n_train = max(1, min(n_train, total - 2))
            n_val = max(1, min(n_val, total - n_train - 1))

        for index, row in enumerate(group):
            if index < n_train:
                row["split"] = "train"
            elif index < n_train + n_val:
                row["split"] = "val"
            else:
                row["split"] = "test"

    return rows


def write_manifest(rows: Iterable[dict[str, Any]], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _print_summary(rows: list[dict[str, Any]]) -> None:
    total = Counter(row["class_key"] for row in rows)
    per_split: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        per_split[row["split"]][row["class_key"]] += 1

    print(f"{'class':32} {'total':>7} {'train':>7} {'val':>6} {'test':>6}")
    print("-" * 62)
    for class_key in sorted(total):
        print(
            f"{class_key:32} {total[class_key]:>7} "
            f"{per_split['train'][class_key]:>7} "
            f"{per_split['val'][class_key]:>6} "
            f"{per_split['test'][class_key]:>6}"
        )
    print("-" * 62)
    print(
        f"{'TOTAL':32} {len(rows):>7} "
        f"{sum(per_split['train'].values()):>7} "
        f"{sum(per_split['val'].values()):>6} "
        f"{sum(per_split['test'].values()):>6}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the dataset manifest.")
    parser.add_argument("--root", default="dataset/dataset", help="dataset root")
    parser.add_argument(
        "--out", default="training/data/manifest.csv", help="output CSV path"
    )
    parser.add_argument(
        "--cap",
        type=int,
        default=3000,
        help="max images per class (0 = no cap)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="also include the two CSV-only (text) classes",
    )
    args = parser.parse_args(argv)

    cap = None if args.cap <= 0 else args.cap
    rows = build_rows(
        args.root, cap=cap, seed=args.seed, include_text=args.include_text
    )
    rows = assign_splits(rows, seed=args.seed)
    out_path = write_manifest(rows, args.out)

    _print_summary(rows)
    print(f"\nManifest written to: {out_path}")


if __name__ == "__main__":
    main()
