"""Integration tests for the documented training CLI leakage policy."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from training.train_classifier import main


def _write_png(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 16), color).save(path)
    return path


def _write_manifest(tmp_path: Path, *, leaky: bool) -> Path:
    rows = []
    for class_key, base_color in (
        ("classic_character", (10, 20, 30)),
        ("grid_3x3_selection", (40, 50, 60)),
    ):
        paths = {}
        for index, split in enumerate(("train", "val", "test")):
            color = tuple(min(255, channel + index * 7) for channel in base_color)
            paths[split] = _write_png(
                tmp_path / "images" / class_key / f"{split}.png", color
            )
        if leaky and class_key == "classic_character":
            paths["test"].write_bytes(paths["train"].read_bytes())
        for split, path in paths.items():
            rows.append(
                {
                    "image": str(path),
                    "class_key": class_key,
                    "label_json": "{}",
                    "instruction": "",
                    "source": str(path),
                    "meta_json": "{}",
                    "split": split,
                }
            )
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def _args(tmp_path: Path, manifest: Path, *extra: str) -> list[str]:
    return [
        "--manifest",
        str(manifest),
        "--out-dir",
        str(tmp_path / "weights"),
        "--runs-dir",
        str(tmp_path / "runs"),
        "--no-other",
        "--epochs1",
        "0",
        "--epochs2",
        "0",
        "--batch-size",
        "2",
        "--eval-batch-size",
        "2",
        "--workers",
        "0",
        "--device",
        "cpu",
        "--size",
        "32",
        "--no-amp",
        *extra,
    ]


def test_legacy_leaky_manifest_remains_trainable_by_default(tmp_path: Path):
    manifest = _write_manifest(tmp_path, leaky=True)

    main(_args(tmp_path, manifest))

    assert (tmp_path / "weights" / "classifier.pt").is_file()
    assert (tmp_path / "weights" / "model_meta.json").is_file()


def test_strict_leakage_check_rejects_legacy_leaky_manifest(tmp_path: Path):
    manifest = _write_manifest(tmp_path, leaky=True)

    with pytest.raises(SystemExit, match="Train/val/test leakage"):
        main(_args(tmp_path, manifest, "--check-leakage"))
