"""Tests for the classifier `other` class, splits, threshold and warm start."""

from __future__ import annotations

import hashlib
import json
import csv
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from training.data.datasets import CaptchaClassificationDataset, ResizePad
from training.data.other import (
    DEFAULT_SYNTH_OTHER,
    OTHER_CLASS_KEY,
    assign_other_splits,
    check_split_leakage,
    collect_other_rows,
    generate_synthetic_other,
    synthesize_other_image,
)
from training.train_classifier import (
    UNKNOWN_CRITERION,
    UNKNOWN_RULE,
    build_checkpoint,
    collect_other_mixture,
    filter_other_rows,
    make_grad_scaler,
    maybe_split_calibration,
    run_epoch,
    select_unknown_threshold,
    split_calibration_rows,
    train_phase,
    validate_image_paths,
    warm_start_from_checkpoint,
)


def _write_png(path: Path, color=(20, 40, 60), size=(64, 48)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def _hash_bytes(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


class TinyClassifier(nn.Module):
    """Small image model with the same head path as EfficientNet-B0."""

    def __init__(self, n_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(4, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class TinyBNClassifier(nn.Module):
    """Tiny model with BatchNorm, used to prove head-phase BN freezing."""

    def __init__(self, n_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1),
            nn.BatchNorm2d(4, momentum=0.5),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(4, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def test_synthetic_other_images_are_diverse_pil_images():
    sizes = set()
    digests = set()
    for seed in range(16):
        image = synthesize_other_image(random.Random(seed))
        assert isinstance(image, Image.Image)
        assert image.mode == "RGB"
        assert image.width >= 140 and image.height >= 90
        sizes.add(image.size)
        digests.add(hashlib.md5(image.tobytes()).hexdigest())

    assert len(sizes) >= 8
    assert len(digests) == 16


def test_synthetic_other_rows_split_without_duplicate_hashes(tmp_path: Path):
    rows = generate_synthetic_other(tmp_path / "synth", 21, seed=5)
    assert len(rows) == 21
    assert {row["split"] for row in rows} == {"train", "val", "test"}
    assert all(row["class_key"] == OTHER_CLASS_KEY for row in rows)
    assert all(Path(row["image"]).exists() for row in rows)

    # Same image bytes must not occur in two splits.
    by_hash: dict[str, set[str]] = {}
    for row in rows:
        by_hash.setdefault(_hash_bytes(Path(row["image"])), set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_hash.values())
    check_split_leakage(rows)


def test_collect_other_rows_falls_back_to_synthetic(tmp_path: Path):
    rows, source = collect_other_rows(
        other_dir=tmp_path / "missing-screenshots",
        cache_dir=tmp_path / "cache",
        synth_count=12,
        captcha_rows=[],
        seed=3,
    )
    assert source == "synthetic"
    assert len(rows) == 12
    assert {row["split"] for row in rows} == {"train", "val", "test"}
    assert all(Path(row["image"]).exists() for row in rows)
    check_split_leakage(rows)


def test_real_other_dir_is_used_and_duplicates_stay_in_one_split(tmp_path: Path):
    other_dir = tmp_path / "screenshots"
    for index in range(12):
        _write_png(other_dir / f"shot_{index}.png", (index * 10, 80, 160))
    duplicated = other_dir / "shot_0_copy.png"
    duplicated.write_bytes((other_dir / "shot_0.png").read_bytes())

    rows, source = collect_other_rows(
        other_dir=other_dir,
        cache_dir=tmp_path / "cache-unused",
        synth_count=0,
        captcha_rows=[],
        seed=4,
    )
    assert source == "real"
    assert len(rows) == 13
    assert {row["split"] for row in rows} == {"train", "val", "test"}
    assert not (tmp_path / "cache-unused").exists()

    by_hash: dict[str, set[str]] = {}
    for row in rows:
        by_hash.setdefault(_hash_bytes(Path(row["image"])), set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_hash.values())
    check_split_leakage(rows)


def test_real_other_dir_rejects_manifest_captcha_images(tmp_path: Path):
    captcha = _write_png(tmp_path / "captcha.png", size=(120, 40))
    row = {
        "image": str(captcha),
        "class_key": "classic_character",
        "split": "train",
    }
    with pytest.raises(ValueError, match="CAPTCHA"):
        collect_other_rows(
            other_dir=tmp_path,
            cache_dir=tmp_path / "cache",
            synth_count=0,
            captcha_rows=[row],
        )


def test_mixed_real_and_synthetic_other_rows_are_combined(tmp_path: Path):
    real_dir = tmp_path / "real_other"
    for index in range(6):
        _write_png(real_dir / f"real_{index}.png", (index * 9, 70, 110))
    cache_dir = tmp_path / "synth_cache"

    rows, source, counts = collect_other_mixture(
        other_dir=real_dir,
        cache_dir=cache_dir,
        synth_count=9,
        captcha_rows=[],
        dataset_root=None,
        real_eval_dir=tmp_path / "data" / "real_eval",
        seed=5,
    )

    assert source == "real+synthetic"
    assert counts == {"real": 6, "synthetic": 9}
    assert len(rows) == 15
    by_source: dict[str, set[str]] = {}
    for row in rows:
        other_source = json.loads(row["meta_json"])["other_source"]
        by_source.setdefault(other_source, set()).add(row["split"])
    # Each source received its own independent split.
    assert by_source["real"] == {"train", "val", "test"}
    assert by_source["synthetic"] == {"train", "val", "test"}
    check_split_leakage(rows)


def test_mixed_other_synth_zero_keeps_only_real(tmp_path: Path):
    real_dir = tmp_path / "real_other"
    for index in range(6):
        _write_png(real_dir / f"real_{index}.png", (index * 9, 70, 110))

    rows, source, counts = collect_other_mixture(
        other_dir=real_dir,
        cache_dir=tmp_path / "synth_cache",
        synth_count=0,
        captcha_rows=[],
        dataset_root=None,
        real_eval_dir=tmp_path / "data" / "real_eval",
        seed=5,
    )
    assert source == "real"
    assert counts == {"real": 6, "synthetic": 0}
    assert len(rows) == 6


def test_mixed_other_without_real_uses_synthetic(tmp_path: Path):
    rows, source, counts = collect_other_mixture(
        other_dir=tmp_path / "missing_real",
        cache_dir=tmp_path / "synth_cache",
        synth_count=9,
        captcha_rows=[],
        dataset_root=None,
        real_eval_dir=tmp_path / "data" / "real_eval",
        seed=5,
    )
    assert source == "synthetic"
    assert counts == {"real": 0, "synthetic": 9}
    assert len(rows) == 9


def test_real_other_dir_rejects_real_eval_directory(tmp_path: Path):
    real_eval = tmp_path / "data" / "real_eval"
    _write_png(real_eval / "fixture.png", size=(80, 30))

    with pytest.raises(ValueError, match="real-eval"):
        collect_other_rows(
            other_dir=real_eval,
            cache_dir=tmp_path / "cache",
            synth_count=0,
            captcha_rows=[],
            real_eval_dir=real_eval,
        )


def test_real_other_dir_rejects_byte_identical_real_eval_copy(tmp_path: Path):
    real_eval = tmp_path / "data" / "real_eval"
    fixture = _write_png(real_eval / "fixture.png", size=(80, 30))
    other_dir = tmp_path / "screenshots"
    copied = other_dir / "copied_fixture.png"
    copied.parent.mkdir(parents=True, exist_ok=True)
    copied.write_bytes(fixture.read_bytes())

    with pytest.raises(ValueError, match="byte-identical real-eval"):
        collect_other_rows(
            other_dir=other_dir,
            cache_dir=tmp_path / "cache",
            synth_count=0,
            captcha_rows=[],
            real_eval_dir=real_eval,
        )


def test_real_other_dir_allows_unrelated_image_beside_real_eval(tmp_path: Path):
    real_eval = tmp_path / "data" / "real_eval"
    _write_png(real_eval / "fixture.png", size=(80, 30))
    other_dir = tmp_path / "screenshots"
    _write_png(other_dir / "button.png", color=(1, 2, 3), size=(90, 40))

    rows, source = collect_other_rows(
        other_dir=other_dir,
        cache_dir=tmp_path / "cache",
        synth_count=0,
        captcha_rows=[],
        real_eval_dir=real_eval,
    )
    assert source == "real"
    assert len(rows) == 1


def test_check_split_leakage_detects_hash_across_splits(tmp_path: Path):
    first = _write_png(tmp_path / "a.png")
    second = tmp_path / "b.png"
    second.write_bytes(first.read_bytes())
    rows = [
        {"image": str(first), "class_key": "class_a", "split": "train"},
        {"image": str(second), "class_key": "class_a", "split": "test"},
    ]
    with pytest.raises(ValueError, match="leakage"):
        check_split_leakage(rows)


def test_check_split_leakage_detects_captcha_used_as_other(tmp_path: Path):
    image = _write_png(tmp_path / "same.png")
    rows = [
        {"image": str(image), "class_key": "classic_character", "split": "train"},
        {"image": str(image), "class_key": OTHER_CLASS_KEY, "split": "train"},
    ]
    with pytest.raises(ValueError, match="CAPTCHA image used as 'other'"):
        check_split_leakage(rows)


def test_assign_other_splits_keeps_duplicate_group_together(tmp_path: Path):
    rows = []
    for index in range(8):
        path = _write_png(tmp_path / f"u{index}.png", (index, 10, 10))
        rows.append(
            {
                "image": str(path),
                "class_key": OTHER_CLASS_KEY,
                "label_json": "{}",
                "instruction": "",
                "source": str(path),
                "meta_json": "{}",
                "split": "",
            }
        )
    duplicate = tmp_path / "duplicate.png"
    duplicate.write_bytes(Path(rows[0]["image"]).read_bytes())
    rows.append(
        {
            "image": str(duplicate),
            "class_key": OTHER_CLASS_KEY,
            "label_json": "{}",
            "instruction": "",
            "source": str(duplicate),
            "meta_json": "{}",
            "split": "",
        }
    )

    assign_other_splits(rows, seed=11)
    assert {row["split"] for row in rows} == {"train", "val", "test"}
    assert rows[0]["split"] == rows[-1]["split"]


def _calibration_rows(tmp_path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for class_key in ("captcha", "other"):
        for index in range(12):
            path = _write_png(
                tmp_path / class_key / f"{index}.png",
                color=(index * 7, 40 if class_key == "captcha" else 140, 90),
            )
            rows.append(
                {
                    "image": str(path),
                    "class_key": class_key,
                    "label_json": "{}",
                    "instruction": "",
                    "source": str(path),
                    "meta_json": "{}",
                    "split": "train",
                }
            )
    duplicate = tmp_path / "captcha" / "duplicate.png"
    duplicate.write_bytes((tmp_path / "captcha" / "0.png").read_bytes())
    rows.append(
        {
            "image": str(duplicate),
            "class_key": "captcha",
            "label_json": "{}",
            "instruction": "",
            "source": str(duplicate),
            "meta_json": "{}",
            "split": "train",
        }
    )
    return rows


def test_calibration_split_is_deterministic_group_aware_and_stratified(tmp_path: Path):
    rows = _calibration_rows(tmp_path)
    fit, calibration = split_calibration_rows(rows, fraction=0.25, seed=7)

    assert fit and calibration
    assert {row["class_key"] for row in calibration} == {"captcha", "other"}
    assert all(row["split"] == "train" for row in fit)
    assert all(row["split"] == "calibration" for row in calibration)

    by_hash: dict[str, set[str]] = {}
    for row in rows:
        by_hash.setdefault(_hash_bytes(Path(row["image"])), set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_hash.values())
    check_split_leakage(rows)

    # The duplicate copy must stay with its original.
    original = next(row for row in rows if row["image"].endswith("/0.png"))
    duplicate = next(row for row in rows if row["image"].endswith("/duplicate.png"))
    assert original["split"] == duplicate["split"]

    # Deterministic on the same inputs.
    second_rows = _calibration_rows(tmp_path)
    _, second_calibration = split_calibration_rows(
        second_rows, fraction=0.25, seed=7
    )
    assert {row["image"] for row in calibration} == {
        row["image"] for row in second_calibration
    }


def test_no_other_drops_manifest_other_rows():
    rows = [
        {"class_key": OTHER_CLASS_KEY, "image": "x.png", "split": "train"},
        {"class_key": "captcha", "image": "y.png", "split": "train"},
    ]
    kept, dropped = filter_other_rows(rows, drop_other=True)
    assert dropped == 1
    assert [row["class_key"] for row in kept] == ["captcha"]

    kept, dropped = filter_other_rows(rows, drop_other=False)
    assert dropped == 0
    assert len(kept) == 2


def test_maybe_split_calibration_disabled_keeps_train_intact(tmp_path: Path):
    rows = _calibration_rows(tmp_path)
    fit, calibration, enabled, reason = maybe_split_calibration(
        rows, enabled=False, fraction=0.25, seed=7
    )
    assert enabled is False
    assert calibration == []
    assert reason == "disabled"
    assert [row["image"] for row in fit] == [row["image"] for row in rows]
    assert all(row["split"] == "train" for row in rows)


def test_maybe_split_calibration_single_groups_does_not_abort(tmp_path: Path):
    captcha = _write_png(tmp_path / "captcha.png", (1, 2, 3))
    other = _write_png(tmp_path / "other.png", (4, 5, 6))
    rows = [
        {"image": str(captcha), "class_key": "captcha", "split": "train"},
        {"image": str(other), "class_key": OTHER_CLASS_KEY, "split": "train"},
    ]

    fit, calibration, enabled, reason = maybe_split_calibration(
        rows, enabled=True, fraction=0.25, seed=7
    )
    assert enabled is False
    assert calibration == []
    assert [row["image"] for row in fit] == [row["image"] for row in rows]
    assert "unavailable" in reason
    assert all(row["split"] == "train" for row in rows)


def test_split_calibration_missing_image_reports_systemexit(tmp_path: Path):
    rows = [
        {
            "image": str(tmp_path / "missing.png"),
            "class_key": "captcha",
            "split": "train",
        }
    ]
    with pytest.raises(SystemExit, match="do not exist"):
        split_calibration_rows(rows, fraction=0.2, seed=7)

    with pytest.raises(SystemExit, match="do not exist"):
        validate_image_paths(rows, context="manifest")


def _inference_unknown(
    probabilities: np.ndarray, other_index: int, threshold: float
) -> np.ndarray:
    """Reference copy of the inference worker's decision rule."""
    predicted = probabilities.argmax(axis=1)
    return (predicted == other_index) | (probabilities.max(axis=1) < threshold)


def test_unknown_threshold_is_selected_on_calibration():
    # 4 classes, `other` is index 3.
    probs = np.array(
        [
            [0.70, 0.10, 0.10, 0.10],
            [0.60, 0.20, 0.10, 0.10],
            [0.10, 0.10, 0.10, 0.70],
            [0.10, 0.10, 0.20, 0.60],
        ],
        dtype=np.float32,
    )
    labels = [0, 1, 3, 3]
    meta = select_unknown_threshold(labels, probs, other_index=3)

    assert meta["selected_on"] == "calibration"
    assert meta["criterion"] == UNKNOWN_CRITERION
    assert meta["rule"] == UNKNOWN_RULE
    assert meta["n_calibration_other"] == 2
    assert meta["n_calibration_captcha"] == 2
    assert meta["threshold"] == 0.0  # tie-break prefers the lower threshold
    assert 0.0 <= meta["threshold"] < 1.0
    assert meta["balanced_accuracy"] == pytest.approx(1.0)
    assert meta["other_recall"] == pytest.approx(1.0)
    assert meta["captcha_recall"] == pytest.approx(1.0)


def test_unknown_threshold_matches_inference_rule():
    rng = np.random.default_rng(7)
    probs = rng.random((40, 4))
    probs /= probs.sum(axis=1, keepdims=True)
    labels = [3 if index % 3 == 0 else index % 3 for index in range(40)]

    meta = select_unknown_threshold(labels, probs, other_index=3)
    unknown = _inference_unknown(probs, 3, meta["threshold"])
    positive = np.asarray(labels) == 3

    assert meta["other_recall"] == pytest.approx(
        np.count_nonzero(unknown & positive) / positive.sum()
    )
    assert meta["captcha_recall"] == pytest.approx(
        np.count_nonzero(~unknown & ~positive) / (~positive).sum()
    )


def test_unknown_threshold_zero_has_exact_inference_semantics():
    # CAPTCHA max=0 means threshold 0 accepts it; argmax=other is still unknown.
    probs = np.array(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32
    )
    meta = select_unknown_threshold([0, 3], probs, other_index=3)
    assert meta["threshold"] == 0.0
    assert meta["balanced_accuracy"] == pytest.approx(1.0)
    assert _inference_unknown(probs, 3, 0.0).tolist() == [False, True]


def test_threshold_one_is_excluded_from_calibration():
    # This case would be perfect at 1.0, but 1.0 is degenerate for max-softmax
    # and must never be selected. The lower tie-break keeps 0.0.
    probs = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.5, 0.4, 0.05, 0.05]], dtype=np.float32
    )
    meta = select_unknown_threshold([0, 3], probs, other_index=3)
    assert meta["threshold"] == 0.0
    assert meta["threshold"] < 1.0
    assert meta["threshold_1_excluded"] is True
    # The inference semantics of threshold 1.0 itself remain well-defined.
    assert _inference_unknown(probs, 3, 1.0).tolist() == [False, True]


def test_unknown_threshold_returns_none_without_both_classes():
    probs = np.array([[0.8, 0.2], [0.7, 0.3]], dtype=np.float32)
    meta = select_unknown_threshold([0, 0], probs, other_index=1)
    assert meta["threshold"] is None
    assert "both" in meta["reason"]


def test_build_checkpoint_contains_threshold_and_meta():
    model = TinyClassifier(4)
    unknown = {
        "threshold": 0.42,
        "criterion": UNKNOWN_CRITERION,
        "rule": UNKNOWN_RULE,
        "selected_on": "calibration",
    }
    meta = {"unknown_threshold": 0.42, "classes": ["a", "b", "c", "other"]}
    payload = build_checkpoint(
        model,
        class_to_idx={"a": 0, "b": 1, "c": 2, "other": 3},
        classes=["a", "b", "c", "other"],
        input_size=224,
        unknown_meta=unknown,
        model_meta=meta,
    )
    assert payload["unknown_threshold"] == 0.42
    assert payload["unknown_criterion"] == UNKNOWN_CRITERION
    assert payload["unknown_threshold_meta"] == unknown
    assert payload["model_meta"] == meta
    assert "state_dict" in payload
    assert payload["class_map"]["other"] == 3


def test_warm_start_copies_backbone_and_overlapping_head_rows(tmp_path: Path):
    old = TinyClassifier(3)
    with torch.no_grad():
        old.classifier[1].weight.copy_(
            torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]])
        )
        old.classifier[1].bias.copy_(torch.tensor([10.0, 20.0, 30.0]))
        for parameter in old.features.parameters():
            parameter.fill_(0.25)

    checkpoint_path = tmp_path / "classifier.pt"
    torch.save(
        {
            "state_dict": old.state_dict(),
            "class_map": {"a": 0, "b": 1, "c": 2},
        },
        checkpoint_path,
    )

    new = TinyClassifier(4)
    with torch.no_grad():
        new.classifier[1].weight.fill_(-1.0)
        new.classifier[1].bias.fill_(-2.0)

    info = warm_start_from_checkpoint(
        new,
        checkpoint_path,
        class_to_idx={"a": 0, "b": 1, "c": 2, "other": 3},
    )

    assert info["head_mode"] == "partial"
    assert info["initialized_classes"] == ["other"]
    assert info["copied_classes"] == ["a", "b", "c"]
    assert torch.equal(new.classifier[1].weight[0], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.equal(new.classifier[1].weight[1], torch.tensor([5.0, 6.0, 7.0, 8.0]))
    assert torch.equal(new.classifier[1].weight[2], torch.tensor([9.0, 10.0, 11.0, 12.0]))
    # The new `other` row stays at the fresh initialisation.
    assert torch.equal(new.classifier[1].weight[3], torch.full((4,), -1.0))
    assert torch.equal(new.classifier[1].bias[3], torch.tensor(-2.0))
    # Backbone is copied.
    first_feature = next(new.features.parameters())
    assert torch.all(first_feature == 0.25)


def test_warm_start_maps_head_by_name_when_n_classes_is_same(tmp_path: Path):
    old = TinyClassifier(2)
    with torch.no_grad():
        old.classifier[1].weight.copy_(
            torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
        )
        old.classifier[1].bias.copy_(torch.tensor([10.0, 20.0]))

    checkpoint_path = tmp_path / "same-n.pt"
    torch.save(
        {
            "state_dict": old.state_dict(),
            "class_map": {"a": 0, "b": 1},
        },
        checkpoint_path,
    )

    new = TinyClassifier(2)
    with torch.no_grad():
        new.classifier[1].weight.fill_(-1.0)
        new.classifier[1].bias.fill_(-2.0)

    info = warm_start_from_checkpoint(
        new,
        checkpoint_path,
        class_to_idx={"a": 0, "c": 1},
    )

    assert info["head_mode"] == "partial"
    assert info["copied_classes"] == ["a"]
    assert info["initialized_classes"] == ["c"]
    assert torch.equal(new.classifier[1].weight[0], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    # `b` must NOT leak into `c`, even though the tensor shapes are identical.
    assert torch.equal(new.classifier[1].weight[1], torch.full((4,), -1.0))
    assert torch.equal(new.classifier[1].bias[1], torch.tensor(-2.0))


def test_warm_start_infers_old_sorted_classes_without_class_map(tmp_path: Path):
    old = TinyClassifier(3)
    checkpoint_path = tmp_path / "raw.pt"
    torch.save(old.state_dict(), checkpoint_path)

    new = TinyClassifier(4)
    info = warm_start_from_checkpoint(
        new,
        checkpoint_path,
        class_to_idx={"a": 0, "b": 1, "c": 2, "other": 3},
    )
    assert info["head_mode"] == "partial"
    assert info["copied_classes"] == ["a", "b", "c"]
    assert info["initialized_classes"] == ["other"]


def test_resize_pad_is_kept_and_letterboxes():
    image = Image.new("RGB", (200, 50), "white")
    output = ResizePad(224)(image)
    assert output.size == (224, 224)
    assert output.getpixel((0, 0)) == (0, 0, 0)
    assert output.getpixel((112, 112)) == (255, 255, 255)


def test_dataset_accepts_other_class_and_keeps_resize_pad(tmp_path: Path):
    image_path = _write_png(tmp_path / "other.png", size=(200, 50))
    rows = [
        {
            "image": str(image_path),
            "class_key": OTHER_CLASS_KEY,
            "label_json": "{}",
            "instruction": "",
            "source": str(image_path),
            "meta_json": "{}",
            "split": "train",
        }
    ]
    dataset = CaptchaClassificationDataset(
        rows, {OTHER_CLASS_KEY: 0}, train=False, size=64
    )
    tensor, label = dataset[0]
    assert label == 0
    assert tuple(tensor.shape) == (3, 64, 64)


def test_grad_scaler_is_disabled_on_cpu():
    scaler = make_grad_scaler(torch.device("cpu"), True)
    assert scaler.is_enabled() is False


def _bn_model_and_loader(seed: int = 0):
    torch.manual_seed(seed)
    model = TinyBNClassifier(2)
    bn = model.features[1]
    with torch.no_grad():
        bn.running_mean.fill_(0.123)
        bn.running_var.fill_(0.456)
    inputs = torch.randn(8, 3, 16, 16)
    targets = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    return model, bn, loader


def test_head_phase_does_not_update_bn_running_stats(tmp_path: Path):
    model, bn, loader = _bn_model_and_loader()
    before = (
        bn.running_mean.clone(),
        bn.running_var.clone(),
        bn.num_batches_tracked.clone(),
    )

    train_phase(
        model,
        loader,
        loader,
        epochs=1,
        lr=1e-2,
        device=torch.device("cpu"),
        phase="head",
        log_path=tmp_path / "log.csv",
        best_acc=-1.0,
        best_state=None,
        amp=False,
        freeze_backbone=True,
    )

    assert torch.equal(bn.running_mean, before[0])
    assert torch.equal(bn.running_var, before[1])
    assert torch.equal(bn.num_batches_tracked, before[2])


def test_finetune_phase_updates_bn_running_stats(tmp_path: Path):
    model, bn, loader = _bn_model_and_loader(seed=1)
    before = bn.num_batches_tracked.clone()

    train_phase(
        model,
        loader,
        loader,
        epochs=1,
        lr=1e-2,
        device=torch.device("cpu"),
        phase="finetune",
        log_path=tmp_path / "log.csv",
        best_acc=-1.0,
        best_state=None,
        amp=False,
        freeze_backbone=False,
    )

    assert int(bn.num_batches_tracked) > int(before)


def test_tiny_training_smoke_cpu_with_grad_accumulation(tmp_path: Path):
    other_rows = generate_synthetic_other(tmp_path / "synth", 9, seed=7)
    dummy_rows = []
    for index in range(6):
        split = ("train", "train", "train", "val", "val", "test")[index]
        path = _write_png(tmp_path / "dummy" / f"{index}.png", (index * 20, 30, 90))
        dummy_rows.append(
            {
                "image": str(path),
                "class_key": "dummy",
                "label_json": "{}",
                "instruction": "",
                "source": str(path),
                "meta_json": "{}",
                "split": split,
            }
        )
    rows = other_rows + dummy_rows
    class_to_idx = {OTHER_CLASS_KEY: 0, "dummy": 1}
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]

    train_dataset = CaptchaClassificationDataset(
        train_rows, class_to_idx, train=True, size=32
    )
    val_dataset = CaptchaClassificationDataset(
        val_rows, class_to_idx, train=False, size=32
    )
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)

    model = TinyClassifier(2)
    log_path = tmp_path / "classifier_log.csv"
    best_acc, best_state = train_phase(
        model,
        train_loader,
        val_loader,
        epochs=1,
        lr=1e-2,
        device=torch.device("cpu"),
        phase="smoke",
        log_path=log_path,
        best_acc=-1.0,
        best_state=None,
        amp=False,
        grad_accum_steps=2,
    )

    assert best_state is not None
    assert best_acc >= 0.0
    assert log_path.exists()
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_train_phase_logs_lr_before_scheduler_step(tmp_path: Path):
    torch.manual_seed(0)
    inputs = torch.randn(8, 3, 16, 16)
    targets = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
    model = TinyClassifier(2)
    log_path = tmp_path / "lr_log.csv"

    train_phase(
        model,
        loader,
        loader,
        epochs=2,
        lr=0.1,
        device=torch.device("cpu"),
        phase="lr",
        log_path=log_path,
        best_acc=-1.0,
        best_state=None,
        amp=False,
        freeze_backbone=False,
    )

    with log_path.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    assert float(records[0]["lr"]) == pytest.approx(0.1)
    assert float(records[1]["lr"]) == pytest.approx(0.05)


def _write_tiny_efficientnet_checkpoint(
    tmp_path: Path, *, threshold: float = 0.7
) -> tuple[Path, Path]:
    from torchvision.models import efficientnet_b0

    classes = ["classic_character", "grid_3x3_selection", OTHER_CLASS_KEY]
    class_map = {name: index for index, name in enumerate(classes)}
    torch.manual_seed(0)
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, len(classes)),
    )
    unknown_meta = {
        "threshold": threshold,
        "rule": UNKNOWN_RULE,
        "selected_on": "calibration",
    }
    meta = {
        "input_size": 64,
        "classes": classes,
        "num_classes": len(classes),
        "unknown_threshold": threshold,
        "unknown_rule": UNKNOWN_RULE,
        "unknown_threshold_meta": unknown_meta,
    }
    weights = tmp_path / "classifier.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_map": class_map,
            "classes": classes,
            "input_size": 64,
            "unknown_threshold": threshold,
            "unknown_rule": UNKNOWN_RULE,
            "unknown_threshold_meta": unknown_meta,
            "model_meta": meta,
        },
        weights,
    )
    class_map_path = tmp_path / "class_map.json"
    class_map_path.write_text(json.dumps(class_map), encoding="utf-8")
    (tmp_path / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return weights, class_map_path


def test_tiny_checkpoint_matches_inference_decision_rule(tmp_path: Path):
    from perception.classifier import CaptchaClassifier
    from scripts.eval_classifier_holdout import apply_decision

    weights, class_map_path = _write_tiny_efficientnet_checkpoint(tmp_path)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    expected_threshold = checkpoint["unknown_threshold"]

    classifier = CaptchaClassifier(
        weights,
        class_map_path,
        device="cpu",
        size=64,
    )
    assert classifier.unknown_threshold == pytest.approx(expected_threshold)

    for seed in range(4):
        image = synthesize_other_image(random.Random(seed))
        result = classifier.predict(image)
        raw_prediction = max(result["scores"], key=result["scores"].get)
        max_probability = max(result["scores"].values())
        expected = apply_decision(
            [raw_prediction], [max_probability], classifier.unknown_threshold
        )[0]
        assert result["class_key"] == expected
