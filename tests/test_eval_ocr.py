"""Tests for the OCR evaluator's split/domain/TTA modes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from perception.ocr import OCRResult
from scripts.eval_ocr import collect_samples, evaluate_folder, prepare_samples
from training.data.ocr_dataset import scan_samples, split_samples


class FakeReader:
    """Minimal OCR stand-in that records which inference path was used."""

    def __init__(self, text: str = "AB12", confidence: float = 0.9) -> None:
        self.text = text
        self.confidence = confidence
        self.calls: list[tuple[str, int]] = []

    def read_batch(self, images):  # noqa: ANN001 - test double
        self.calls.append(("single", len(images)))
        return [OCRResult(self.text, self.confidence) for _ in images]

    def read_batch_tta(self, images):  # noqa: ANN001 - test double
        self.calls.append(("tta", len(images)))
        return [OCRResult(self.text, self.confidence) for _ in images]


def _write_png(path: Path, size: tuple[int, int] = (40, 12)) -> None:
    image = Image.new("RGB", size, "white")
    image.save(path)


def test_evaluate_folder_selects_single_view_or_tta(tmp_path: Path) -> None:
    for index in range(2):
        _write_png(tmp_path / f"AB12__{index:06d}.png")
    samples = scan_samples(tmp_path)

    single = FakeReader()
    metrics = evaluate_folder(
        single, samples, batch_size=1, out_csv=None, tta=False
    )
    assert metrics["n"] == 2
    assert metrics["exact_match"] == 1.0
    assert single.calls == [("single", 1), ("single", 1)]

    tta = FakeReader()
    evaluate_folder(tta, samples, batch_size=2, out_csv=None, tta=True)
    assert tta.calls == [("tta", 2)]


def test_prepare_samples_filters_real_and_synthetic_after_collection(
    tmp_path: Path,
) -> None:
    real = tmp_path / "real"
    synthetic = tmp_path / "synthetic"
    real.mkdir()
    synthetic.mkdir()
    _write_png(real / "AB12.png")
    _write_png(real / "CD34.png")
    _write_png(synthetic / "EF56__000001.png")
    _write_png(synthetic / "GH78__000002.png")

    everything = prepare_samples(real, [synthetic], split="all", domain="all")
    assert {label for _, label in everything} == {"AB12", "CD34", "EF56", "GH78"}

    real_only = prepare_samples(real, [synthetic], split="all", domain="real")
    assert {label for _, label in real_only} == {"AB12", "CD34"}
    assert all(path.parent == real for path, _ in real_only)

    synthetic_only = prepare_samples(
        real, [synthetic], split="all", domain="synthetic"
    )
    assert {label for _, label in synthetic_only} == {"EF56", "GH78"}
    assert all(path.parent == synthetic for path, _ in synthetic_only)


def test_prepare_samples_filters_after_the_combined_split(tmp_path: Path) -> None:
    real = tmp_path / "real"
    synthetic = tmp_path / "synthetic"
    real.mkdir()
    synthetic.mkdir()
    for name in ("AB12", "CD34"):
        _write_png(real / f"{name}.png")
    for name in ("EF56", "GH78"):
        _write_png(synthetic / f"{name}__000001.png")

    combined = collect_samples(real, [synthetic])
    _, _, test = split_samples(
        combined, val_fraction=0.0, test_fraction=0.5, seed=42
    )
    expected = [(path, label) for path, label in test if path.parent == real]
    actual = prepare_samples(
        real,
        [synthetic],
        split="test",
        domain="real",
        val_fraction=0.0,
        test_fraction=0.5,
        seed=42,
    )
    assert actual == expected


def test_prepare_samples_rejects_empty_synthetic_domain(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    _write_png(real / "AB12.png")
    with pytest.raises(SystemExit):
        prepare_samples(real, [], split="all", domain="synthetic")


def test_direct_invocation_bootstraps_imports() -> None:
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(repo / "scripts" / "eval_ocr.py"), "--help"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "--tta" in result.stdout
    assert "--domain" in result.stdout
