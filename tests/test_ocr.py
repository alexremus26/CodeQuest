"""Unit tests for the CRNN OCR pipeline.

These run on the training machine (they import torch). They do not need the
real dataset or trained weights: ``test_checkpoint_roundtrip`` builds a random
model and saves it to a temporary file.

    pytest tests/test_ocr.py -q
"""

from __future__ import annotations

import random

import pytest
import torch
from PIL import Image

from perception.ocr import (
    CRNN,
    IMG_HEIGHT,
    IMG_WIDTH,
    OCR,
    greedy_decode,
    prepare_image,
)
from training.data.ocr_dataset import JpegCompression, collate_ocr_batch, scan_samples
from training.data.synthetic import CHARSET, find_fonts, generate_image
from training.train_ocr import levenshtein


def test_prepare_image_preserves_aspect_and_output_size() -> None:
    prepared = prepare_image(Image.new("RGB", (160, 60), (200, 30, 90)))
    assert prepared.mode == "L"
    assert prepared.size == (IMG_WIDTH, IMG_HEIGHT)


def test_greedy_decode_collapses_repeats_and_removes_blanks() -> None:
    idx_to_char = {1: "a", 2: "b", 3: "c"}
    # Timesteps: a a blank b b c  ->  "abc"
    path = [1, 1, 0, 2, 2, 3]
    log_probs = torch.full((len(path), 1, 4), -10.0)
    for step, index in enumerate(path):
        log_probs[step, 0, index] = 0.0
    results = greedy_decode(log_probs.log_softmax(dim=2), idx_to_char)
    assert [result.text for result in results] == ["abc"]
    assert 0.0 < results[0].confidence <= 1.0


def test_levenshtein() -> None:
    assert levenshtein("abc", "abc") == 0
    assert levenshtein("abcd", "abxd") == 1
    assert levenshtein("", "ab") == 2


def test_auxiliary_head_shapes() -> None:
    model = CRNN(63, aux_length=6)
    log_probs, aux_logits = model(torch.zeros(2, 1, IMG_HEIGHT, IMG_WIDTH), aux_length=6)
    assert log_probs.shape[1:] == (2, 63)
    assert aux_logits.shape == (2, 6, 63)


def test_collate_pads_variable_lengths() -> None:
    batch = [
        (torch.zeros(1, IMG_HEIGHT, IMG_WIDTH), torch.tensor([1, 2, 3])),
        (torch.zeros(1, IMG_HEIGHT, IMG_WIDTH), torch.tensor([4, 5])),
    ]
    images, targets, lengths = collate_ocr_batch(batch)
    assert images.shape == (2, 1, IMG_HEIGHT, IMG_WIDTH)
    assert targets.shape == (2, 3)
    assert lengths.tolist() == [3, 2]
    assert targets[1].tolist() == [4, 5, 0]


def test_scan_samples_supports_synthetic_suffix(tmp_path) -> None:
    Image.new("RGB", (10, 10)).save(tmp_path / "abc__000001.png")
    Image.new("RGB", (10, 10)).save(tmp_path / "XY12.png")
    Image.new("RGB", (10, 10)).save(tmp_path / "._abc__000002.png")
    labels = {label for _, label in scan_samples(tmp_path)}
    assert labels == {"abc", "XY12"}


def test_jpeg_compression_keeps_size_and_mode() -> None:
    image = Image.new("L", (250, 50), 128)
    compressed = JpegCompression(p=1.0)(image)
    assert compressed.size == (250, 50)
    assert compressed.mode == "L"


def test_synthetic_generator_produces_variable_lengths(tmp_path) -> None:
    try:
        fonts = find_fonts()
    except SystemExit:
        pytest.skip("no bold TrueType font available")
    for seed in range(5):
        image, label = generate_image(random.Random(seed), fonts)
        assert image.size == (250, 50)
        assert 4 <= len(label) <= 7
        assert set(label) <= set(CHARSET)


def test_tta_fusion_prefers_more_confident_character() -> None:
    fused = OCR._fuse(
        [
            [("A", 0.9), ("B", 0.8), ("C", 0.6), ("1", 0.9), ("2", 0.9)],
            [("A", 0.9), ("B", 0.93), ("C", 0.58), ("1", 0.8), ("2", 0.9)],
            [("A", 0.97), ("7", 0.65), ("X", 0.85), ("1", 0.8), ("2", 0.9)],
        ]
    )
    assert fused.text == "ABX12"


def test_tta_fusion_uses_best_view_when_lengths_differ() -> None:
    fused = OCR._fuse(
        [
            [("A", 0.6), ("B", 0.6)],
            [("A", 0.8), ("B", 0.8), ("C", 0.8)],
            [("A", 0.7), ("B", 0.7)],
        ]
    )
    assert fused.text == "ABC"
    assert fused.confidence == pytest.approx(0.8)


def test_crnn_accepts_taller_inputs() -> None:
    model = CRNN(63)
    log_probs = model(torch.zeros(1, 1, 64, 256))
    assert log_probs.shape == (63, 1, 63)


def test_checkpoint_roundtrip(tmp_path) -> None:
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    model = CRNN(len(chars) + 1)
    checkpoint = {
        "arch": "crnn",
        "state_dict": model.state_dict(),
        "chars": chars,
        "img_height": IMG_HEIGHT,
        "img_width": IMG_WIDTH,
        "hidden_size": 256,
        "lstm_layers": 2,
    }
    path = tmp_path / "ocr.pt"
    torch.save(checkpoint, path)

    reader = OCR(path, device="cpu")
    text = reader.read(Image.new("RGB", (160, 60), "white"))
    assert isinstance(text, str)
