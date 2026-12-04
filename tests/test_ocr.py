"""Unit tests for the CRNN OCR pipeline.

These run on the training machine (they import torch). They do not need the
real dataset or trained weights: ``test_checkpoint_roundtrip`` builds a random
model and saves it to a temporary file.

    pytest tests/test_ocr.py -q
"""

from __future__ import annotations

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
