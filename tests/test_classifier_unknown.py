"""Teste unitare izolate pentru pragul de încredere și clasa "other"."""

from __future__ import annotations

import json

import pytest
import torch
from PIL import Image
from torch import nn

from core.types import BBox, CaptchaType, Detection
from perception.classifier import (
    SUPPORTED_UNKNOWN_RULE,
    CaptchaClassifier,
)
from perception.integration import classify_detection
from training.train_classifier import UNKNOWN_CRITERION, UNKNOWN_RULE, build_checkpoint

CLASSES = ["classic_character", "grid_3x3_selection", "other"]
LOW_LOGITS = [2.0, 0.0, 0.0]  # max ~0.787, sub un prag de 0.9
HIGH_LOGITS = [6.0, 0.0, 0.0]  # max ~0.997, peste un prag de 0.9
OTHER_LOGITS = [0.0, 0.0, 6.0]  # clasa "other" cu încredere mare

LEGACY_18 = [
    "alignment_sliders",
    "arithmetic_character",
    "arithmetic_selection",
    "brightness_discrimination",
    "classic_character",
    "color_discrimination",
    "distorted_word",
    "full_image_grid_selection",
    "geometric_shape",
    "grid_3x3_selection",
    "hollow_pattern",
    "inverted_letter",
    "jigsaw_swap_selection",
    "rotated_letter",
    "rotation_block",
    "sequential_letter",
    "sliding_block",
    "vowel_selection",
]
NEW_19 = sorted(LEGACY_18 + ["other"])


class _FixedModel(nn.Module):
    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.register_buffer("fixed_logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.fixed_logits.unsqueeze(0).expand(images.shape[0], -1)


class _MarkerModel(nn.Module):
    """Întoarce logits diferite în funcție de markerul din primul pixel."""

    def __init__(self, logits_by_marker: dict[int, list[float]]) -> None:
        super().__init__()
        self.logits_by_marker = logits_by_marker

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        rows = []
        for image in images:
            marker = int(round(float(image[0, 0, 0].item())))
            rows.append(
                torch.tensor(self.logits_by_marker[marker], dtype=torch.float32)
            )
        return torch.stack(rows)


class _TinyCheckpointModel(nn.Module):
    """Model mic doar pentru a produce un checkpoint în formatul de training."""

    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(4, len(CLASSES))


def _marker_transform(image: Image.Image) -> torch.Tensor:
    return torch.full((3, 4, 4), float(image.width))


def _class_map(classes: list[str] | None = None) -> dict[str, int]:
    return {name: index for index, name in enumerate(classes or CLASSES)}


def _stub_classifier(
    *, threshold: float | None, logits: list[float] = LOW_LOGITS
) -> CaptchaClassifier:
    classifier = object.__new__(CaptchaClassifier)
    classifier.classes = list(CLASSES)
    classifier.device = torch.device("cpu")
    classifier.unknown_threshold = threshold
    classifier.transform = lambda image: torch.zeros(3, 4, 4)
    classifier.model = _FixedModel(logits)
    return classifier


def _image(width: int = 8) -> Image.Image:
    return Image.new("RGB", (width, 8), "white")


def _softmax(logits: list[float]) -> torch.Tensor:
    return torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=0)


def _install_fake_model(monkeypatch: pytest.MonkeyPatch, checkpoint: object) -> None:
    monkeypatch.setattr(
        CaptchaClassifier, "_load_checkpoint", lambda self: checkpoint
    )
    monkeypatch.setattr(
        CaptchaClassifier,
        "_build_model",
        lambda self, loaded_checkpoint: _FixedModel(HIGH_LOGITS),
    )


def _write_model_files(
    tmp_path,
    *,
    meta: dict[str, object] | None = None,
    classes: list[str] | None = None,
) -> tuple:
    weights_path = tmp_path / "classifier.pt"
    weights_path.write_bytes(b"not-a-real-checkpoint")
    class_map_path = tmp_path / "class_map.json"
    class_map_path.write_text(
        json.dumps(_class_map(classes)),
        encoding="utf-8",
    )
    if meta is not None:
        (tmp_path / "model_meta.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
    return weights_path, class_map_path


def test_predict_below_threshold_returns_unknown_and_preserves_scores():
    classifier = _stub_classifier(threshold=0.9)

    result = classifier.predict(_image())

    expected = _softmax(LOW_LOGITS)
    assert result["class_key"] == "unknown"
    assert result["captcha_type"] is CaptchaType.UNKNOWN
    assert result["confidence"] == pytest.approx(float(expected.max()))
    assert set(result["scores"]) == set(CLASSES)
    for index, name in enumerate(CLASSES):
        assert result["scores"][name] == pytest.approx(float(expected[index]))


def test_predict_above_threshold_keeps_predicted_class():
    classifier = _stub_classifier(threshold=0.5)

    result = classifier.predict(_image())

    assert result["class_key"] == "classic_character"
    assert result["captcha_type"] is CaptchaType.TEXT
    assert result["confidence"] == pytest.approx(float(_softmax(LOW_LOGITS).max()))


def test_predict_other_class_returns_unknown_with_raw_max_softmax_confidence():
    classifier = _stub_classifier(threshold=None, logits=OTHER_LOGITS)

    result = classifier.predict(_image())

    expected = _softmax(OTHER_LOGITS)
    assert result["class_key"] == "unknown"
    assert result["captcha_type"] is CaptchaType.UNKNOWN
    # Confidence rămâne max-softmax brut, nu este pragul și nu este 0.
    assert result["confidence"] == pytest.approx(float(expected.max()))
    assert result["scores"]["other"] == pytest.approx(float(expected[2]))


def test_predict_batch_handles_threshold_other_and_known_class():
    classifier = _stub_classifier(threshold=0.9)
    classifier.transform = _marker_transform
    classifier.model = _MarkerModel(
        {1: LOW_LOGITS, 2: OTHER_LOGITS, 3: HIGH_LOGITS}
    )

    results = classifier.predict_batch([_image(1), _image(2), _image(3)])

    assert [result["class_key"] for result in results] == [
        "unknown",
        "unknown",
        "classic_character",
    ]
    assert [result["captcha_type"] for result in results] == [
        CaptchaType.UNKNOWN,
        CaptchaType.UNKNOWN,
        CaptchaType.TEXT,
    ]
    assert results[0]["confidence"] == pytest.approx(
        float(_softmax(LOW_LOGITS).max())
    )
    assert results[1]["confidence"] == pytest.approx(
        float(_softmax(OTHER_LOGITS).max())
    )
    assert results[2]["confidence"] == pytest.approx(
        float(_softmax(HIGH_LOGITS).max())
    )
    # Contractul existent al batch-ului rămâne neschimbat.
    assert set(results[0]) == {"class_key", "confidence", "captcha_type"}


def test_predict_batch_empty_stays_empty():
    classifier = _stub_classifier(threshold=0.9)

    assert classifier.predict_batch([]) == []


def test_integration_propagates_unknown_v2_decision(monkeypatch):
    classifier = _stub_classifier(threshold=None, logits=OTHER_LOGITS)
    monkeypatch.setattr(
        "perception.integration.get_default_classifier", lambda: classifier
    )

    result = classify_detection(
        Image.new("RGB", (100, 100), "white"),
        Detection(
            type=CaptchaType.CLICK,
            bbox=BBox(10, 10, 90, 90),
            conf=0.9,
        ),
    )

    assert result is not None
    assert result["class_key"] == "unknown"
    assert result["captcha_type"] is CaptchaType.UNKNOWN
    assert result["confidence"] == pytest.approx(
        float(_softmax(OTHER_LOGITS).max())
    )


def test_constructor_reads_threshold_from_model_meta(tmp_path, monkeypatch):
    checkpoint = {"state_dict": {}}
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(
        tmp_path,
        meta={
            "unknown_threshold": 0.66,
            "classes": CLASSES,
            "unknown_rule": SUPPORTED_UNKNOWN_RULE,
        },
    )

    classifier = CaptchaClassifier(weights_path, class_map_path)

    assert classifier.unknown_threshold == pytest.approx(0.66)


def test_constructor_reads_threshold_from_checkpoint_and_override_wins(
    tmp_path, monkeypatch
):
    checkpoint = {
        "state_dict": {},
        "unknown_threshold": 0.55,
        "unknown_rule": SUPPORTED_UNKNOWN_RULE,
    }
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(
        tmp_path,
        meta={
            "unknown_threshold": 0.11,
            "classes": CLASSES,
            "unknown_rule": SUPPORTED_UNKNOWN_RULE,
        },
    )

    from_checkpoint = CaptchaClassifier(weights_path, class_map_path)
    explicit = CaptchaClassifier(
        weights_path, class_map_path, unknown_threshold=0.77
    )

    assert from_checkpoint.unknown_threshold == pytest.approx(0.55)
    assert explicit.unknown_threshold == pytest.approx(0.77)


@pytest.mark.parametrize(
    "meta",
    [None, {"input_size": 224, "classes": CLASSES}],
)
def test_legacy_checkpoint_without_threshold_keeps_old_behavior(
    tmp_path, monkeypatch, meta
):
    checkpoint = {"state_dict": {}}
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(tmp_path, meta=meta)

    classifier = CaptchaClassifier(weights_path, class_map_path)
    classifier.transform = lambda image: torch.zeros(3, 4, 4)
    classifier.model = _FixedModel(LOW_LOGITS)

    result = classifier.predict(_image())

    assert classifier.unknown_threshold is None
    assert result["class_key"] == "classic_character"
    assert result["captcha_type"] is CaptchaType.TEXT


@pytest.mark.parametrize("bad_threshold", [-0.1, 1.1, "not-a-number"])
def test_constructor_rejects_invalid_threshold(
    tmp_path, monkeypatch, bad_threshold
):
    checkpoint = {"state_dict": {}}
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(tmp_path)

    with pytest.raises(ValueError):
        CaptchaClassifier(
            weights_path, class_map_path, unknown_threshold=bad_threshold
        )


@pytest.mark.parametrize("location", ["checkpoint", "model_meta"])
def test_constructor_rejects_threshold_without_rule(
    tmp_path, monkeypatch, location
):
    checkpoint = {"state_dict": {}}
    meta = {"classes": CLASSES}
    if location == "checkpoint":
        checkpoint["unknown_threshold"] = 0.8
    else:
        meta["unknown_threshold"] = 0.8
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(tmp_path, meta=meta)

    with pytest.raises(ValueError, match="unknown_rule"):
        CaptchaClassifier(weights_path, class_map_path)


def test_constructor_accepts_supported_unknown_rule(tmp_path, monkeypatch):
    checkpoint = {
        "state_dict": {},
        "class_map": _class_map(),
        "classes": CLASSES,
        "input_size": 224,
        "unknown_threshold": 0.7,
        "unknown_threshold_meta": {
            "threshold": 0.7,
            "rule": SUPPORTED_UNKNOWN_RULE,
        },
    }
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(
        tmp_path,
        meta={
            "classes": CLASSES,
            "unknown_threshold": 0.7,
            "unknown_rule": SUPPORTED_UNKNOWN_RULE,
        },
    )

    classifier = CaptchaClassifier(weights_path, class_map_path)

    assert classifier.unknown_threshold == pytest.approx(0.7)


@pytest.mark.parametrize(
    "old_rule",
    [
        "unknown if softmax(P(other)) >= unknown_threshold",
        "unknown_v1",
    ],
)
def test_constructor_rejects_unsupported_rule_from_model_meta(
    tmp_path, monkeypatch, old_rule
):
    checkpoint = {"state_dict": {}}
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(
        tmp_path,
        meta={
            "classes": CLASSES,
            "unknown_threshold": 1.0,
            "unknown_rule": old_rule,
        },
    )

    with pytest.raises(ValueError, match="unknown_v1|nu este suportată"):
        CaptchaClassifier(weights_path, class_map_path)


def test_constructor_rejects_unsupported_rule_from_checkpoint(
    tmp_path, monkeypatch
):
    checkpoint = {
        "state_dict": {},
        "unknown_threshold": 0.5,
        "unknown_threshold_meta": {
            "threshold": 0.5,
            "rule": "unknown if softmax(P(other)) >= unknown_threshold",
        },
    }
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(tmp_path)

    with pytest.raises(ValueError, match="unknown_threshold_meta.rule"):
        CaptchaClassifier(weights_path, class_map_path)


def test_model_meta_threshold_without_classes_raises(tmp_path, monkeypatch):
    checkpoint = {"state_dict": {}}
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(
        tmp_path,
        meta={
            "unknown_threshold": 0.8,
            "unknown_rule": SUPPORTED_UNKNOWN_RULE,
        },
    )

    with pytest.raises(ValueError, match="fără lista de clase"):
        CaptchaClassifier(weights_path, class_map_path)


def test_model_meta_classes_mismatch_legacy18_meta19_raises(
    tmp_path, monkeypatch
):
    checkpoint = {"state_dict": {}}
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(
        tmp_path,
        classes=LEGACY_18,
        meta={
            "classes": NEW_19,
            "unknown_threshold": 0.8,
            "unknown_rule": UNKNOWN_RULE,
        },
    )

    with pytest.raises(ValueError, match="nu corespunde class map-ului"):
        CaptchaClassifier(weights_path, class_map_path)


def test_embedded_and_external_class_map_mismatch_raises(
    tmp_path, monkeypatch
):
    checkpoint = {
        "state_dict": {},
        "class_map": {
            "classic_character": 0,
            "other": 1,
            "grid_3x3_selection": 2,
        },
    }
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(tmp_path)

    with pytest.raises(ValueError, match="class_map-ul embeduit.*nu corespunde"):
        CaptchaClassifier(weights_path, class_map_path)


def test_embedded_classes_mismatch_raises(tmp_path, monkeypatch):
    checkpoint = {
        "state_dict": {},
        "class_map": _class_map(),
        "classes": ["classic_character", "other", "grid_3x3_selection"],
    }
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(tmp_path)

    with pytest.raises(ValueError, match="Clasele embeduite"):
        CaptchaClassifier(weights_path, class_map_path)


def test_embedded_class_map_used_when_external_file_missing(
    tmp_path, monkeypatch
):
    checkpoint = {
        "state_dict": {},
        "class_map": _class_map(),
        "classes": CLASSES,
        "input_size": 224,
    }
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, _ = _write_model_files(tmp_path)

    classifier = CaptchaClassifier(
        weights_path, tmp_path / "missing_class_map.json"
    )

    assert classifier.class_to_idx == _class_map()
    assert classifier.classes == CLASSES


@pytest.mark.parametrize(
    ("explicit_size", "checkpoint_size", "meta_size", "expected"),
    [
        (320, 384, 256, 320),
        (None, 384, 256, 384),
        (None, None, 256, 256),
        (None, None, None, 224),
    ],
)
def test_size_precedence_explicit_checkpoint_meta_default(
    tmp_path, monkeypatch, explicit_size, checkpoint_size, meta_size, expected
):
    checkpoint: dict[str, object] = {"state_dict": {}}
    if checkpoint_size is not None:
        checkpoint["input_size"] = checkpoint_size
    meta: dict[str, object] = {"classes": CLASSES}
    if meta_size is not None:
        meta["input_size"] = meta_size
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(tmp_path, meta=meta)

    kwargs = {} if explicit_size is None else {"size": explicit_size}
    classifier = CaptchaClassifier(weights_path, class_map_path, **kwargs)

    assert classifier.size == expected


def test_constructor_rejects_invalid_embedded_input_size(
    tmp_path, monkeypatch
):
    checkpoint = {"state_dict": {}, "input_size": 0}
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(
        tmp_path, meta={"classes": CLASSES}
    )

    with pytest.raises(ValueError, match="input_size"):
        CaptchaClassifier(weights_path, class_map_path, size=320)


def test_constructor_rejects_invalid_model_meta_input_size(
    tmp_path, monkeypatch
):
    checkpoint = {"state_dict": {}}
    _install_fake_model(monkeypatch, checkpoint)
    weights_path, class_map_path = _write_model_files(
        tmp_path, meta={"classes": CLASSES, "input_size": 0}
    )

    with pytest.raises(ValueError, match="input_size"):
        CaptchaClassifier(weights_path, class_map_path)


def test_product_checkpoint_threshold_and_v2_decision(tmp_path, monkeypatch):
    class_map = _class_map()
    unknown_meta = {
        "threshold": 0.8,
        "criterion": UNKNOWN_CRITERION,
        "rule": UNKNOWN_RULE,
        "selected_on": "val",
    }
    meta = {
        "input_size": 384,
        "classes": CLASSES,
        "unknown_threshold": 0.8,
        "unknown_rule": UNKNOWN_RULE,
        "unknown_threshold_meta": unknown_meta,
    }
    checkpoint = build_checkpoint(
        _TinyCheckpointModel(),
        class_to_idx=class_map,
        classes=CLASSES,
        input_size=384,
        unknown_meta=unknown_meta,
        model_meta=meta,
    )
    weights_path = tmp_path / "classifier.pt"
    class_map_path = tmp_path / "class_map.json"
    torch.save(checkpoint, weights_path)
    class_map_path.write_text(json.dumps(class_map), encoding="utf-8")
    (tmp_path / "model_meta.json").write_text(
        json.dumps(meta), encoding="utf-8"
    )

    monkeypatch.setattr(
        CaptchaClassifier,
        "_build_model",
        lambda self, loaded_checkpoint: _FixedModel(LOW_LOGITS),
    )
    classifier = CaptchaClassifier(weights_path, class_map_path)

    assert classifier.unknown_threshold == pytest.approx(0.8)
    assert classifier.size == 384
    assert classifier.classes == CLASSES

    for logits in (LOW_LOGITS, OTHER_LOGITS, HIGH_LOGITS):
        classifier.model = _FixedModel(logits)
        result = classifier.predict(_image())
        probabilities = _softmax(logits)
        predicted_key = CLASSES[int(probabilities.argmax())]
        expected_key = (
            "unknown"
            if predicted_key == "other"
            or float(probabilities.max()) < classifier.unknown_threshold
            else predicted_key
        )
        assert result["class_key"] == expected_key
        assert result["confidence"] == pytest.approx(float(probabilities.max()))
