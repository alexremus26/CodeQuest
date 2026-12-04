"""Teste pentru evaluarea eval-only pe crop-uri reale.

Testele folosesc un clasificator stub, ca să nu depindă de weights sau GPU.
Nu se raportează metrici ale checkpointului.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.eval_classifier_real import (
    LabeledCrop,
    Prediction,
    append_label_row,
    build_eval_config,
    download_normal_crop,
    evaluate,
    extract_normal_crop_url,
    guard_eval_paths,
    load_classifier,
    load_labels,
    looks_like_training_path,
    normalize_label,
    parse_thresholds,
    predict_samples,
    read_checkpoint_provenance,
    resolve_checkpoint_provenance,
    resolve_input_size,
    summarize,
    validate_expected_labels,
    write_outputs,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class StubClassifier:
    """Clasificator determinist, fără torch/weights."""

    classes = ("alpha", "beta")

    def __init__(self, mapping: dict[tuple[int, int, int], dict]):
        self.mapping = mapping

    def predict(self, image: Image.Image) -> dict:
        color = image.getpixel((0, 0))
        return self.mapping[color]


def _write_crop(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)
    return path


def _fixture(tmp_path: Path) -> tuple[Path, list[Prediction]]:
    """4 known + 2 unknown; una din known e greșită, una din unknown e acceptată."""
    crops = tmp_path / "crops"
    specs = [
        (
            "known_ok_high.png",
            (255, 0, 0),
            "alpha",
            {"class_key": "alpha", "confidence": 0.9, "scores": {"alpha": 0.9, "beta": 0.1}},
        ),
        (
            "known_ok_low.png",
            (0, 255, 0),
            "alpha",
            {"class_key": "alpha", "confidence": 0.45, "scores": {"alpha": 0.45, "beta": 0.40}},
        ),
        (
            "known_ok_beta.png",
            (0, 0, 255),
            "beta",
            {"class_key": "beta", "confidence": 0.8, "scores": {"alpha": 0.2, "beta": 0.8}},
        ),
        (
            "known_wrong_beta.png",
            (255, 128, 0),
            "beta",
            {"class_key": "alpha", "confidence": 0.7, "scores": {"alpha": 0.7, "beta": 0.3}},
        ),
        (
            "unknown_reject.png",
            (255, 255, 0),
            None,
            {"class_key": "alpha", "confidence": 0.12, "scores": {"alpha": 0.12, "beta": 0.10}},
        ),
        (
            "unknown_accept.png",
            (255, 0, 255),
            None,
            {"class_key": "beta", "confidence": 0.95, "scores": {"alpha": 0.05, "beta": 0.95}},
        ),
    ]
    mapping: dict[tuple[int, int, int], dict] = {}
    samples: list[LabeledCrop] = []
    for name, color, expected, result in specs:
        path = _write_crop(crops / name, color)
        mapping[color] = result
        samples.append(LabeledCrop(path, expected))
    return crops, predict_samples(StubClassifier(mapping), samples)


def _prediction(
    expected: str | None,
    predicted: str | None,
    confidence: float,
    name: str = "crop.png",
) -> Prediction:
    scores = {} if predicted is None else {predicted: confidence}
    return Prediction(
        sample=LabeledCrop(Path(name), expected),
        predicted=predicted,
        confidence=confidence,
        scores=scores,
    )


# ---------------------------------------------------------------------------
# Etichete
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("classic_character", "classic_character"),
        ("Classic Character", "classic_character"),
        (" grid_3x3-selection ", "grid_3x3_selection"),
        ("unknown", None),
        ("__unknown__", None),
        ("?", None),
        ("", None),
        (None, None),
        ("n/a", None),
    ],
)
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected


def test_load_labels_csv_and_json(tmp_path: Path):
    crops = tmp_path / "crops"
    crops.mkdir()
    _write_crop(crops / "a.png", (1, 2, 3))
    _write_crop(crops / "b.png", (4, 5, 6))

    labels = crops / "labels.csv"
    labels.write_text(
        "image,class_key,notes,source\n"
        "a.png,alpha,ok,src-a\n"
        "b.png,unknown,ood,src-b\n",
        encoding="utf-8",
    )
    samples = load_labels(labels, crops)
    assert [sample.expected for sample in samples] == ["alpha", None]
    assert [sample.note for sample in samples] == ["ok", "ood"]
    assert [sample.source for sample in samples] == ["src-a", "src-b"]
    assert samples[0].image == (crops / "a.png").resolve()

    labels_json = crops / "labels.json"
    labels_json.write_text(
        json.dumps({"a.png": "Classic Character", "b.png": "unknown"}),
        encoding="utf-8",
    )
    samples = load_labels(labels_json, crops)
    assert [sample.expected for sample in samples] == ["classic_character", None]


def test_load_labels_json_list(tmp_path: Path):
    crops = tmp_path / "crops"
    crops.mkdir()
    _write_crop(crops / "a.png", (1, 2, 3))
    labels = crops / "labels.json"
    labels.write_text(
        json.dumps(
            [
                {
                    "filename": "a.png",
                    "expected": "alpha",
                    "notes": "from list",
                }
            ]
        ),
        encoding="utf-8",
    )
    samples = load_labels(labels, crops)
    assert len(samples) == 1
    assert samples[0].expected == "alpha"
    assert samples[0].note == "from list"


def test_load_labels_rejects_duplicates(tmp_path: Path):
    crops = tmp_path / "crops"
    crops.mkdir()
    _write_crop(crops / "a.png", (1, 2, 3))
    labels = crops / "labels.csv"
    labels.write_text(
        "image,class_key\na.png,alpha\n./a.png,beta\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicat"):
        load_labels(labels, crops)


def test_real_eval_fixture_hashes_match_manifest():
    root = Path(__file__).resolve().parents[1]
    lines = (root / "data" / "real_eval" / "hashes.sha256").read_text(
        encoding="utf-8"
    ).splitlines()
    assert lines
    for line in lines:
        digest, relative = line.split(None, 1)
        path = root / relative.strip()
        assert path.is_file(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_load_labels_rejects_absolute_training_image_path(tmp_path: Path):
    dataset_image = _write_crop(tmp_path / "dataset" / "crop.png", (10, 20, 30))
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "image,class_key\n"
        f"{dataset_image},alpha\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="antrenare/dataset"):
        load_labels(labels, tmp_path)
    samples = load_labels(labels, tmp_path, allow_training_paths=True)
    assert samples[0].expected == "alpha"


def test_load_labels_rejects_missing_crop(tmp_path: Path):
    crops = tmp_path / "crops"
    crops.mkdir()
    labels = crops / "labels.csv"
    labels.write_text("image,class_key\nmissing.png,alpha\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing"):
        load_labels(labels, crops)


def test_load_labels_requires_label_column(tmp_path: Path):
    crops = tmp_path / "crops"
    crops.mkdir()
    _write_crop(crops / "a.png", (1, 2, 3))
    labels = crops / "labels.csv"
    labels.write_text("image,notes\na.png,no class column\n", encoding="utf-8")
    with pytest.raises(ValueError, match="coloană de clasă"):
        load_labels(labels, crops)


def test_validate_expected_labels():
    samples = [LabeledCrop(Path("crop.png"), "gamma")]
    with pytest.raises(ValueError, match="gamma"):
        validate_expected_labels(samples, ["alpha", "beta"])
    validate_expected_labels(samples, ["alpha", "beta"], allow_unknown_classes=True)


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------


def test_training_path_guard():
    assert looks_like_training_path(Path("/repo/dataset/foo.png"))
    assert looks_like_training_path(Path("training/data/manifest.csv"))
    assert not looks_like_training_path(Path("/repo/data/real_eval/foo.png"))
    with pytest.raises(ValueError, match="dataset"):
        guard_eval_paths(
            Path("/repo/dataset/crops"), Path("/repo/dataset/labels.csv")
        )
    guard_eval_paths(
        Path("/repo/dataset/crops"),
        Path("/repo/dataset/labels.csv"),
        allow_training_paths=True,
    )


# ---------------------------------------------------------------------------
# Metrici
# ---------------------------------------------------------------------------


def test_evaluate_known_unknown_and_confidence(tmp_path: Path):
    crops, predictions = _fixture(tmp_path)
    summary = evaluate(
        predictions,
        threshold=0.5,
        thresholds=[0.1, 0.5, 0.9],
        config={"crop_dir": str(crops)},
    )

    counts = summary["counts"]
    assert counts["total"] == 6
    assert counts["known"] == 4
    assert counts["unknown"] == 2
    assert counts["errors"] == 0
    assert counts["error_rate"] == pytest.approx(0.0)

    metrics = summary["metrics"]
    assert metrics["known_total"] == 4
    assert metrics["known_correct"] == 3
    assert metrics["known_top1_accuracy"] == pytest.approx(0.75)
    assert metrics["raw_top1_accuracy"] == pytest.approx(0.75)
    assert metrics["known_accepted"] == 3
    assert metrics["known_correct_accepted"] == 2
    assert metrics["known_acceptance_rate"] == pytest.approx(0.75)
    assert metrics["selective_accuracy"] == pytest.approx(2 / 3)
    assert metrics["unknown_total"] == 2
    assert metrics["unknown_rejected"] == 1
    assert metrics["unknown_rejection_rate"] == pytest.approx(0.5)
    assert metrics["unknown_acceptance_rate"] == pytest.approx(0.5)
    assert metrics["unknown_false_accepts"] == 1
    assert metrics["decision_accuracy"] == pytest.approx(3 / 6)
    assert metrics["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert metrics["macro_f1_supported"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)

    alpha = summary["per_class"]["alpha"]
    beta = summary["per_class"]["beta"]
    assert alpha["support"] == 2
    assert alpha["predicted"] == 3
    assert alpha["precision"] == pytest.approx(2 / 3)
    assert alpha["recall"] == pytest.approx(1.0)
    assert beta["support"] == 2
    assert beta["predicted"] == 1
    assert beta["precision"] == pytest.approx(1.0)
    assert beta["recall"] == pytest.approx(0.5)

    assert summary["confidence"]["known"]["mean"] == pytest.approx(0.7125)
    assert summary["confidence"]["known_correct"]["mean"] == pytest.approx(
        (0.9 + 0.45 + 0.8) / 3
    )
    assert summary["confidence"]["known_incorrect"]["mean"] == pytest.approx(0.7)
    assert summary["confidence"]["unknown"]["mean"] == pytest.approx(0.535)
    assert summary["confidence"]["unknown_rejected"]["mean"] == pytest.approx(0.12)
    assert summary["confidence"]["unknown_accepted"]["mean"] == pytest.approx(0.95)

    assert len(summary["false_accepts"]) == 1
    assert summary["false_accepts"][0]["predicted"] == "beta"
    assert summary["false_accepts"][0]["confidence"] == pytest.approx(0.95)
    assert len(summary["misclassified_known"]) == 1
    assert summary["misclassified_known"][0]["expected"] == "beta"
    assert summary["misclassified_known"][0]["predicted"] == "alpha"

    sweep = {row["threshold"]: row for row in summary["threshold_sweep"]}
    assert sweep[0.9]["known_acceptance_rate"] == pytest.approx(0.25)
    assert sweep[0.9]["unknown_rejection_rate"] == pytest.approx(0.5)
    assert sweep[0.5]["unknown_rejection_rate"] == pytest.approx(0.5)
    assert sweep[0.1]["known_acceptance_rate"] == pytest.approx(1.0)
    assert sweep[0.1]["unknown_rejection_rate"] == pytest.approx(0.0)


def test_unknown_metrics_are_none_without_unknown_samples():
    summary = summarize(
        [_prediction("alpha", "alpha", 0.9)], threshold=0.5
    )
    assert summary["metrics"]["unknown_total"] == 0
    assert summary["metrics"]["unknown_rejection_rate"] is None
    assert summary["metrics"]["unknown_acceptance_rate"] is None


def test_raw_scores_override_internal_threshold(tmp_path: Path):
    path = _write_crop(tmp_path / "x.png", (10, 20, 30))
    stub = StubClassifier(
        {
            (10, 20, 30): {
                "class_key": "unknown",
                "confidence": 0.95,
                "scores": {"alpha": 0.95, "beta": 0.05},
            }
        }
    )
    predictions = predict_samples(stub, [LabeledCrop(path, "alpha")])
    assert predictions[0].predicted == "alpha"
    assert predictions[0].confidence == pytest.approx(0.95)
    assert predictions[0].model_class_key == "unknown"

    summary = summarize(predictions, threshold=0.5)
    assert summary["metrics"]["raw_top1_accuracy"] == 1.0
    assert summary["metrics"]["known_top1_accuracy"] == 1.0
    assert summary["metrics"]["known_accepted"] == 1
    assert summary["metrics"]["selective_accuracy"] == 1.0


def test_argmax_other_is_abstention_even_high_confidence(tmp_path: Path):
    known = _write_crop(tmp_path / "known.png", (1, 2, 3))
    unknown = _write_crop(tmp_path / "unknown.png", (4, 5, 6))
    stub = StubClassifier(
        {
            (1, 2, 3): {
                "class_key": "unknown",
                "confidence": 0.99,
                "scores": {"other": 0.99, "alpha": 0.01},
            },
            (4, 5, 6): {
                "class_key": "unknown",
                "confidence": 0.99,
                "scores": {"other": 0.99, "alpha": 0.01},
            },
        }
    )
    predictions = predict_samples(
        stub, [LabeledCrop(known, "alpha"), LabeledCrop(unknown, None)]
    )
    assert predictions[0].predicted == "other"
    summary = summarize(predictions, threshold=0.5)
    assert summary["metrics"]["raw_top1_accuracy"] == 0.0
    assert summary["metrics"]["known_accepted"] == 0
    assert summary["metrics"]["unknown_total"] == 1
    assert summary["metrics"]["unknown_rejected"] == 1
    assert summary["metrics"]["unknown_false_accepts"] == 0


def test_load_classifier_disables_internal_threshold(monkeypatch):
    import perception.classifier as pc

    captured: dict = {}

    class FakeClassifier:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(pc, "CaptchaClassifier", FakeClassifier)
    load_classifier("weights.pt", "class_map.json", device="cpu", size=224)
    assert captured["unknown_threshold"] == 0.0
    assert captured["size"] == 224


def test_load_classifier_size_none_omits_size(monkeypatch):
    import perception.classifier as pc

    captured: dict = {}

    class FakeClassifier:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(pc, "CaptchaClassifier", FakeClassifier)
    load_classifier("weights.pt", "class_map.json", device="cpu", size=None)
    assert captured["unknown_threshold"] == 0.0
    assert "size" not in captured


def test_load_classifier_explicit_size_passed(monkeypatch):
    import perception.classifier as pc

    captured: dict = {}

    class FakeClassifier:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(pc, "CaptchaClassifier", FakeClassifier)
    load_classifier("weights.pt", "class_map.json", device="cpu", size=320)
    assert captured["size"] == 320


def test_resolve_input_size():
    assert resolve_input_size(None, 224) == 224
    assert resolve_input_size(320, 224) == 320
    assert resolve_input_size(None, None) is None


def test_read_checkpoint_provenance_model_meta(tmp_path: Path):
    weights = tmp_path / "classifier.pt"
    weights.write_bytes(b"not-a-real-checkpoint")
    (tmp_path / "model_meta.json").write_text(
        json.dumps(
            {
                "input_size": 320,
                "unknown_threshold": 0.8882,
            }
        ),
        encoding="utf-8",
    )
    provenance = read_checkpoint_provenance(weights)
    assert provenance["checkpoint_unknown_threshold"] == pytest.approx(0.8882)
    assert provenance["checkpoint_threshold_source"] == "model_meta.json.unknown_threshold"
    assert provenance["checkpoint_input_size"] == 320
    assert provenance["checkpoint_input_size_source"] == "model_meta.json.input_size"


def test_read_checkpoint_provenance_checkpoint_wins(tmp_path: Path):
    weights = tmp_path / "classifier.pt"
    weights.write_bytes(b"x")
    (tmp_path / "model_meta.json").write_text(
        json.dumps(
            {
                "input_size": 224,
                "unknown_threshold": 0.8882,
            }
        ),
        encoding="utf-8",
    )
    provenance = read_checkpoint_provenance(
        weights,
        checkpoint={"unknown_threshold": 0.7, "input_size": 320},
    )
    assert provenance["checkpoint_unknown_threshold"] == pytest.approx(0.7)
    assert provenance["checkpoint_threshold_source"] == "checkpoint.unknown_threshold"
    assert provenance["checkpoint_input_size"] == 320
    assert provenance["checkpoint_input_size_source"] == "checkpoint.input_size"


def test_resolve_checkpoint_provenance_prefers_checkpoint_over_stale_meta(
    tmp_path: Path,
):
    import torch

    weights = tmp_path / "classifier.pt"
    torch.save(
        {"input_size": 64, "unknown_threshold": 0.7},
        weights,
    )
    (tmp_path / "model_meta.json").write_text(
        json.dumps({"input_size": 224, "unknown_threshold": 0.9}),
        encoding="utf-8",
    )

    provenance = resolve_checkpoint_provenance(weights)

    assert provenance["checkpoint_input_size"] == 64
    assert provenance["checkpoint_input_size_source"] == "checkpoint.input_size"
    assert provenance["checkpoint_unknown_threshold"] == pytest.approx(0.7)
    assert provenance["checkpoint_threshold_source"] == "checkpoint.unknown_threshold"
    assert resolve_input_size(None, provenance["checkpoint_input_size"]) == 64


def test_fetch_bytes_uses_stdlib_urllib(monkeypatch):
    import urllib.request

    import scripts.eval_classifier_real as mod

    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b"payload"

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert mod._fetch_bytes("https://example.test/x", timeout=5.0) == b"payload"
    assert captured == {"url": "https://example.test/x", "timeout": 5.0}


def test_download_normal_crop_uses_stdlib_fetch(tmp_path: Path, monkeypatch):
    import io

    import scripts.eval_classifier_real as mod

    buffer = io.BytesIO()
    Image.new("RGB", (20, 10), "white").save(buffer, format="PNG")
    image_bytes = buffer.getvalue()

    def fake_fetch(url, *, timeout, session=None):
        if url.endswith("/demo/normal"):
            return b'<img alt="normal captcha example" src="captcha.png"/>'
        return image_bytes

    monkeypatch.setattr(mod, "_fetch_bytes", fake_fetch)
    path, image_url = download_normal_crop(
        tmp_path,
        page_url="https://example.test/demo/normal",
    )

    assert path.is_file()
    assert image_url == "https://example.test/demo/captcha.png"
    labels = (tmp_path / "labels.csv").read_text(encoding="utf-8")
    assert "normal_2captcha_w9h5k.jpg,classic_character" in labels


def test_build_eval_config_separates_thresholds():
    config = build_eval_config(
        crop_dir="data/real_eval",
        labels_path="data/real_eval/labels_ood.csv",
        weights="weights/unknown_v3/classifier.pt",
        class_map="weights/unknown_v3/class_map.json",
        device="cpu",
        classifier_size=224,
        size_override=None,
        applied_threshold=0.8882136940956116,
        thresholds=[0.2, 0.9],
        class_labels=["alpha"],
        provenance={
            "model_meta": "weights/unknown_v3/model_meta.json",
            "checkpoint_input_size": 224,
            "checkpoint_input_size_source": "model_meta.json.input_size",
            "checkpoint_unknown_threshold": 0.8882136940956116,
            "checkpoint_threshold_source": "model_meta.json.unknown_threshold",
        },
    )
    assert config["checkpoint_unknown_threshold"] == pytest.approx(
        0.8882136940956116
    )
    assert config["evaluator_override_threshold"] == 0.0
    assert config["applied_threshold"] == pytest.approx(0.8882136940956116)
    assert config["threshold"] == pytest.approx(0.8882136940956116)
    assert config["checkpoint_input_size"] == 224
    assert config["size"] == 224
    assert config["size_override"] is None
    assert "model_unknown_threshold" not in config


def test_model_level_abstention_is_rejected():
    predictions = [
        _prediction("alpha", "unknown", 0.99, "known.png"),
        _prediction(None, "unknown", 0.99, "unknown.png"),
        _prediction(None, "other", 0.99, "other.png"),
    ]
    summary = summarize(predictions, threshold=0.5)
    assert summary["metrics"]["raw_top1_accuracy"] == 0.0
    assert summary["metrics"]["known_top1_accuracy"] == 0.0
    assert summary["metrics"]["known_accepted"] == 0
    assert summary["metrics"]["unknown_total"] == 2
    assert summary["metrics"]["unknown_rejected"] == 2
    assert summary["metrics"]["unknown_rejection_rate"] == 1.0
    assert summary["metrics"]["unknown_acceptance_rate"] == 0.0
    assert summary["metrics"]["unknown_false_accepts"] == 0
    assert summary["metrics"]["decision_accuracy"] == pytest.approx(2 / 3)


def test_macro_f1_matches_sklearn():
    pytest.importorskip("sklearn")
    from sklearn.metrics import f1_score

    expected = ["alpha", "alpha", "beta", "beta"]
    predicted = ["alpha", "alpha", "beta", "alpha"]
    predictions = [
        _prediction(truth, guess, 0.9)
        for truth, guess in zip(expected, predicted)
    ]
    summary = summarize(predictions, threshold=0.0)
    expected_f1 = f1_score(
        expected,
        predicted,
        average="macro",
        labels=["alpha", "beta"],
        zero_division=0,
    )
    assert summary["metrics"]["macro_f1"] == pytest.approx(expected_f1)


def test_predict_samples_continue_on_error(tmp_path: Path):
    path = _write_crop(tmp_path / "x.png", (1, 1, 1))

    class Boom:
        classes = ("alpha",)

        def predict(self, image):
            raise RuntimeError("boom")

    sample = LabeledCrop(path, "alpha")
    with pytest.raises(RuntimeError, match="eșuat"):
        predict_samples(Boom(), [sample])

    predictions = predict_samples(Boom(), [sample], continue_on_error=True)
    assert predictions[0].error is not None
    assert "boom" in predictions[0].error
    summary = summarize(predictions, threshold=0.5)
    assert summary["counts"]["errors"] == 1
    assert summary["counts"]["known"] == 0
    assert summary["metrics"]["known_top1_accuracy"] is None


# ---------------------------------------------------------------------------
# Output și captură
# ---------------------------------------------------------------------------


def test_write_outputs(tmp_path: Path):
    crops, predictions = _fixture(tmp_path)
    summary = evaluate(
        predictions,
        threshold=0.5,
        thresholds=[0.5],
        config={
            "crop_dir": str(crops),
            "labels_path": str(crops / "labels.csv"),
            "weights": "weights/classifier.pt",
            "class_map": "weights/class_map.json",
            "device": "cpu",
            "size": 224,
        },
    )
    summary["generated_at"] = "2026-01-01T00:00:00+00:00"

    paths = write_outputs(
        tmp_path / "out",
        summary,
        predictions,
        crop_dir=crops,
        save_scores=True,
    )
    for key in ("predictions", "summary", "report"):
        assert Path(paths[key]).is_file()

    with Path(paths["predictions"]).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert set(rows[0]) >= {
        "image",
        "expected",
        "kind",
        "predicted",
        "confidence",
        "model_class_key",
        "model_confidence",
        "accepted",
        "correct",
        "top3",
        "note",
        "error",
        "scores_json",
    }
    assert any(row["kind"] == "unknown" for row in rows)
    assert any(row["accepted"] == "true" for row in rows)

    summary_json = json.loads(
        Path(paths["summary"]).read_text(encoding="utf-8")
    )
    assert summary_json["metrics"]["known_total"] == 4
    assert summary_json["counts"]["unknown"] == 2

    report = Path(paths["report"]).read_text(encoding="utf-8")
    assert "Real-crop classifier evaluation" in report
    assert "W9H5K" in report
    assert "Unknown rejection rate" in report
    assert "Macro-F1" in report
    assert "predictions.csv" not in report  # raportul nu pretinde că e CSV-ul


def test_append_label_row_deduplicates(tmp_path: Path):
    labels = tmp_path / "labels.csv"
    assert (
        append_label_row(
            labels,
            "a.jpg",
            "classic_character",
            note="test",
            source="https://example.test/a.jpg",
        )
        is True
    )
    assert append_label_row(labels, "a.jpg", "classic_character") is False
    with labels.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["class_key"] == "classic_character"
    assert rows[0]["source"] == "https://example.test/a.jpg"


def test_extract_normal_crop_url():
    html_src_first = (
        '<img class="_captchaImage_x" src="/dist/web/assets/captcha-abc.jpg" '
        'alt="normal captcha example" width="250" height="50"/>'
    )
    html_alt_first = '<img alt="normal captcha example" src="captcha.jpg"/>'
    assert (
        extract_normal_crop_url(html_src_first)
        == "/dist/web/assets/captcha-abc.jpg"
    )
    assert extract_normal_crop_url(html_alt_first) == "captcha.jpg"
    with pytest.raises(ValueError):
        extract_normal_crop_url("<img src='x.png'>")


def test_parse_thresholds():
    assert parse_thresholds(0.5, "0.9,0.2,0.5") == [0.2, 0.5, 0.9]
    with pytest.raises(ValueError):
        parse_thresholds(1.5, None)
