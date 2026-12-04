"""Tests for scripts/eval_classifier_holdout.py decision + metrics."""

from __future__ import annotations

import json

import pytest

from scripts.eval_classifier_holdout import (
    RULE,
    UNKNOWN,
    apply_decision,
    compute_metrics,
    expected_decision,
    resolve_class_map,
    resolve_input_size,
    resolve_threshold,
    validate_model_meta_classes,
    validate_unknown_rule,
)


def test_expected_decision_maps_only_other_to_unknown():
    assert expected_decision("classic_character") == "classic_character"
    assert expected_decision("other") == UNKNOWN


def test_apply_decision_matches_inference_rule_strictly():
    assert apply_decision(["alpha"], [0.5], 0.5) == ["alpha"]
    assert apply_decision(["alpha"], [0.4999], 0.5) == [UNKNOWN]
    assert apply_decision(["other"], [1.0], 0.0) == [UNKNOWN]
    assert apply_decision(["alpha"], [0.0], 0.0) == ["alpha"]
    assert apply_decision(["alpha"], [0.999], 1.0) == [UNKNOWN]
    assert apply_decision(["alpha"], [1.0], 1.0) == ["alpha"]


def test_compute_metrics_known_and_other_rates():
    expected = ["alpha", "beta", "alpha", "other", "other", "other"]
    raw = ["alpha", "alpha", "gamma", "other", "alpha", "other"]
    probabilities = [0.9, 0.8, 0.4, 0.99, 0.3, 0.95]
    final = apply_decision(raw, probabilities, 0.5)

    assert final == ["alpha", "alpha", UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN]
    metrics = compute_metrics(expected, raw, final)

    assert metrics["total"] == 6
    assert metrics["known_total"] == 3
    assert metrics["other_total"] == 3
    assert metrics["raw_accuracy"] == pytest.approx(3 / 6)
    assert metrics["decision_accuracy"] == pytest.approx(4 / 6)
    assert metrics["known_accepted"] == 2
    assert metrics["known_rejected"] == 1
    assert metrics["known_acceptance_rate"] == pytest.approx(2 / 3)
    assert metrics["known_rejection_rate"] == pytest.approx(1 / 3)
    assert metrics["selective_accuracy_known_accepted"] == pytest.approx(0.5)
    assert metrics["other_rejected"] == 3
    assert metrics["other_rejection_rate"] == pytest.approx(1.0)
    assert metrics["other_false_accepts"] == 0
    assert metrics["macro_f1_final"] is not None
    assert metrics["support"][UNKNOWN] == 3
    assert metrics["support"]["alpha"] == 2
    assert metrics["support"]["beta"] == 1


def test_validate_unknown_rule_accepts_exact_perception_rule():
    checkpoint = {
        "unknown_rule": RULE,
        "unknown_threshold_meta": {"rule": RULE},
    }
    model_meta = {"unknown_rule": RULE}
    assert validate_unknown_rule(checkpoint, model_meta) == RULE


def test_validate_unknown_rule_refuses_missing_v1_metadata():
    with pytest.raises(ValueError, match="v1|missing"):
        validate_unknown_rule({}, {})


def test_validate_unknown_rule_refuses_old_pother_rule():
    v1_rule = "unknown if softmax(P(other)) >= unknown_threshold"
    with pytest.raises(ValueError, match="does not match|v1"):
        validate_unknown_rule({"unknown_rule": v1_rule}, {})


def test_validate_unknown_rule_rejects_checkpoint_model_meta_mismatch():
    with pytest.raises(ValueError, match="does not match"):
        validate_unknown_rule(
            {"unknown_rule": RULE},
            {"unknown_rule": "some other rule"},
        )


def test_validate_unknown_rule_rejects_threshold_without_rule():
    with pytest.raises(ValueError, match="unknown_rule"):
        validate_unknown_rule({"unknown_threshold": 0.5}, {})


def test_validate_unknown_rule_rejects_cross_source_threshold_without_rule():
    checkpoint = {"unknown_threshold": 0.5}
    model_meta = {"unknown_rule": RULE}
    with pytest.raises(ValueError, match="checkpoint.*unknown_rule|unknown_rule"):
        validate_unknown_rule(checkpoint, model_meta)


def test_validate_unknown_rule_accepts_threshold_with_rule():
    checkpoint = {
        "unknown_threshold": 0.5,
        "unknown_threshold_meta": {"rule": RULE},
    }
    assert validate_unknown_rule(checkpoint, {}) == RULE


def test_validate_model_meta_classes_matches_class_map():
    class_map = {"a": 0, "other": 1}
    validate_model_meta_classes({"classes": ["a", "other"]}, class_map)
    with pytest.raises(ValueError, match="classes do not match"):
        validate_model_meta_classes({"classes": ["x", "other"]}, class_map)
    with pytest.raises(ValueError, match="no classes"):
        validate_model_meta_classes({"unknown_threshold": 0.5}, class_map)


def test_resolve_threshold_validates_bool_finite_and_range():
    checkpoint = {"unknown_threshold": 0.5, "unknown_threshold_meta": {"rule": RULE}}
    assert resolve_threshold(None, checkpoint, {}) == (0.5, "checkpoint")
    for bad in (True, float("nan"), float("inf"), -0.1, 1.1):
        with pytest.raises(ValueError):
            resolve_threshold(None, {"unknown_threshold": bad}, {})
    with pytest.raises(ValueError):
        resolve_threshold(1.1, checkpoint, {})


def test_resolve_class_map_validates_embedded_and_file(tmp_path):
    class_map = {"a": 0, "other": 1}
    meta = {"class_map": class_map, "classes": ["a", "other"]}
    path = tmp_path / "class_map.json"
    path.write_text(json.dumps(class_map), encoding="utf-8")

    assert resolve_class_map(path, meta) == class_map
    assert resolve_class_map(None, meta) == class_map


def test_resolve_class_map_rejects_file_mismatch(tmp_path):
    meta = {"class_map": {"a": 0, "other": 1}, "classes": ["a", "other"]}
    path = tmp_path / "class_map.json"
    path.write_text(json.dumps({"a": 1, "other": 0}), encoding="utf-8")

    with pytest.raises(ValueError, match="class_map mismatch"):
        resolve_class_map(path, meta)


def test_resolve_class_map_rejects_classes_order_mismatch():
    meta = {"class_map": {"a": 0, "other": 1}, "classes": ["other", "a"]}
    with pytest.raises(ValueError, match="classes mismatch"):
        resolve_class_map(None, meta)


def test_resolve_input_size_uses_embedded_and_rejects_mismatch():
    assert resolve_input_size(None, {"input_size": 224}) == 224
    assert resolve_input_size(224, {"input_size": 224}) == 224
    with pytest.raises(ValueError, match="input_size mismatch"):
        resolve_input_size(320, {"input_size": 224})
    with pytest.raises(ValueError, match="not embedded"):
        resolve_input_size(None, {})
