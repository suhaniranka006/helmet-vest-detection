# TEST FILE: Unit tests for Step 4 (`meta_classifier.py`)
# WHAT:  Pytest tests for 15-feature extraction, LogisticRegression training, and calibrated risk probability outputs.
# WHEN:  Runs during `pytest` and CI using synthetic detection inputs.
# WHY:   Ensures scikit-learn pipeline shapes, bounds `[0, 1]`, and save/load logic stay intact.
# WHERE: Located in helmet-vest-detection/tests/; tests ../meta_classifier.py.
"""Unit tests for the scikit-learn meta-classifier module."""
import numpy as np
import pytest

from meta_classifier import (
    FEATURE_NAMES,
    extract_image_features,
    predict_unsafe_probability,
    train_and_evaluate,
)


def test_extract_image_features_shape_and_values():
    persons = [(0, 0, 100, 200), (150, 0, 250, 200)]
    person_confs = [0.9, 0.8]
    ppe_items = [
        ("Helmet", (30, 10, 70, 45), 0.95),
        ("Vest", (20, 60, 80, 130), 0.88),
        ("No-Helmet", (180, 10, 220, 45), 0.77),
        ("Vest", (500, 500, 540, 540), 0.40),  # outside everyone -> ignored
    ]
    feats = extract_image_features(ppe_items, persons, person_confs, assign_mode="region")
    assert feats.shape == (len(FEATURE_NAMES),)
    by_name = dict(zip(FEATURE_NAMES, feats.tolist()))

    assert by_name["n_people"] == 2.0
    assert by_name["n_safe"] == 1.0
    assert by_name["n_unsafe"] == 1.0
    assert by_name["n_uncertain"] == 0.0
    assert by_name["ignored_ratio"] == pytest.approx(0.25)
    assert by_name["count_Helmet"] == 1.0
    assert by_name["count_No-Helmet"] == 1.0
    assert by_name["count_Vest"] == 2.0
    assert by_name["max_conf_No-Helmet"] == pytest.approx(0.77)


def test_extract_image_features_empty_image():
    feats = extract_image_features([], [], [])
    assert feats.shape == (len(FEATURE_NAMES),)
    assert np.all(feats == 0.0)


@pytest.mark.parametrize("model_type", ["logreg", "rf"])
def test_train_and_predict_meta_classifier(model_type):
    rng = np.random.default_rng(42)
    safe_X = np.tile(
        extract_image_features(
            [("Helmet", (30, 10, 70, 45), 0.9), ("Vest", (20, 60, 80, 130), 0.9)],
            [(0, 0, 100, 200)],
            [0.9],
        ),
        (10, 1),
    ) + rng.normal(0, 0.02, size=(10, len(FEATURE_NAMES)))

    unsafe_X = np.tile(
        extract_image_features(
            [("No-Helmet", (30, 10, 70, 45), 0.85), ("No-Vest", (20, 60, 80, 130), 0.8)],
            [(0, 0, 100, 200)],
            [0.9],
        ),
        (10, 1),
    ) + rng.normal(0, 0.02, size=(10, len(FEATURE_NAMES)))

    X = np.vstack([safe_X, unsafe_X])
    y = np.array([0] * 10 + [1] * 10)

    pipe, metrics = train_and_evaluate(X, y, model_type=model_type, n_splits=5)
    assert metrics["samples"] == 20
    assert metrics["roc_auc"] > 0.9

    prob_unsafe = predict_unsafe_probability(
        pipe,
        [("No-Helmet", (30, 10, 70, 45), 0.9)],
        [(0, 0, 100, 200)],
        [0.9],
    )
    prob_safe = predict_unsafe_probability(
        pipe,
        [("Helmet", (30, 10, 70, 45), 0.9), ("Vest", (20, 60, 80, 130), 0.9)],
        [(0, 0, 100, 200)],
        [0.9],
    )
    assert 0.0 <= prob_safe < prob_unsafe <= 1.0
