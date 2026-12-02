# TEST FILE: Unit tests for Step 5 (`eval/metrics.py`)
# WHAT:  Pytest suite validating count-based ground-truth precision, recall, F1, and edge-case zero divisions.
# WHEN:  Runs during `pytest` and CI before shipping eval script updates.
# WHY:   Guarantees reported offline benchmark numbers are mathematically bug-free.
# WHERE: Located in helmet-vest-detection/tests/; imports and tests ../eval/metrics.py.
"""pytest tests for eval/metrics.py (the maths that compares predicted verdicts with ground truth)."""
from metrics import compute


def row(eq=0, ne=0, un=0):
    """One ground-truth row: eq = fully equipped, ne = not equipped, un = unsure."""
    return {"people": eq + ne + un, "eq": eq, "ne": ne, "un": un}


def test_perfect_prediction():
    truth = {"a.jpg": row(eq=2), "b.jpg": row(eq=1, ne=1)}
    pred = {"a.jpg": ["SAFE", "SAFE"], "b.jpg": ["SAFE", "NOT SAFE"]}
    m = compute(truth, pred)
    assert m["people_recall"] == 1.0
    assert m["extra_people"] == 0
    assert m["unsafe_image_precision"] == 1.0
    assert m["unsafe_image_recall"] == 1.0
    assert m["image_accuracy"] == 1.0
    assert m["false_safe_rate"] == 0.0
    assert m["clean_images_wrongly_flagged"] == 0


def test_missed_people_lower_recall():
    m = compute({"a.jpg": row(eq=4)}, {"a.jpg": ["SAFE"]})
    assert m["people_recall"] == 0.25


def test_extra_people_are_counted():
    m = compute({"a.jpg": row(eq=1)}, {"a.jpg": ["SAFE", "UNCERTAIN", "UNCERTAIN"]})
    assert m["extra_people"] == 2
    assert m["people_recall"] == 1.0


def test_false_safe_is_counted():
    # the model says 2 SAFE but only 1 person was really fully equipped
    m = compute({"a.jpg": row(eq=1, ne=1)}, {"a.jpg": ["SAFE", "SAFE"]})
    assert m["false_safe_people"] == 1
    assert m["false_safe_rate"] == 0.5
    assert m["unsafe_image_fn"] == 1


def test_false_alarm_on_clean_image():
    m = compute({"a.jpg": row(eq=2)}, {"a.jpg": ["NOT SAFE", "SAFE"]})
    assert m["unsafe_image_fp"] == 1
    assert m["clean_images"] == 1
    assert m["clean_images_wrongly_flagged"] == 1


def test_image_with_unsure_is_not_a_clean_image():
    m = compute({"a.jpg": row(eq=1, un=1)}, {"a.jpg": ["NOT SAFE", "SAFE"]})
    assert m["clean_images"] == 0


def test_empty_denominators_give_none():
    m = compute({"a.jpg": row()}, {"a.jpg": []})
    assert m["people_recall"] is None
    assert m["unsafe_image_precision"] is None
    assert m["false_safe_rate"] is None


def test_only_common_images_are_used():
    m = compute({"a.jpg": row(eq=1), "b.jpg": row(eq=1)}, {"a.jpg": ["SAFE"]})
    assert m["images"] == 1
