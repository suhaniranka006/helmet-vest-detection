# TEST FILE: Unit tests for Steps 7 & 9 (`eval/compare_yolo_world.py`, `train_balanced.py`)
# WHAT:  Pytest tests for `No-Vest` minority oversampling manifests and YOLO-World prompt label normalization.
# WHEN:  Runs during `pytest` and CI on lightweight synthetic label files.
# WHY:   Prevents silent class-ID/label mapping bugs before launching expensive GPU training runs.
# WHERE: Located in helmet-vest-detection/tests/; tests ../train_balanced.py and ../eval/compare_yolo_world.py.
"""Unit tests for minority-class balancing helpers and YOLO-World label mapping."""
import pytest

from compare_yolo_world import WORLD_PROMPT_MAP, map_world_detections
from train_balanced import build_balanced_manifest, compute_class_counts, parse_yolo_label_file


def test_parse_yolo_label_file_and_counts(tmp_path):
    lbl_dir = tmp_path / "labels"
    lbl_dir.mkdir()
    (lbl_dir / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n2 0.5 0.6 0.3 0.3\n", encoding="utf-8")
    (lbl_dir / "b.txt").write_text("0 0.5 0.5 0.2 0.2\n0 0.2 0.2 0.1 0.1\n", encoding="utf-8")

    assert parse_yolo_label_file(lbl_dir / "a.txt") == [0, 2]
    counts = compute_class_counts(lbl_dir, ["Helmet", "No-Helmet", "No-Vest", "Vest"])
    assert counts["Helmet"] == {"instances": 3, "images": 2}
    assert counts["No-Vest"] == {"instances": 1, "images": 1}
    assert counts["Vest"] == {"instances": 0, "images": 0}


def test_build_balanced_manifest_oversamples_target_class(tmp_path):
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()

    (img_dir / "has_novest.jpg").write_bytes(b"img1")
    (img_dir / "only_helmet.jpg").write_bytes(b"img2")
    (lbl_dir / "has_novest.txt").write_text("2 0.5 0.5 0.3 0.4\n", encoding="utf-8")
    (lbl_dir / "only_helmet.txt").write_text("0 0.5 0.2 0.2 0.2\n", encoding="utf-8")

    manifest, stats = build_balanced_manifest(img_dir, lbl_dir, target_class_ids=[2], oversample_factor=3)
    assert stats == {"original_images": 2, "repeated_images": 1, "balanced_images": 4}
    assert sum("has_novest.jpg" in p for p in manifest) == 3
    assert sum("only_helmet.jpg" in p for p in manifest) == 1

    with pytest.raises(ValueError):
        build_balanced_manifest(img_dir, lbl_dir, target_class_ids=[2], oversample_factor=0)


def test_map_world_detections_maps_prompts_to_canonical_labels():
    prompts = list(WORLD_PROMPT_MAP.keys())
    raw = [(0, [10, 10, 50, 50]), (3, [20, 60, 80, 120]), (99, [0, 0, 1, 1])]
    mapped = map_world_detections(raw, prompts)
    assert mapped == [
        ("Helmet", [10, 10, 50, 50]),
        ("No-Vest", [20, 60, 80, 120]),
    ]
