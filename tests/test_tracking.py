# TEST FILE: Unit tests for Step 3 (`tracking.py`)
# WHAT:  Pytest tests for ByteTrack persistent `track_id` assignment and sliding-window verdict smoothing.
# WHEN:  Runs during local `pytest` and GitHub Actions CI without needing real MP4 video files.
# WHY:   Verifies temporal majority-vote smoothing works deterministically across simulated frames.
# WHERE: Located in helmet-vest-detection/tests/; tests ../tracking.py.
"""Unit tests for video tracking and per-track verdict smoothing."""
import numpy as np
import pytest

from tracking import TrackVerdictSmoother, process_video


def test_smoother_suppresses_single_frame_flicker():
    smoother = TrackVerdictSmoother(window_size=5)
    for _ in range(4):
        assert smoother.update(1, "SAFE") == "SAFE"
    # One noisy UNCERTAIN frame should not flip a 4-to-1 majority.
    assert smoother.update(1, "UNCERTAIN") == "SAFE"


def test_smoother_tie_breaker_prefers_safety_risk():
    smoother = TrackVerdictSmoother(window_size=4)
    smoother.update(1, "SAFE")
    assert smoother.update(1, "NOT SAFE") == "NOT SAFE"
    assert smoother.update(2, "SAFE") == "SAFE"
    assert smoother.update(2, "UNCERTAIN") == "UNCERTAIN"


def test_smoother_window_forgets_old_frames():
    smoother = TrackVerdictSmoother(window_size=3)
    assert smoother.update(7, "SAFE") == "SAFE"
    assert smoother.update(7, "SAFE") == "SAFE"
    assert smoother.update(7, "NOT SAFE") == "SAFE"
    # Once the window slides past the initial SAFE frames, NOT SAFE wins.
    assert smoother.update(7, "NOT SAFE") == "NOT SAFE"

    rows = smoother.summary()
    assert len(rows) == 1
    assert rows[0]["Track ID"] == 7
    assert rows[0]["Frames"] == 4
    assert rows[0]["Stable Verdict"] == "NOT SAFE"
    assert rows[0]["Safe Frames"] == 2
    assert rows[0]["Unsafe Frames"] == 2


def test_smoother_invalid_window():
    with pytest.raises(ValueError):
        TrackVerdictSmoother(window_size=0)


class _DummyBoxes:
    def __init__(self, cls_list, xyxy_list, conf_list, id_list=None):
        self.cls = np.array(cls_list, dtype=float)
        self.xyxy = np.array(xyxy_list, dtype=float)
        self.conf = np.array(conf_list, dtype=float)
        self.id = np.array(id_list, dtype=float) if id_list is not None else None


class _DummyResult:
    def __init__(self, boxes, names=None):
        self.boxes = boxes
        self.names = names or {}


class _DummyPPEModel:
    names = {0: "Helmet", 3: "Vest"}

    def predict(self, *args, **kwargs):
        boxes = _DummyBoxes(
            [0, 3],
            [[30, 10, 70, 45], [20, 60, 80, 130]],
            [0.92, 0.88],
        )
        return [_DummyResult(boxes, self.names)]


class _DummyPersonModel:
    def track(self, *args, **kwargs):
        boxes = _DummyBoxes(
            [0],
            [[0, 0, 100, 200]],
            [0.91],
            id_list=[10],
        )
        return [_DummyResult(boxes)]


def test_process_video_round_trip_with_mock_models(tmp_path):
    cv2 = pytest.importorskip("cv2")
    in_video = tmp_path / "sample.mp4"
    out_video = tmp_path / "annotated.mp4"

    writer = cv2.VideoWriter(
        str(in_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (320, 240),
    )
    for _ in range(4):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    out_path, summary, stats = process_video(
        in_video,
        out_video,
        _DummyPPEModel(),
        _DummyPersonModel(),
        window_size=3,
        frame_stride=2,
    )
    assert out_path == str(out_video)
    assert out_video.exists() and out_video.stat().st_size > 0
    assert stats["frames_read"] == 4
    assert stats["frames_processed"] == 2
    assert stats["unique_tracks"] == 1
    assert summary == [{
        "Track ID": 10,
        "Frames": 2,
        "Stable Verdict": "SAFE",
        "Safe Frames": 2,
        "Unsafe Frames": 0,
        "Uncertain Frames": 0,
    }]
