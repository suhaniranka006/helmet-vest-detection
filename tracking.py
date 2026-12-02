# READ ORDER: Step 3 of 9 — ByteTrack video tracking & verdict smoothing | Next: meta_classifier.py
# WHAT:  Multi-object ByteTrack video tracker with per-worker sliding-window (`track_id`) verdict smoothing.
# WHEN:  Runs frame-by-frame during the Video tab in app.py on uploaded site footage or webcam streams.
# WHY:   Prevents frame-level helmet/vest flicker when a detector briefly misses a hard-to-see vest in one frame.
# WHERE: Called by app.py (Video tab) -> delegates per-frame rules to verdict.py; next file -> meta_classifier.py.
"""Video and webcam PPE tracking with per-track temporal verdict smoothing.

Uses Ultralytics person tracking (`model.track(..., persist=True)`) so each worker gets
a persistent track ID across frames, and smooths per-frame SAFE / NOT SAFE / UNCERTAIN
fluctuations over a sliding window.

CLI usage:
    python tracking.py --source path/to/video.mp4 --out output.mp4
    python tracking.py --source 0 --show   # webcam mode (local GUI)
"""
import argparse
from collections import Counter, deque
import os

from verdict import assign_ppe_indices, decide

# BGR colors for OpenCV drawing
BGR_COLOR = {
    "SAFE": (0, 170, 0),
    "NOT SAFE": (0, 0, 220),
    "UNCERTAIN": (0, 140, 255),
}
# Tie-breaker priority when counts in the sliding window are equal (safety-first).
VERDICT_PRIORITY = {"NOT SAFE": 3, "UNCERTAIN": 2, "SAFE": 1}


class TrackVerdictSmoother:
    """Smooths per-person verdicts over a bounded sliding window per track ID."""

    def __init__(self, window_size=7):
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = int(window_size)
        self._windows = {}
        self._history = {}

    def update(self, track_id, raw_verdict):
        """Record `raw_verdict` for `track_id` and return the smoothed verdict."""
        # FLOW: Keep only the most recent `window_size` verdicts per tracked worker ID.
        if track_id not in self._windows:
            self._windows[track_id] = deque(maxlen=self.window_size)
            self._history[track_id] = Counter()

        self._windows[track_id].append(raw_verdict)
        self._history[track_id][raw_verdict] += 1

        # WHY: Majority vote removes 1-frame detector flicker; VERDICT_PRIORITY ensures ties
        #      never falsely round up to SAFE when NOT SAFE or UNCERTAIN is equally likely.
        counts = Counter(self._windows[track_id])
        return max(
            counts,
            key=lambda v: (counts[v], VERDICT_PRIORITY.get(v, 0)),
        )

    def current_verdict(self, track_id):
        """Return the latest smoothed verdict for `track_id`, or None if unseen."""
        win = self._windows.get(track_id)
        if not win:
            return None
        counts = Counter(win)
        return max(counts, key=lambda v: (counts[v], VERDICT_PRIORITY.get(v, 0)))

    def summary(self):
        """Return per-track statistics sorted by track_id."""
        rows = []
        for tid in sorted(self._history):
            hist = self._history[tid]
            total = sum(hist.values())
            rows.append({
                "Track ID": tid,
                "Frames": total,
                "Stable Verdict": self.current_verdict(tid),
                "Safe Frames": hist["SAFE"],
                "Unsafe Frames": hist["NOT SAFE"],
                "Uncertain Frames": hist["UNCERTAIN"],
            })
        return rows


def annotate_frame(
    frame_bgr,
    ppe_model,
    person_model,
    smoother,
    ppe_conf=0.25,
    person_conf=0.40,
    imgsz=640,
    assign_mode="region",
    tracker="bytetrack.yaml",
):
    """Run person tracking + PPE detection on one BGR frame and draw verdicts."""
    import cv2

    # FLOW: Step 1 - Detect PPE boxes per frame and track people across frames (ByteTrack + persist=True).
    # WHY: `persist=True` keeps the same numeric track_id for a walking worker across consecutive frames.
    ppe_res = ppe_model.predict(frame_bgr, conf=ppe_conf, imgsz=imgsz, verbose=False)[0]
    per_res = person_model.track(
        frame_bgr,
        conf=person_conf,
        imgsz=imgsz,
        classes=[0],
        persist=True,
        tracker=tracker,
        verbose=False,
    )[0]

    ppe_items = [
        (ppe_model.names[int(c)], b.tolist(), float(s))
        for c, b, s in zip(ppe_res.boxes.cls, ppe_res.boxes.xyxy, ppe_res.boxes.conf)
    ]
    persons = [b.tolist() for b in per_res.boxes.xyxy]

    # WHY: ByteTrack IDs can be None if no tracker ID was assigned yet; fall back cleanly to 1..N.
    raw_ids = getattr(per_res.boxes, "id", None)
    if raw_ids is not None:
        track_ids = [int(t) for t in raw_ids.tolist()]
    else:
        track_ids = list(range(1, len(persons) + 1))

    # FLOW: Step 2 - Assign PPE by body region, compute raw verdict, and smooth per track ID.
    indices_per_person, _ = assign_ppe_indices(ppe_items, persons, mode=assign_mode)

    annotated = frame_bgr.copy()
    frame_verdicts = []
    for tid, pbox, item_idxs in zip(track_ids, persons, indices_per_person):
        mine = [ppe_items[idx] for idx in item_idxs]
        raw_verdict, why = decide({n for n, _, _ in mine})
        stable_verdict = smoother.update(tid, raw_verdict)
        color = BGR_COLOR[stable_verdict]

        x1, y1, x2, y2 = [int(round(v)) for v in pbox]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            annotated,
            f"ID {tid}: {stable_verdict}",
            (x1, max(y1 - 8, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
        for n, b, s in mine:
            bx1, by1, bx2, by2 = [int(round(v)) for v in b]
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (255, 255, 255), 2)
            cv2.putText(
                annotated,
                f"{n} {s:.2f}",
                (bx1 + 2, by1 + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
        frame_verdicts.append((tid, stable_verdict, why))

    return annotated, frame_verdicts


def process_video(
    input_path,
    output_path,
    ppe_model,
    person_model,
    ppe_conf=0.25,
    person_conf=0.40,
    imgsz=640,
    assign_mode="region",
    window_size=7,
    frame_stride=1,
    max_frames=None,
):
    """Process an input video file, write annotated MP4, and return (output_path, summary, stats)."""
    import cv2

    if frame_stride < 1:
        raise ValueError("frame_stride must be >= 1")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = max(fps / frame_stride, 1.0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, out_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video writer: {output_path}")

    smoother = TrackVerdictSmoother(window_size=window_size)
    read_frames = 0
    processed_frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            read_frames += 1
            if (read_frames - 1) % frame_stride != 0:
                continue

            annotated, _ = annotate_frame(
                frame,
                ppe_model,
                person_model,
                smoother,
                ppe_conf=ppe_conf,
                person_conf=person_conf,
                imgsz=imgsz,
                assign_mode=assign_mode,
            )
            writer.write(annotated)
            processed_frames += 1
            if max_frames is not None and processed_frames >= max_frames:
                break
    finally:
        cap.release()
        writer.release()

    stats = {
        "frames_read": read_frames,
        "frames_processed": processed_frames,
        "unique_tracks": len(smoother.summary()),
        "fps": round(out_fps, 2),
    }
    return str(output_path), smoother.summary(), stats


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="Video path or webcam index (e.g. 0)")
    ap.add_argument("--out", default="tracked_output.mp4")
    ap.add_argument("--ppe_weights", default=os.path.join(root, "models", "best_n.pt"))
    ap.add_argument("--person_weights", default=os.path.join(root, "yolov8n.pt"))
    ap.add_argument("--ppe_conf", type=float, default=0.25)
    ap.add_argument("--person_conf", type=float, default=0.40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--assign_mode", choices=["region", "center"], default="region")
    ap.add_argument("--window_size", type=int, default=7)
    ap.add_argument("--frame_stride", type=int, default=1)
    ap.add_argument("--show", action="store_true", help="Display live OpenCV window (for webcam)")
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    person_w = args.person_weights if os.path.exists(args.person_weights) else "yolov8n.pt"
    ppe_model = YOLO(args.ppe_weights)
    person_model = YOLO(person_w)

    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam {args.source}")
        smoother = TrackVerdictSmoother(window_size=args.window_size)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                annotated, _ = annotate_frame(
                    frame, ppe_model, person_model, smoother,
                    ppe_conf=args.ppe_conf, person_conf=args.person_conf,
                    imgsz=args.imgsz, assign_mode=args.assign_mode,
                )
                if args.show:
                    cv2.imshow("Helmet & Vest Tracking (press q to quit)", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if args.show:
                cv2.destroyAllWindows()
        print("Track summary:", smoother.summary())
    else:
        out, summary, stats = process_video(
            args.source, args.out, ppe_model, person_model,
            ppe_conf=args.ppe_conf, person_conf=args.person_conf,
            imgsz=args.imgsz, assign_mode=args.assign_mode,
            window_size=args.window_size, frame_stride=args.frame_stride,
        )
        print("Stats:", stats)
        print("Track summary:", summary)
        print("Saved:", out)


if __name__ == "__main__":
    main()
