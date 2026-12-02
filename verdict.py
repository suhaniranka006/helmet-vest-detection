# READ ORDER: Step 1 of 9 — Core PPE-personal protective equipment rules & body-region matching | Next: app.py
# WHAT:  Pure-Python PPE safety verdict engine: body-region matching (upper helmet / torso vest) and SAFE/UNSAFE/UNCERTAIN rules.
# WHEN:  Runs on every image upload, video frame, REST API request, and evaluation run.
# WHY:   Keeps safety business logic decoupled from heavy YOLO/PyTorch imports so rule changes are fast and unit-testable.
# WHERE: Called by app.py, tracking.py, api.py, eval/run_eval.py, and tests/test_verdict.py; next file -> app.py.
"""Pure-Python verdict logic (no model / no image libraries), so it can be unit tested quickly."""

# FLOW: Step 1 - Define PPE label groups and vertical body-region bands.
# WHY: Isolating this pure-Python rule engine lets pytest verify all 16 combinations
#      in milliseconds without loading PyTorch or YOLO weights.
UNSAFE_CLASSES = {"No-Helmet", "No-Vest"}
HEAD_CLASSES = {"Helmet", "No-Helmet"}
TORSO_CLASSES = {"Vest", "No-Vest"}

# Vertical body-region fractions (relative to person box height) for PPE matching.
# WHY: Generous bands (0-45% head, 18-85% torso) tolerate bending/partial crops while
#      blocking false positives like bright shoes (helmet) or orange hoods (vest).
HEAD_Y_RANGE = (0.0, 0.45)
HEAD_ANCHOR_Y = 0.18
TORSO_Y_RANGE = (0.18, 0.85)
TORSO_ANCHOR_Y = 0.45


def box_center(box):
    """Return (cx, cy) centre of (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def center_inside(box, person_box):
    """True if the centre of `box` lies inside `person_box`. Boxes are (x1, y1, x2, y2)."""
    # WHY: Using box centre instead of full IoU handles small PPE boxes (e.g. a tiny helmet)
    #      nested inside a much larger full-body person box.
    cx, cy = box_center(box)
    px1, py1, px2, py2 = person_box
    return px1 <= cx <= px2 and py1 <= cy <= py2


def body_region(person_box, label):
    """Return (region_box, anchor_xy) on `person_box` expected for `label`."""
    px1, py1, px2, py2 = person_box
    ph = max(py2 - py1, 0.0)
    ax = (px1 + px2) / 2

    # FLOW: Pick expected region + anchor point based on whether PPE belongs on head or torso.
    if label in HEAD_CLASSES:
        y1_frac, y2_frac = HEAD_Y_RANGE
        return (px1, py1 + y1_frac * ph, px2, py1 + y2_frac * ph), (ax, py1 + HEAD_ANCHOR_Y * ph)
    if label in TORSO_CLASSES:
        y1_frac, y2_frac = TORSO_Y_RANGE
        return (px1, py1 + y1_frac * ph, px2, py1 + y2_frac * ph), (ax, py1 + TORSO_ANCHOR_Y * ph)
    return person_box, (ax, (py1 + py2) / 2)


def _region_distance_sq(ppe_box, person_box, label):
    """Normalized squared distance from PPE centre to expected body-region anchor."""
    # WHY: Normalizing by person width/height prevents big foreground boxes from winning
    #      unfairly over smaller background boxes during overlap tie-breaking.
    cx, cy = box_center(ppe_box)
    _, (ax, ay) = body_region(person_box, label)
    px1, py1, px2, py2 = person_box
    pw = max(px2 - px1, 1.0)
    ph = max(py2 - py1, 1.0)
    return ((cx - ax) / pw) ** 2 + ((cy - ay) / ph) ** 2


def decide(labels):
    """Verdict for ONE person from the set of PPE labels found on them.

    Returns (verdict, reason).
    """
    # FLOW: Step 3 - Apply safety-first decision hierarchy on one person's assigned PPE set.
    # WHY: Any explicit No-* detection overrides positive labels ("conflict -> NOT SAFE"),
    #      and partial detections return UNCERTAIN instead of guessing SAFE.
    labels = set(labels)
    if labels & UNSAFE_CLASSES:
        return "NOT SAFE", ", ".join(sorted(labels & UNSAFE_CLASSES))
    if {"Helmet", "Vest"} <= labels:
        return "SAFE", "Helmet + Vest"
    if labels & {"Helmet", "Vest"}:
        return "UNCERTAIN", "only " + ", ".join(sorted(labels)) + " seen"
    return "UNCERTAIN", "no PPE detected on this person"


def assign_ppe_indices(ppe_items, person_boxes, mode="region"):
    """Assign each PPE item to person indices.

    ppe_items: sequence where each element starts with (label, box, ...).
    person_boxes: list of (x1, y1, x2, y2) boxes.
    mode:
      - "region" (default): requires PPE centre inside the label's expected body region
        (head for Helmet/No-Helmet, torso for Vest/No-Vest) and assigns each PPE item
        to at most ONE best-matching person to resolve overlaps.
      - "center": legacy mode; assigns to every person whose full box contains PPE centre.

    Returns (indices_per_person, ignored_indices).
    """
    if mode not in {"region", "center"}:
        raise ValueError(f"Unsupported assignment mode: {mode!r}")

    indices_per_person = [[] for _ in person_boxes]
    ignored_indices = []

    # FLOW: Step 2 - Match every PPE detection to its owner person box (or mark ignored).
    for idx, item in enumerate(ppe_items):
        label, box = item[0], item[1]
        if mode == "center":
            # WHY: Legacy center mode allows one box inside overlapping people to hit both.
            matches = [p for p, pbox in enumerate(person_boxes) if center_inside(box, pbox)]
            if not matches:
                ignored_indices.append(idx)
            else:
                for p in matches:
                    indices_per_person[p].append(idx)
            continue

        candidates = []
        for p, pbox in enumerate(person_boxes):
            region_box, _ = body_region(pbox, label)
            if center_inside(box, region_box):
                candidates.append(p)

        if not candidates:
            ignored_indices.append(idx)
        else:
            # WHY: Tie-break overlapping people so one helmet/vest never counts for two workers.
            best_p = min(candidates, key=lambda p: _region_distance_sq(box, person_boxes[p], label))
            indices_per_person[best_p].append(idx)

    return indices_per_person, ignored_indices


def assign_ppe(ppe_items, person_boxes, mode="region"):
    """Assign each PPE box to person boxes and return (labels_per_person, ignored_count)."""
    indices_per_person, ignored_indices = assign_ppe_indices(ppe_items, person_boxes, mode=mode)
    labels_per_person = [{ppe_items[idx][0] for idx in idxs} for idxs in indices_per_person]
    return labels_per_person, len(ignored_indices)


def overall(verdicts):
    """One summary verdict for a whole image from the per-person verdicts."""
    if not verdicts:
        return "NO PERSON"
    if "NOT SAFE" in verdicts:
        return "NOT SAFE"
    if all(v == "SAFE" for v in verdicts):
        return "SAFE"
    return "UNCERTAIN"
