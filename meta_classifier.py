# READ ORDER: Step 4 of 9 — Scikit-learn image-level safety meta-classifier | Next: eval/metrics.py
# WHAT:  Scikit-learn LogisticRegression image-level risk meta-classifier trained on 15 detection summary features.
# WHEN:  Trained offline via cross-validation (`StratifiedKFold`) and called optionally at inference time to score image risk.
# WHY:   Adds a calibrated classical-ML confidence/risk signal (`ROC-AUC 0.958`) on top of raw object detections.
# WHERE: Reads verdicts from verdict.py; loaded by app.py and api.py, verified in tests/test_meta_classifier.py; next -> eval/metrics.py.
"""Scikit-learn meta-classifier on top of YOLO PPE + person detections.

Extracts interpretable per-image features (person counts, verdict counts, PPE counts,
and confidence statistics) and trains a calibrated LogisticRegression / RandomForest
classifier with StratifiedKFold out-of-fold evaluation against eval/ground_truth.csv.

Usage (from repo root):
    python meta_classifier.py --csv eval/ground_truth.csv --images eval/images
"""
import argparse
import os
import sys

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from verdict import assign_ppe, decide

PPE_CLASSES = ("Helmet", "No-Helmet", "Vest", "No-Vest")

FEATURE_NAMES = [
    "n_people",
    "n_safe",
    "n_unsafe",
    "n_uncertain",
    "ignored_ratio",
    "mean_person_conf",
    "min_person_conf",
    "count_Helmet",
    "count_No-Helmet",
    "count_Vest",
    "count_No-Vest",
    "max_conf_Helmet",
    "max_conf_No-Helmet",
    "max_conf_Vest",
    "max_conf_No-Vest",
]


def extract_image_features(ppe_items, person_boxes, person_confs=None, assign_mode="region"):
    """Convert raw YOLO detections for one image into a fixed-length numeric feature vector.

    ppe_items: list of (label, box, conf)
    person_boxes: list of (x1, y1, x2, y2)
    person_confs: optional list of float confidences aligned with person_boxes
    """
    # FLOW: Step 1 - Run rule-based PPE assignment so the meta-classifier sees both
    #       person-level verdict counts and raw detector confidence signals.
    labels_per_person, ignored_count = assign_ppe(
        [(lbl, box) for lbl, box, *_ in ppe_items],
        person_boxes,
        mode=assign_mode,
    )
    verdicts = [decide(lbls)[0] for lbls in labels_per_person]

    n_people = len(person_boxes)
    n_safe = verdicts.count("SAFE")
    n_unsafe = verdicts.count("NOT SAFE")
    n_uncertain = verdicts.count("UNCERTAIN")
    total_ppe = len(ppe_items)
    # WHY: High ignored_ratio signals noisy background PPE detections outside worker boxes.
    ignored_ratio = ignored_count / total_ppe if total_ppe else 0.0

    if person_confs:
        mean_person_conf = float(np.mean(person_confs))
        min_person_conf = float(np.min(person_confs))
    else:
        mean_person_conf = 0.0
        min_person_conf = 0.0

    counts = {cls: 0 for cls in PPE_CLASSES}
    max_confs = {cls: 0.0 for cls in PPE_CLASSES}
    for item in ppe_items:
        lbl = item[0]
        conf = float(item[2]) if len(item) > 2 else 1.0
        if lbl in counts:
            counts[lbl] += 1
            if conf > max_confs[lbl]:
                max_confs[lbl] = conf

    return np.array(
        [
            float(n_people),
            float(n_safe),
            float(n_unsafe),
            float(n_uncertain),
            float(ignored_ratio),
            mean_person_conf,
            min_person_conf,
            float(counts["Helmet"]),
            float(counts["No-Helmet"]),
            float(counts["Vest"]),
            float(counts["No-Vest"]),
            max_confs["Helmet"],
            max_confs["No-Helmet"],
            max_confs["Vest"],
            max_confs["No-Vest"],
        ],
        dtype=np.float32,
    )


def build_pipeline(model_type="logreg"):
    """Build a scikit-learn classification pipeline."""
    # WHY: StandardScaler is required for LogisticRegression because count features (0-10)
    #      and confidence features (0-1) sit on different scales; class_weight="balanced"
    #      handles the 24-unsafe vs 15-safe class skew in ground_truth.csv.
    if model_type == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ])
    if model_type == "rf":
        return Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=4, class_weight="balanced", random_state=42
            )),
        ])
    raise ValueError(f"Unsupported model_type: {model_type!r}")


def train_and_evaluate(X, y, model_type="logreg", n_splits=5):
    """Run StratifiedKFold out-of-fold evaluation, then fit on full dataset."""
    # FLOW: Step 2 - Evaluate honestly with out-of-fold CV (zero leakage on 39 images),
    #       then fit the final artifact on 100% of data for inference.
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=int)

    min_class = int(min(np.sum(y == 0), np.sum(y == 1)))
    folds = min(n_splits, min_class)
    if folds < 2:
        raise ValueError("Need at least 2 samples per class for cross-validation.")

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    base_pipe = build_pipeline(model_type=model_type)
    oof_probs = cross_val_predict(base_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_preds = (oof_probs >= 0.5).astype(int)

    cv_metrics = {
        "samples": int(len(y)),
        "positive_unsafe": int(np.sum(y == 1)),
        "cv_folds": int(folds),
        "accuracy": float(accuracy_score(y, oof_preds)),
        "precision": float(precision_score(y, oof_preds, zero_division=0)),
        "recall": float(recall_score(y, oof_preds, zero_division=0)),
        "f1": float(f1_score(y, oof_preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, oof_probs)),
    }

    final_pipe = build_pipeline(model_type=model_type)
    final_pipe.fit(X, y)
    return final_pipe, cv_metrics


def predict_unsafe_probability(artifact, ppe_items, person_boxes, person_confs=None, assign_mode="region"):
    """Predict probability that an image contains an unsafe worker."""
    feats = extract_image_features(ppe_items, person_boxes, person_confs, assign_mode=assign_mode)
    pipe = artifact["pipeline"] if isinstance(artifact, dict) else artifact
    return float(pipe.predict_proba(feats.reshape(1, -1))[0, 1])


def extract_dataset_from_images(csv_path, images_dir, ppe_weights, person_weights="yolov8n.pt",
                                imgsz=640, ppe_conf=0.25, person_conf=0.40, assign_mode="region"):
    """Run YOLO detectors on labelled images and return (X, y, image_names)."""
    import tempfile

    os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics"))
    from PIL import Image
    from ultralytics import YOLO

    root = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(root, "eval"))
    from run_eval import load_truth  # noqa: E402

    truth = load_truth(csv_path)
    ppe_model = YOLO(ppe_weights)
    person_model = YOLO(person_weights)

    X_rows, y_rows, names = [], [], []
    for name in sorted(truth):
        img = Image.open(os.path.join(images_dir, name)).convert("RGB")
        ppe = ppe_model.predict(img, conf=ppe_conf, imgsz=imgsz, verbose=False)[0]
        per = person_model.predict(img, conf=person_conf, imgsz=imgsz, classes=[0], verbose=False)[0]

        items = [
            (ppe_model.names[int(c)], b.tolist(), float(s))
            for c, b, s in zip(ppe.boxes.cls, ppe.boxes.xyxy, ppe.boxes.conf)
        ]
        persons = [b.tolist() for b in per.boxes.xyxy]
        p_confs = [float(s) for s in per.boxes.conf]

        X_rows.append(extract_image_features(items, persons, p_confs, assign_mode=assign_mode))
        y_rows.append(1 if truth[name]["ne"] > 0 else 0)
        names.append(name)

    return np.vstack(X_rows), np.array(y_rows, dtype=int), names


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(root, "eval", "ground_truth.csv"))
    ap.add_argument("--images", default=os.path.join(root, "eval", "images"))
    ap.add_argument("--ppe_weights", default=os.path.join(root, "models", "best_n.pt"))
    ap.add_argument("--person_weights", default=os.path.join(root, "yolov8n.pt"))
    ap.add_argument("--model_type", choices=["logreg", "rf"], default="logreg")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--assign_mode", choices=["region", "center"], default="region")
    ap.add_argument("--out_model", default=os.path.join(root, "models", "meta_classifier.joblib"))
    ap.add_argument("--out_report", default=os.path.join(root, "eval", "meta_classifier_results.md"))
    args = ap.parse_args()

    person_weights = args.person_weights if os.path.exists(args.person_weights) else "yolov8n.pt"
    X, y, _ = extract_dataset_from_images(
        args.csv, args.images, args.ppe_weights, person_weights=person_weights,
        imgsz=args.imgsz, assign_mode=args.assign_mode,
    )
    pipeline, metrics = train_and_evaluate(X, y, model_type=args.model_type)

    artifact = {
        "pipeline": pipeline,
        "model_type": args.model_type,
        "feature_names": FEATURE_NAMES,
        "cv_metrics": metrics,
        "assign_mode": args.assign_mode,
    }
    joblib.dump(artifact, args.out_model)

    lines = [
        "# Scikit-learn Meta-Classifier (Stratified K-Fold CV)",
        "",
        f"Model: `{args.model_type}` | Features: {len(FEATURE_NAMES)} | assign_mode: `{args.assign_mode}`",
        "",
        "| Metric | Out-of-Fold CV Value |",
        "|---|---|",
    ]
    for k, v in metrics.items():
        val = f"{v:.3f}" if isinstance(v, float) else str(v)
        lines.append(f"| {k} | {val} |")
    lines.append("")
    report = "\n".join(lines)

    with open(args.out_report, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print("Saved model:", args.out_model)


if __name__ == "__main__":
    main()
