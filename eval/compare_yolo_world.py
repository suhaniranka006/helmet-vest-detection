# READ ORDER: Step 7 of 9 — Fine-tuned YOLOv8n vs zero-shot YOLO-World benchmark | Next: api.py
# WHAT:  Head-to-head benchmark comparing fine-tuned YOLOv8n against zero-shot open-vocabulary YOLO-World.
# WHEN:  Run offline as an ablation experiment to justify domain fine-tuning vs zero-shot foundation detectors.
# WHY:   Proves quantitatively why domain fine-tuning (`0.90` acc) beats prompt-only YOLO-World (`0.77` acc) on PPE.
# WHERE: Uses eval/metrics.py and verdict.py, outputs eval/yolo_world_comparison.md; next file -> api.py.
"""Compare fine-tuned YOLOv8n vs zero-shot YOLO-World on the hand-labelled ground truth.

Usage (from repo root):
    python eval/compare_yolo_world.py
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

from metrics import compute, fmt  # noqa: E402
from run_eval import load_truth  # noqa: E402
from verdict import assign_ppe, decide  # noqa: E402

# FLOW: Step 1 - Map natural-language open-vocabulary prompts for YOLO-World back to
#       our 4 canonical PPE class names so verdict logic and metrics stay identical.
WORLD_PROMPT_MAP = {
    "safety helmet": "Helmet",
    "person head without helmet": "No-Helmet",
    "high visibility safety vest": "Vest",
    "person torso without safety vest": "No-Vest",
}


def map_world_detections(raw_items, prompt_list, prompt_map=None):
    """Map YOLO-World class indices/names back to canonical PPE labels."""
    prompt_map = prompt_map or WORLD_PROMPT_MAP
    mapped = []
    for cls_idx, box in raw_items:
        idx = int(cls_idx)
        if not (0 <= idx < len(prompt_list)):
            continue
        prompt = prompt_list[idx]
        label = prompt_map.get(prompt)
        if label:
            mapped.append((label, box))
    return mapped


def evaluate_detector(truth, images_dir, ppe_model, person_model, imgsz=640,
                      ppe_conf=0.25, person_conf=0.40, assign_mode="region",
                      world_prompts=None):
    """Run one PPE detector + COCO person detector across all ground-truth images."""
    from PIL import Image

    pred = {}
    t0 = time.perf_counter()
    for name in truth:
        img = Image.open(os.path.join(images_dir, name)).convert("RGB")
        ppe = ppe_model.predict(img, conf=ppe_conf, imgsz=imgsz, verbose=False)[0]
        per = person_model.predict(img, conf=person_conf, imgsz=imgsz, classes=[0], verbose=False)[0]

        if world_prompts is not None:
            raw = [(int(c), b.tolist()) for c, b in zip(ppe.boxes.cls, ppe.boxes.xyxy)]
            items = map_world_detections(raw, world_prompts)
        else:
            items = [(ppe_model.names[int(c)], b.tolist())
                     for c, b in zip(ppe.boxes.cls, ppe.boxes.xyxy)]

        persons = [b.tolist() for b in per.boxes.xyxy]
        labels, _ = assign_ppe(items, persons, mode=assign_mode)
        pred[name] = [decide(lbls)[0] for lbls in labels]

    elapsed_ms = (time.perf_counter() - t0) * 1000 / max(len(truth), 1)
    metrics = compute(truth, pred)
    metrics["avg_ms_per_image"] = round(elapsed_ms, 1)
    return metrics


def format_comparison_markdown(finetuned_metrics, world_metrics, imgsz, assign_mode):
    """Render a side-by-side Markdown comparison table."""
    lines = [
        "# Fine-tuned YOLOv8n vs Zero-shot YOLO-World",
        "",
        f"Evaluated on {finetuned_metrics['images']} hand-labelled images "
        f"(imgsz={imgsz}, assign_mode={assign_mode}).",
        "",
        "| Metric | Fine-tuned YOLOv8n | Zero-shot YOLO-World |",
        "|---|---|---|",
    ]
    for key in finetuned_metrics:
        lines.append(
            f"| {key} | {fmt(finetuned_metrics[key])} | {fmt(world_metrics[key])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(ROOT, "eval", "ground_truth.csv"))
    ap.add_argument("--images", default=os.path.join(ROOT, "eval", "images"))
    ap.add_argument("--world_model", default="yolov8s-worldv2.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--ppe_conf", type=float, default=0.25)
    ap.add_argument("--world_conf", type=float, default=0.15)
    ap.add_argument("--person_conf", type=float, default=0.40)
    ap.add_argument("--assign_mode", choices=["region", "center"], default="region")
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "yolo_world_comparison.md"))
    args = ap.parse_args()

    from ultralytics import YOLO, YOLOWorld

    truth = load_truth(args.csv)
    person_model = YOLO("yolov8n.pt")
    finetuned = YOLO(os.path.join(ROOT, "models", "best_n.pt"))

    world = YOLOWorld(args.world_model)
    prompts = list(WORLD_PROMPT_MAP.keys())
    world.set_classes(prompts)

    # FLOW: Step 2 - Run both Fine-tuned YOLOv8n and Zero-shot YOLO-World through the exact
    #       same COCO person detector, assign_ppe, and metrics.compute() for an apples-to-apples comparison.
    # WHY: Proves quantitatively why domain fine-tuning beats zero-shot prompts (0.90 vs 0.77 acc;
    #      zero-shot false-flagged 9/11 clean images as unsafe).
    ft_metrics = evaluate_detector(
        truth, args.images, finetuned, person_model,
        imgsz=args.imgsz, ppe_conf=args.ppe_conf,
        person_conf=args.person_conf, assign_mode=args.assign_mode,
    )
    zw_metrics = evaluate_detector(
        truth, args.images, world, person_model,
        imgsz=args.imgsz, ppe_conf=args.world_conf,
        person_conf=args.person_conf, assign_mode=args.assign_mode,
        world_prompts=prompts,
    )

    md = format_comparison_markdown(ft_metrics, zw_metrics, args.imgsz, args.assign_mode)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print("written", args.out)


if __name__ == "__main__":
    main()
