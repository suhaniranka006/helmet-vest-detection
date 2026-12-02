# READ ORDER: Step 9 of 9 — No-Vest oversampling & augmentation training script | End of helmet-vest-detection
# WHAT:  Class-balanced YOLOv8 training helper that oversamples minority `No-Vest` images before fine-tuning.
# WHEN:  Run offline on GPU (e.g., Colab T4) during dataset preparation and model retraining.
# WHY:   Baseline `No-Vest` scored lowest (`0.40 mAP50`) due to class imbalance; oversampling boosts minority detection.
# WHERE: Standalone offline training script; helpers verified in tests/test_train_balanced.py; end of project flow.
"""Train YOLOv8 with class-balanced oversampling and stronger augmentations for No-Vest.

The baseline YOLOv8n model scored 0.40 mAP50 on `No-Vest` (the rarest/hardest class).
This script builds an oversampled train manifest for images containing the minority
class and applies copy-paste + mosaic + mixup + HSV augmentations.

Usage:
    python train_balanced.py --data path/to/data.yaml --target_class No-Vest --oversample_factor 3
"""
import argparse
import os
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dotenv(env_path: Path = Path(__file__).resolve().parent / ".env") -> None:
    """Load key=value pairs from local .env without overriding existing environment variables."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def parse_yolo_label_file(label_path):
    """Return integer class IDs present in one YOLO format label .txt file."""
    class_ids = []
    text = Path(label_path).read_text(encoding="utf-8")
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        class_ids.append(int(float(parts[0])))
    return class_ids


def compute_class_counts(labels_dir, class_names):
    """Count per-class bounding boxes and images across a YOLO labels directory."""
    counts = {name: {"instances": 0, "images": 0} for name in class_names}
    for label_file in sorted(Path(labels_dir).glob("*.txt")):
        ids = parse_yolo_label_file(label_file)
        for cid in ids:
            if 0 <= cid < len(class_names):
                counts[class_names[cid]]["instances"] += 1
        for cid in set(ids):
            if 0 <= cid < len(class_names):
                counts[class_names[cid]]["images"] += 1
    return counts


def build_balanced_manifest(images_dir, labels_dir, target_class_ids, oversample_factor=3):
    """Return image paths with minority-class images repeated `oversample_factor` times."""
    # WHY: Because No-Vest was the weakest class (0.40 mAP50, only 56 test instances),
    #      repeating images containing No-Vest in a text manifest oversamples them during
    #      training without duplicating image files on disk.
    if oversample_factor < 1:
        raise ValueError("oversample_factor must be >= 1")

    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    target_set = set(target_class_ids)

    manifest = []
    original_count = 0
    repeated_images = 0

    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        original_count += 1
        label_path = labels_dir / f"{img_path.stem}.txt"
        ids = set(parse_yolo_label_file(label_path)) if label_path.exists() else set()

        repeats = oversample_factor if (ids & target_set) else 1
        if repeats > 1:
            repeated_images += 1
        manifest.extend([str(img_path.resolve())] * repeats)

    stats = {
        "original_images": original_count,
        "repeated_images": repeated_images,
        "balanced_images": len(manifest),
    }
    return manifest, stats


def resolve_split_dirs(data_cfg, yaml_dir, split_key):
    """Resolve images/labels directories from a Roboflow/YOLO data.yaml entry."""
    raw = data_cfg.get(split_key)
    if not raw:
        return None, None
    img_dir = (yaml_dir / raw).resolve()
    if img_dir.name == "images":
        lbl_dir = img_dir.parent / "labels"
    else:
        lbl_dir = img_dir / "labels"
        if (img_dir / "images").is_dir():
            img_dir = img_dir / "images"
    return img_dir, lbl_dir


def write_balanced_data_yaml(data_yaml_path, out_yaml_path, manifest_path):
    """Write a copy of data.yaml whose `train` points to the balanced manifest file."""
    import yaml

    data_yaml_path = Path(data_yaml_path).resolve()
    cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    cfg["train"] = str(Path(manifest_path).resolve())
    for key in ("val", "test"):
        if key in cfg and cfg[key]:
            cfg[key] = str((data_yaml_path.parent / cfg[key]).resolve())
    Path(out_yaml_path).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


def main():
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="Path to Roboflow/YOLOv8 data.yaml")
    ap.add_argument("--roboflow_workspace", default="suhanis-workspace-0lb1u")
    ap.add_argument("--roboflow_project", default="vest-pbrbu-thbgy")
    ap.add_argument("--roboflow_version", type=int, default=1)
    ap.add_argument("--target_class", default="No-Vest", help="Minority class name to oversample")
    ap.add_argument("--oversample_factor", type=int, default=3)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="helmet_vest_balanced")
    args = ap.parse_args()

    import yaml
    from ultralytics import YOLO

    # FLOW: Step 1 - Locate or download Roboflow dataset (reading ROBOFLOW_API_KEY from .env).
    if args.data is None:
        api_key = os.environ.get("ROBOFLOW_API_KEY")
        if not api_key:
            raise ValueError("Provide --data or set ROBOFLOW_API_KEY in .env/environment.")
        from roboflow import Roboflow

        rf = Roboflow(api_key=api_key)
        ds = (
            rf.workspace(args.roboflow_workspace)
            .project(args.roboflow_project)
            .version(args.roboflow_version)
            .download("yolov8")
        )
        data_yaml = (Path(ds.location) / "data.yaml").resolve()
    else:
        data_yaml = Path(args.data).resolve()
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        class_names = [names[i] for i in sorted(names)]
    else:
        class_names = list(names)

    if args.target_class not in class_names:
        raise ValueError(f"{args.target_class!r} not in dataset classes: {class_names}")
    target_id = class_names.index(args.target_class)

    # FLOW: Step 2 - Measure class imbalance, write oversampled train_balanced.txt, and point data_balanced.yaml to it.
    train_imgs, train_lbls = resolve_split_dirs(cfg, data_yaml.parent, "train")
    before = compute_class_counts(train_lbls, class_names)
    print("Before balancing:", before)

    manifest, stats = build_balanced_manifest(
        train_imgs, train_lbls, [target_id], oversample_factor=args.oversample_factor
    )
    manifest_path = data_yaml.parent / "train_balanced.txt"
    manifest_path.write_text("\n".join(manifest) + "\n", encoding="utf-8")

    balanced_yaml = data_yaml.parent / "data_balanced.yaml"
    write_balanced_data_yaml(data_yaml, balanced_yaml, manifest_path)
    print("Balanced manifest stats:", stats)

    # FLOW: Step 3 - Train YOLOv8 with copy-paste + mosaic + mixup + HSV augmentations, then evaluate on test split.
    model = YOLO(args.model)
    model.train(
        data=str(balanced_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        # Stronger augmentations to improve minority-class robustness
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.25,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        project=args.project,
        name=args.name,
    )

    if "test" in cfg:
        best = YOLO(Path(args.project) / args.name / "weights" / "best.pt")
        best.val(data=str(balanced_yaml), split="test", project=args.project, name=f"{args.name}_test")


if __name__ == "__main__":
    main()
