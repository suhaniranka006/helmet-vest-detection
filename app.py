# READ ORDER: Step 2 of 9 — Streamlit UI (Photo & Video tabs) | Next: tracking.py
# WHAT:  Streamlit web demo with Photo and Video PPE detection tabs and per-person bounding-box overlays.
# WHEN:  Runs interactively in the browser (`streamlit run app.py`) when users test images or site videos.
# WHY:   Provides a visual, zero-setup frontend for demonstrating model predictions, confidence sliders, and tracking.
# WHERE: Calls verdict.py, tracking.py, and meta_classifier.py using models in models/; next file -> tracking.py.
"""Helmet & Safety Vest Detection - Streamlit demo (image upload, per-person verdict).

Two models are used:
  1. YOLOv8n (COCO, pretrained)  -> finds every *person*
  2. YOLOv8n fine-tuned by us    -> finds Helmet / Vest / No-Helmet / No-Vest
Each PPE box is assigned to the person whose box contains the PPE box's centre.
"""
import os
import tempfile

import streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO

from tracking import process_video
from verdict import assign_ppe_indices, decide  # pure logic, unit tested in tests/

PPE_MODEL_PATH = "models/best_n.pt"   # our fine-tuned weights
PERSON_MODEL_PATH = "yolov8n.pt"      # COCO weights (auto-downloaded by ultralytics)
PERSON_CONF = 0.40
VERDICT_COLOR = {"SAFE": "green", "NOT SAFE": "red", "UNCERTAIN": "orange"}


# FLOW: Step 1 - Cache both YOLO detectors once per Streamlit server process.
# WHY: Loading PyTorch models takes ~1-2s; @st.cache_resource avoids reloading on every slider tweak.
@st.cache_resource            # models are loaded once, not on every click
def load_models():
    return YOLO(PPE_MODEL_PATH), YOLO(PERSON_MODEL_PATH)



st.set_page_config(page_title="Helmet & Vest Detection", layout="wide")
st.title("Helmet & Safety Vest Detection")
st.caption("YOLOv8n fine-tuned on a public Roboflow Universe dataset (CC BY 4.0). Demo project.")

conf = st.sidebar.slider("PPE confidence threshold", 0.05, 0.95, 0.25, 0.05,
                         help="Higher = fewer false alarms but more missed detections.")
st.sidebar.markdown(
    "**Rule (per person):** any *No-Helmet* / *No-Vest* = NOT SAFE. "
    "Helmet + Vest and no *No-* box = SAFE. Otherwise UNCERTAIN. "
    "PPE boxes outside expected body regions are ignored."
)

person_conf = st.sidebar.slider("Person confidence threshold", 0.05, 0.95, PERSON_CONF, 0.05)
imgsz = st.sidebar.selectbox("Inference image size", [640, 960, 1280], index=0,
                             help="Bigger = small / far-away people are caught more often, but slower.")
assign_mode = st.sidebar.selectbox(
    "PPE assignment rule",
    ["region", "center"],
    index=0,
    help="'region' matches helmets to head, vests to torso, and resolves overlaps. 'center' is the legacy rule.",
)

SAMPLE_DIR = "samples"   # free Pexels photos, so the demo works without uploading
samples = sorted(f for f in os.listdir(SAMPLE_DIR)) if os.path.isdir(SAMPLE_DIR) else []

tab_photo, tab_video = st.tabs(["Photo", "Video (Tracking)"])

with tab_photo:
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    sample = st.selectbox("...or pick a sample image", ["(none)"] + samples)

    if file is not None:
        source = file
    elif sample != "(none)":
        source = os.path.join(SAMPLE_DIR, sample)
    else:
        source = None
        st.info("Upload a photo of workers, or pick a sample, to see detections.")

    if source is not None:
        # FLOW: Step 2 - Run two-stage detection: (a) fine-tuned PPE model, (b) COCO person model (class 0).
        # WHY: Our Roboflow dataset has no 'person' class, so a separate COCO detector anchors verdicts per worker.
        ppe_model, person_model = load_models()
        image = Image.open(source).convert("RGB")

        ppe_res = ppe_model.predict(image, conf=conf, imgsz=imgsz, verbose=False)[0]
        person_res = person_model.predict(image, conf=person_conf, imgsz=imgsz, classes=[0], verbose=False)[0]

        ppe_items = [(ppe_model.names[int(c)], b.tolist(), float(s))
                     for c, b, s in zip(ppe_res.boxes.cls, ppe_res.boxes.xyxy, ppe_res.boxes.conf)]
        persons = [b.tolist() for b in person_res.boxes.xyxy]

        # FLOW: Step 3 - Assign PPE boxes to workers using body-region/overlap rules, then compute verdicts.
        indices_per_person, ignored_indices = assign_ppe_indices(ppe_items, persons, mode=assign_mode)

        draw_img = image.copy()
        draw = ImageDraw.Draw(draw_img)
        rows = []

        for i, (pbox, item_idxs) in enumerate(zip(persons, indices_per_person), start=1):
            mine = [ppe_items[idx] for idx in item_idxs]
            verdict, why = decide({n for n, _, _ in mine})
            color = VERDICT_COLOR[verdict]
            draw.rectangle(pbox, outline=color, width=4)
            draw.text((pbox[0] + 4, max(pbox[1] - 14, 0)), f"Person {i}: {verdict}", fill=color)
            for n, b, s in mine:
                draw.rectangle(b, outline="white", width=2)
                draw.text((b[0] + 2, b[1] + 2), f"{n} {s:.2f}", fill="white")
            rows.append({"Person": i, "Verdict": verdict, "Detail": why})

        left, right = st.columns(2)
        left.image(image, caption="Original", use_container_width=True)
        right.image(draw_img, caption="Detections (green=safe, red=not safe, orange=uncertain)",
                    use_container_width=True)

        ignored = len(ignored_indices)

        if not persons:
            st.info("No person detected, so no verdict. "
                    f"({len(ppe_items)} PPE-like box(es) were ignored.)")
        else:
            bad = sum(r["Verdict"] == "NOT SAFE" for r in rows)
            ok = sum(r["Verdict"] == "SAFE" for r in rows)
            if bad:
                st.error(f"**NOT SAFE**: {bad} of {len(rows)} person(s) missing PPE")
            elif ok == len(rows):
                st.success(f"**SAFE**: all {len(rows)} person(s) wearing Helmet + Vest")
            else:
                st.warning("**UNCERTAIN**: some people could not be fully checked")
            st.table(rows)
            if ignored:
                st.caption(f"{ignored} PPE box(es) were outside every expected region and ignored.")

with tab_video:
    st.write("Upload a short construction/factory video to track each person across frames with smoothed verdicts.")
    col1, col2 = st.columns(2)
    window_size = col1.slider("Smoothing window (frames)", 1, 15, 7)
    frame_stride = col2.slider("Process every Nth frame", 1, 5, 2)
    video_file = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])

    if video_file is not None and st.button("Run Video Tracking", type="primary"):
        ppe_model, person_model = load_models()
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = os.path.join(tmpdir, video_file.name)
            out_path = os.path.join(tmpdir, "tracked_output.mp4")
            with open(in_path, "wb") as f:
                f.write(video_file.read())
            with st.spinner("Tracking people and smoothing verdicts..."):
                _, summary, stats = process_video(
                    in_path, out_path, ppe_model, person_model,
                    ppe_conf=conf, person_conf=person_conf, imgsz=imgsz,
                    assign_mode=assign_mode, window_size=window_size,
                    frame_stride=frame_stride,
                )
            with open(out_path, "rb") as f:
                video_bytes = f.read()
        st.success(
            f"Processed {stats['frames_processed']} of {stats['frames_read']} frame(s); "
            f"tracked {stats['unique_tracks']} person ID(s)."
        )
        if summary:
            st.table(summary)
        st.video(video_bytes)
        st.download_button("Download Annotated Video", video_bytes, file_name="tracked_output.mp4", mime="video/mp4")
