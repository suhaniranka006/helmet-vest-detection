# Helmet & Safety Vest Detection (YOLOv8 + Streamlit)

A small computer-vision project: detect **helmets and safety vests** on construction / factory images and give a **Safe / Not safe verdict per person**.

Built end to end as a learning project: dataset selection, fine-tuning on free Colab GPU, evaluation on a held-out test set, error analysis on my own images, and a Streamlit demo.

**Live demo:** https://huggingface.co/spaces/suhani006/helmet-vest-detection (Hugging Face Space; the first load can take a few seconds). The Space downloads the model and sample photos from this repository on start-up.

**Docker Hub image:** https://hub.docker.com/r/suhanijainn006/helmet-vest-detection (`docker pull suhanijainn006/helmet-vest-detection:latest`)

> Only public data and open-source models are used. No company data or code.

## Problem
Workers on construction and industrial sites must wear a helmet and a high-visibility vest. Checking this by eye on camera footage does not scale. The goal: take an image, find each person, and say whether that person is wearing both.

## Approach
1. **Detector (fine-tuned):** YOLOv8n, starting from COCO weights, fine-tuned for 4 classes: `Helmet`, `No-Helmet`, `Vest`, `No-Vest`.
2. **Person detector (pretrained):** plain YOLOv8n (COCO) finds every *person*.
3. **Rule per person:** each PPE box is given to the person whose box contains the PPE box centre.
   - any `No-Helmet` / `No-Vest` -> **NOT SAFE**
   - `Helmet` and `Vest`, no `No-*` -> **SAFE**
   - anything else -> **UNCERTAIN** (the app says "not sure" instead of guessing)
4. **Streamlit app** with sliders for confidence and inference image size.

## Dataset
- Roboflow Universe, project **vest** by **OAKDev** (CC BY 4.0): https://universe.roboflow.com/oakdev/vest-pbrbu
- 1,359 images, 4 classes, exported in YOLOv8 format.
- Split: **959 train / 268 validation / 132 test** (about 70 / 20 / 10). 1 corrupt training image was skipped automatically.

## Training
| Setting | Value |
|---|---|
| Model | YOLOv8n (3.1M parameters), pretrained COCO weights |
| Epochs | 50 max, early stopping with patience 10 |
| Image size / batch | 640 / 16 |
| Hardware | Free Colab Tesla T4, about 13 minutes |
| Result | Early-stopped; best epoch 39 |

## Results (held-out test set, 132 images)
| Model | mAP50 | mAP50-95 | Precision | Recall | Inference |
|---|---|---|---|---|---|
| **YOLOv8n** (used in demo) | 0.718 | 0.405 | 0.74 | 0.69 | 5.8 ms |
| YOLOv8s | 0.725 | 0.397 | 0.82 | 0.67 | 10.0 ms |

Per class, YOLOv8n on the test set:

| Class | Precision | Recall | mAP50 |
|---|---|---|---|
| Helmet | 0.92 | 0.92 | 0.95 |
| No-Helmet | 0.71 | 0.81 | 0.77 |
| Vest | 0.89 | 0.62 | 0.76 |
| No-Vest | 0.45 | 0.43 | 0.40 |

Validation mAP50 was 0.79, higher than test (0.72), because the best epoch was chosen on the validation set. **The test numbers are the honest ones.** The test set is small (No-Vest has only 56 instances), so differences of a few points are within noise.

**Model size comparison:** YOLOv8s (3.5x more parameters) did not improve overall accuracy, so the limit is the **amount and variety of data**, not model capacity. I kept YOLOv8n because it is smaller, about twice as fast and equally accurate.

## Own test: 16 free stock photos (qualitative, not a benchmark)
I ran the full pipeline on 16 Pexels photos (in `samples/`) at two settings.

| | 640 px, person conf 0.40 | 1280 px, person conf 0.20 |
|---|---|---|
| People found | 26 | **42** |
| Images with nobody found | 4 | 3 |

A bigger inference size catches many more small / far-away people. I then looked at 6 result images by eye (12 people I could judge): **9 of 12 verdicts were right**. This is a tiny, hand-picked sample and should not be read as an accuracy figure.

| Example | What happened |
|---|---|
| ![](docs/safe_5_workers.jpg) | 5 of 5 workers with helmet + vest: all SAFE. |
| ![](docs/far_640_nothing_found.jpg) ![](docs/far_1280_partial.jpg) | Workers far away behind railings: nothing found at 640, 2 of 4 found at 1280. |

## Ground-truth evaluation of the final verdicts (39 hand-labelled photos)
Box metrics (mAP) do not say how good the final Safe / Not-safe answer is, so I labelled 39 stock photos by hand and compared. Labels are **counts per image** (how many people are fully equipped / not equipped / unsure), following `eval/LABELING_RULES.md` (hi-vis clothing counts as a vest, a cap is not a helmet). One crowd photo that could not be counted was removed. Run it with `python eval/run_eval.py`.

| Metric | 640 px, person conf 0.40 | 1280 px, person conf 0.20 |
|---|---|---|
| People found (recall, count-based) | 0.84 | 0.98 |
| Extra people predicted (predicted total vs 103 labelled) | 7 (94 predicted) | 31 (132 predicted) |
| "Image contains an unsafe person": precision | 0.92 | 0.85 |
| Same, recall | 0.92 (22 of 24) | 0.92 |
| Image-level accuracy | 0.90 | 0.85 |
| False SAFE (SAFE said, not truly equipped) | 0 of 14 SAFE | 2 of 14 SAFE |
| Fully safe photos wrongly flagged NOT SAFE | 2 of 11 | 4 of 11 |

How to read this honestly:
- Only **39 images**; 22 of 24 has a wide 95% interval (about 0.74 to 0.98). Treat 0.92 as "around 0.9, not certain".
- The set is skewed: 24 of 39 photos contain an unsafe person. A system that always answers NOT SAFE would score 1.0 recall but only about 0.62 precision and accuracy.
- Ground truth is a **count**, not one box per person, so a NOT SAFE for the wrong person still counts as a hit. The numbers are somewhat optimistic.
- 16 of these photos are the ones I used earlier while choosing the settings (1280 px, person confidence 0.20), so the real performance on unseen photos is probably a bit lower.
- Part of the "extra people" count may be small background people I did not label.
- The app is cautious: it said SAFE for only 14 people, while 42 people were truly fully equipped. It is weak at confirming safety and often answers UNCERTAIN.
- Trade-off: 1280 px finds more people (0.84 to 0.98) but adds false alarms and 2 false SAFE verdicts, so 640 px is the default.

## Limitations (what fails, and why)
- **Colour looks like a vest.** A worker with an orange hood and no vest was marked SAFE (`docs/error_orange_hood_as_vest.jpg`). A bright logo with no person was first detected as "Vest" (fixed by requiring a person box).
- **Overlapping people.** Two workers standing next to each other, both fully equipped: one was marked NOT SAFE (`docs/error_false_not_safe.jpg`). Assigning PPE by box centre is a simple rule and can mix up neighbours.
- **Small / far / hidden people.** Misses are common behind railings or when the person is a few dozen pixels tall. Higher inference size helps but is slower.
- **Low light.** In a dark stairwell, a worker with helmet and vest was marked NOT SAFE (`docs/lowlight_mixed.jpg`).
- **Verdicts change with settings.** The same person can flip between SAFE and NOT SAFE when the image size changes (for example `8961260.jpg` and `33914927.jpg`). This is not reliable enough for real safety use.
- **False people.** At person confidence 0.20 a fan was detected as a person (`docs/factory_context_fan_false_person.jpg`).
- **Context.** The rule assumes helmet + vest everywhere. In a textile factory, workers without helmets are marked NOT SAFE although helmets may not be required there.
- **No-Vest is the weakest class** (test mAP50 0.40). The dataset is small (1,359 images from 2023) and a missing vest is an *absence*, which is harder to learn.

## Possible next steps & recent upgrades
Implemented upgrades in this repo:
- **Body-region PPE assignment (`verdict.py`):** Matches `Helmet` / `No-Helmet` to the person's head region (`0–45%` height) and `Vest` / `No-Vest` to the torso region (`18–85%`), and resolves overlapping people by picking the single closest matching person (`mode="region"` default; legacy `"center"` kept for comparison). On the 39-image ground truth at 1280 px, false SAFE verdicts dropped from 2 to **1**.
- **Zero-shot comparison (`eval/compare_yolo_world.py`):** Compared fine-tuned `YOLOv8n` against zero-shot `YOLO-World` (`yolov8s-worldv2.pt`) on the 39 ground-truth images (`imgsz=640`, `assign_mode=region`):
  - Fine-tuned `YOLOv8n`: image accuracy **0.90**, unsafe precision **0.92**, **14** confirmed SAFE (`0` false SAFE), **2/11** clean images falsely flagged, **95.9 ms/img** CPU.
  - Zero-shot `YOLO-World`: image accuracy **0.77**, unsafe precision **0.73**, **0** confirmed SAFE, **9/11** clean images falsely flagged, **140.7 ms/img** CPU.
- **Scikit-learn meta-classifier (`meta_classifier.py`):** `StandardScaler` + `LogisticRegression(class_weight="balanced")` trained on 15 per-image detection/confidence features. 5-fold stratified out-of-fold CV on the 39 ground-truth images (`eval/meta_classifier_results.md`): **ROC-AUC 0.958**, **F1 0.857**, **recall 0.875**, **precision 0.840**, **accuracy 0.821**.
- **Class-balanced training (`train_balanced.py`):** Oversamples images containing minority `No-Vest` annotations and applies copy-paste, mosaic, mixup, and HSV augmentations (ready for Colab/GPU retraining on the Roboflow dataset).
- **Video & webcam tracking (`tracking.py` + Streamlit Video tab):** Ultralytics `ByteTrack` person tracking with a safety-first sliding-window verdict smoother (`TrackVerdictSmoother`).
- **FastAPI REST API & Docker (`api.py`, `Dockerfile`):** `GET /health/live`, `GET /health/ready`, `GET /health`, and `POST /detect` with Pydantic response schemas, upload size/dimension guards (`HTTP 413`/`400`), optional `X-API-Key` auth (`HTTP 401`), sliding-window rate limiting (`HTTP 429`), thread-safe locking, and non-blocking `asyncio.to_thread` inference. Published on Docker Hub at [`suhanijainn006/helmet-vest-detection`](https://hub.docker.com/r/suhanijainn006/helmet-vest-detection).

Still open for future data work:
- More and more varied training data (night, far cameras, different helmet types) and retraining `best_n.pt` on Colab GPU with `train_balanced.py`.

## Run the demo, API, and Docker
```bash
pip install -r requirements.txt

# 1. Streamlit UI (Photo + Video Tracking tabs)
streamlit run app.py

# 2. FastAPI REST server (/health/live, /health/ready, /health, /detect)
uvicorn api:app --host 0.0.0.0 --port 8000

# 3. Docker Hub (pre-built CPU image, ~806 MB — override CMD for Streamlit on port 8501)
docker pull suhanijainn006/helmet-vest-detection:latest
docker run -p 8000:8000 suhanijainn006/helmet-vest-detection:latest

# Or build locally from Dockerfile
docker build -t helmet-vest-detection .
docker run -p 8000:8000 helmet-vest-detection
```
The first run downloads the COCO `yolov8n.pt` person model automatically. Use the Streamlit sidebar to pick an inference size (640 / 960 / 1280), PPE assignment rule (`region` / `center`), and confidence thresholds.

## Reproduce the training & evaluations
[`notebooks/helmet_vest_workflow.ipynb`](notebooks/helmet_vest_workflow.ipynb) runs training and evaluation on a free Colab T4 GPU (Roboflow API key in Colab Secrets). Locally you can also run:
- `python eval/run_eval.py` -> writes `eval/results.md`
- `python eval/compare_yolo_world.py` -> writes `eval/yolo_world_comparison.md`
- `python meta_classifier.py` -> trains & saves `models/meta_classifier.joblib` and `eval/meta_classifier_results.md`
- `python train_balanced.py --data path/to/data.yaml` -> `No-Vest` oversampled training

## Tests
`tests/` holds **77 pytest test cases** run on every push through GitHub Actions:
- `tests/test_verdict.py`: verdict logic, exhaustive 16-combination safety check, body-region assignment, and overlap tie-breaking.
- `tests/test_metrics.py`: ground-truth count-based evaluation maths.
- `tests/test_meta_classifier.py`: feature extraction and `LogisticRegression` / `RandomForest` CV pipeline.
- `tests/test_tracking.py`: `TrackVerdictSmoother` sliding-window logic and synthetic OpenCV video round-trip.
- `tests/test_api.py`: FastAPI `/health` and `/detect` endpoints (`TestClient` with mocked models).
- `tests/test_train_balanced.py`: YOLO label counting, minority oversampling manifest, and YOLO-World prompt mapping.
```bash
pip install -r requirements-dev.txt
python -m pytest -v
```
The unit tests check the *logic, API, tracking, and pipelines* with lightweight/mocked inputs; model quality is measured by the evaluation scripts above.

## CI/CD Pipeline (`.github/workflows/tests.yml`)
1. **CI (`unit-tests`):** Runs all **77 pytest unit/API tests** on every push and pull request to `main`.
2. **CD (`docker-cd`):** On every green push to `main`, builds the Docker image, starts the container and probes `/health/live` + `/health/ready`, and pushes `:latest` + `:<commit-sha>` to Docker Hub (`suhanijainn006/helmet-vest-detection`) when `DOCKERHUB_USERNAME` & `DOCKERHUB_TOKEN` repository secrets are set.
3. **HF Spaces Sync:** The Hugging Face Space fetches `verdict.py`, `models/best_n.pt`, and `samples/` directly from `main`.

## Repo layout
```
app.py              Streamlit demo (Photo + Video Tracking tabs)
api.py              FastAPI REST service (/health, /detect)
verdict.py          Safe / Not-safe + body-region assignment logic (unit tested)
tracking.py         Video / webcam tracking + sliding-window verdict smoother
meta_classifier.py  Scikit-learn image-level safety meta-classifier
train_balanced.py   Class-balanced oversampling + augmentation training script
Dockerfile          Container build for FastAPI / Streamlit
notebooks/          Colab training & evaluation workflow
space/              Gradio version of the demo used on Hugging Face Spaces
eval/               Hand-labelled ground truth, YOLO-World comparison, and eval reports
tests/              Unit tests (run in CI)
.github/workflows/  CI configuration
models/             Fine-tuned YOLOv8n weights + saved meta-classifier
samples/            16 free Pexels photos for the demo
docs/               Result screenshots used in this README
requirements.txt
```

## Credits
- Dataset: "vest" by OAKDev, Roboflow Universe, CC BY 4.0.
- Sample photos: Pexels (free to use under the Pexels License).
- Model: Ultralytics YOLOv8 (AGPL-3.0).
