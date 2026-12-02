# READ ORDER: Step 8 of 9 — Production FastAPI REST endpoints (/health/live, /health/ready, /detect) | Next: train_balanced.py
# WHAT:  Production FastAPI inference service with size/dimension guards, X-API-Key auth, rate limiting, thread-safe threadpool inference, and Pydantic response schemas.
# WHEN:  Runs continuously as an HTTP microservice (`uvicorn api:app` or inside Docker container).
# WHY:   Prevents event-loop blocking, OOM image bombs, API abuse, and concurrent model races while exposing typed OpenAPI `/docs`.
# WHERE: Calls verdict.py and meta_classifier.py, tested by tests/test_api.py, packaged in Dockerfile; next -> train_balanced.py.
"""FastAPI inference service for Helmet & Safety Vest Detection.

Run locally:
    uvicorn api:app --host 0.0.0.0 --port 8000
"""
import asyncio
from collections import defaultdict, deque
from functools import lru_cache
import hmac
import io
import os
import tempfile
import threading
import time
from typing import Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from meta_classifier import predict_unsafe_probability
from verdict import assign_ppe_indices, decide, overall

ROOT = os.path.dirname(os.path.abspath(__file__))
PPE_MODEL_PATH = os.path.join(ROOT, "models", "best_n.pt")
LOCAL_PERSON_PATH = os.path.join(ROOT, "yolov8n.pt")
META_MODEL_PATH = os.path.join(ROOT, "models", "meta_classifier.joblib")

ALLOWED_IMGSZ = {320, 480, 640, 960, 1280}
MAX_UPLOAD_BYTES = int(os.getenv("PPE_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_IMAGE_SIDE = int(os.getenv("PPE_MAX_IMAGE_SIDE", "4096"))
MAX_IMAGE_PIXELS = MAX_IMAGE_SIDE * MAX_IMAGE_SIDE

# Thread locks guard lazy model initialization and shared PyTorch inference across worker threads.
_MODEL_INIT_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()


# ---- Pydantic Response Schemas ----
class PPEBox(BaseModel):
    label: str
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    confidence: float


class PersonDetection(BaseModel):
    person_id: int
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    confidence: float
    verdict: Literal["SAFE", "NOT SAFE", "UNCERTAIN"]
    reason: str
    ppe: list[PPEBox]


class DetectSettings(BaseModel):
    ppe_conf: float
    person_conf: float
    imgsz: int
    assign_mode: Literal["region", "center"]


class DetectResponse(BaseModel):
    overall_verdict: Literal["SAFE", "NOT SAFE", "UNCERTAIN", "NO PERSON"]
    meta_unsafe_probability: float | None = None
    people: list[PersonDetection]
    ignored_ppe: list[PPEBox]
    inference_ms: float
    settings: DetectSettings


class LivenessResponse(BaseModel):
    status: Literal["alive"]


class ReadinessResponse(BaseModel):
    status: Literal["ready"]
    ppe_model_exists: bool
    meta_classifier_exists: bool


class HealthResponse(BaseModel):
    status: Literal["ok"]
    ppe_model_exists: bool
    meta_classifier_exists: bool


# ---- Rate Limiting & API Key Security ----
class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window HTTP rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits[client_key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter(
    max_requests=int(os.getenv("PPE_RATE_LIMIT_MAX", "60")),
    window_seconds=int(os.getenv("PPE_RATE_LIMIT_WINDOW_SEC", "60")),
)


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce X-API-Key authentication whenever PPE_API_KEY is configured in the environment."""
    expected = (os.getenv("PPE_API_KEY") or "").strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key.strip(), expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-API-Key header.",
        )


def enforce_rate_limit(request: Request) -> None:
    """Reject abusive bursts per client IP with HTTP 429 Too Many Requests."""
    client_ip = request.client.host if request.client else "unknown"
    if not rate_limiter.allow(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(rate_limiter.window_seconds)},
        )


app = FastAPI(
    title="Helmet & Safety Vest Detection API",
    version="1.1.0",
    description="YOLOv8 PPE + person detection with body-region verdict assignment and production safeguards.",
)


# WHY: @lru_cache + _MODEL_INIT_LOCK loads heavy YOLO/sklearn weights lazily and thread-safely
#      on the first request rather than at import time, keeping startup and unit tests instant.
@lru_cache(maxsize=1)
def _load_yolo_models():
    os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics"))
    from ultralytics import YOLO

    if not os.path.exists(PPE_MODEL_PATH):
        raise FileNotFoundError(f"PPE weights not found: {PPE_MODEL_PATH}")
    person_path = LOCAL_PERSON_PATH if os.path.exists(LOCAL_PERSON_PATH) else "yolov8n.pt"
    return YOLO(PPE_MODEL_PATH), YOLO(person_path)


def get_models():
    """Thread-safe accessor for cached YOLO detectors."""
    with _MODEL_INIT_LOCK:
        return _load_yolo_models()


@lru_cache(maxsize=1)
def _load_meta_classifier_cached():
    if not os.path.exists(META_MODEL_PATH):
        return None
    import joblib

    return joblib.load(META_MODEL_PATH)


def get_meta_classifier():
    """Thread-safe accessor for optional scikit-learn meta-classifier."""
    with _MODEL_INIT_LOCK:
        return _load_meta_classifier_cached()


# ---- Health Probes (Liveness vs Readiness) ----
@app.get("/health/live", response_model=LivenessResponse)
def health_live():
    """Liveness probe: returns 200 OK whenever the FastAPI process is alive."""
    return LivenessResponse(status="alive")


@app.get("/health/ready", response_model=ReadinessResponse)
def health_ready():
    """Readiness probe: returns 503 if required PPE weights are missing on disk."""
    ppe_exists = os.path.exists(PPE_MODEL_PATH)
    if not ppe_exists:
        raise HTTPException(status_code=503, detail="PPE model weights are missing.")
    return ReadinessResponse(
        status="ready",
        ppe_model_exists=ppe_exists,
        meta_classifier_exists=os.path.exists(META_MODEL_PATH),
    )


@app.get("/health", response_model=HealthResponse)
def health():
    """Backwards-compatible readiness summary endpoint."""
    return HealthResponse(
        status="ok",
        ppe_model_exists=os.path.exists(PPE_MODEL_PATH),
        meta_classifier_exists=os.path.exists(META_MODEL_PATH),
    )


# ---- Image Validation & Thread-Safe Inference ----
def _open_rgb_image(raw_bytes: bytes) -> Image.Image:
    """Validate upload size, image integrity, and dimensions before decoding to RGB."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                raise HTTPException(status_code=400, detail="Image has invalid dimensions.")
            if w > MAX_IMAGE_SIDE or h > MAX_IMAGE_SIDE or (w * h) > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Image dimensions ({w}x{h}) exceed {MAX_IMAGE_SIDE}x{MAX_IMAGE_SIDE} limit.",
                )
            return img.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc


def _run_sync_inference(
    image: Image.Image,
    ppe_conf: float,
    person_conf: float,
    imgsz: int,
    assign_mode: Literal["region", "center"],
) -> DetectResponse:
    """Execute blocking YOLO + meta-classifier inference under a thread lock inside a worker thread."""
    # FLOW: Acquire shared model references + _INFERENCE_LOCK so concurrent threadpool requests
    #       never race on shared PyTorch model state.
    try:
        ppe_model, person_model = get_models()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    t0 = time.perf_counter()
    with _INFERENCE_LOCK:
        ppe_res = ppe_model.predict(image, conf=ppe_conf, imgsz=imgsz, verbose=False)[0]
        per_res = person_model.predict(
            image, conf=person_conf, imgsz=imgsz, classes=[0], verbose=False
        )[0]
    inference_ms = round((time.perf_counter() - t0) * 1000, 1)

    ppe_items = [
        (ppe_model.names[int(c)], [round(v, 2) for v in b.tolist()], round(float(s), 4))
        for c, b, s in zip(ppe_res.boxes.cls, ppe_res.boxes.xyxy, ppe_res.boxes.conf)
    ]
    persons = [[round(v, 2) for v in b.tolist()] for b in per_res.boxes.xyxy]
    person_confs = [round(float(s), 4) for s in per_res.boxes.conf]

    indices_per_person, ignored_indices = assign_ppe_indices(ppe_items, persons, mode=assign_mode)

    people_out = []
    verdicts = []
    for idx, (pbox, pconf, item_idxs) in enumerate(
        zip(persons, person_confs, indices_per_person), start=1
    ):
        assigned = [ppe_items[i] for i in item_idxs]
        verdict, reason = decide({lbl for lbl, _, _ in assigned})
        verdicts.append(verdict)
        people_out.append(
            PersonDetection(
                person_id=idx,
                bbox=pbox,
                confidence=pconf,
                verdict=verdict,
                reason=reason,
                ppe=[PPEBox(label=lbl, bbox=box, confidence=conf) for lbl, box, conf in assigned],
            )
        )

    ignored_out = [
        PPEBox(label=ppe_items[i][0], bbox=ppe_items[i][1], confidence=ppe_items[i][2])
        for i in ignored_indices
    ]

    meta_artifact = get_meta_classifier()
    meta_prob = None
    if meta_artifact is not None:
        meta_prob = round(
            predict_unsafe_probability(
                meta_artifact, ppe_items, persons, person_confs, assign_mode=assign_mode
            ),
            4,
        )

    return DetectResponse(
        overall_verdict=overall(verdicts),
        meta_unsafe_probability=meta_prob,
        people=people_out,
        ignored_ppe=ignored_out,
        inference_ms=inference_ms,
        settings=DetectSettings(
            ppe_conf=ppe_conf,
            person_conf=person_conf,
            imgsz=imgsz,
            assign_mode=assign_mode,
        ),
    )


@app.post(
    "/detect",
    response_model=DetectResponse,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
async def detect(
    file: UploadFile = File(...),
    ppe_conf: float = Query(0.25, ge=0.05, le=0.95),
    person_conf: float = Query(0.40, ge=0.05, le=0.95),
    imgsz: int = Query(640),
    assign_mode: Literal["region", "center"] = Query("region"),
):
    """Detect people and PPE in an uploaded image without blocking the asyncio event loop."""
    if imgsz not in ALLOWED_IMGSZ:
        raise HTTPException(status_code=422, detail=f"imgsz must be one of {sorted(ALLOWED_IMGSZ)}")

    # FLOW: Step 1 - Stream upload bytes safely up to MAX_UPLOAD_BYTES + 1 to fail fast on oversized files.
    chunks = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
            )
        chunks.append(chunk)
    image = _open_rgb_image(b"".join(chunks))

    # FLOW: Step 2 - Offload CPU/GPU YOLO inference to a worker thread so ASGI event loop stays free.
    return await asyncio.to_thread(_run_sync_inference, image, ppe_conf, person_conf, imgsz, assign_mode)
