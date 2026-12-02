# TEST FILE: Unit tests for Step 8 (`api.py`)
# WHAT:  FastAPI `TestClient` tests verifying `/health`, `/health/live`, `/health/ready`, `/detect`, upload limits, auth, rate limit, threadpool inference, and Pydantic schemas.
# WHEN:  Runs fast in `pytest` and GitHub Actions CI without needing GPU or `.pt` model downloads.
# WHY:   Tests REST validation, status codes (200/400/401/413/422/429/503), and JSON schema contracts reliably in CI.
# WHERE: Located in helmet-vest-detection/tests/; imports and tests ../api.py via monkeypatch.
"""Unit tests for the FastAPI /health and /detect endpoints."""
import io

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

import api

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def _reset_rate_limiter_and_auth(monkeypatch):
    api.rate_limiter.reset()
    monkeypatch.delenv("PPE_API_KEY", raising=False)


class _DummyBoxes:
    def __init__(self, cls_list, xyxy_list, conf_list):
        self.cls = np.array(cls_list, dtype=float)
        self.xyxy = np.array(xyxy_list, dtype=float)
        self.conf = np.array(conf_list, dtype=float)


class _DummyResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _DummyPPEModel:
    names = {0: "Helmet", 1: "No-Helmet", 2: "No-Vest", 3: "Vest"}

    def predict(self, *args, **kwargs):
        boxes = _DummyBoxes(
            [0, 3, 0],
            [[30, 10, 70, 45], [20, 60, 80, 130], [400, 400, 430, 430]],
            [0.95, 0.89, 0.51],
        )
        return [_DummyResult(boxes)]


class _DummyPersonModel:
    def predict(self, *args, **kwargs):
        boxes = _DummyBoxes([0], [[0, 0, 100, 200]], [0.92])
        return [_DummyResult(boxes)]


def _png_bytes(size=(200, 200)):
    buf = io.BytesIO()
    Image.new("RGB", size, color=(120, 120, 120)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_liveness_and_readiness_endpoints(monkeypatch):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json() == {"status": "alive"}

    monkeypatch.setattr(api, "PPE_MODEL_PATH", "/nonexistent/best_n.pt")
    not_ready = client.get("/health/ready")
    assert not_ready.status_code == 503

    monkeypatch.setattr(api.os.path, "exists", lambda p: True)
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"


def test_detect_endpoint_returns_structured_verdicts(monkeypatch):
    monkeypatch.setattr(api, "get_models", lambda: (_DummyPPEModel(), _DummyPersonModel()))

    resp = client.post(
        "/detect?assign_mode=region&imgsz=640",
        files={"file": ("worker.png", _png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall_verdict"] == "SAFE"
    assert len(data["people"]) == 1
    assert data["people"][0]["verdict"] == "SAFE"
    assert data["people"][0]["reason"] == "Helmet + Vest"
    assert len(data["people"][0]["ppe"]) == 2
    assert len(data["ignored_ppe"]) == 1
    assert data["settings"]["assign_mode"] == "region"


def test_detect_rejects_invalid_and_oversized_uploads(monkeypatch):
    assert client.post(
        "/detect", files={"file": ("bad.png", b"not-an-image", "image/png")}
    ).status_code == 400

    assert client.post(
        "/detect?imgsz=777", files={"file": ("worker.png", _png_bytes(), "image/png")}
    ).status_code == 422

    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 50)
    assert client.post(
        "/detect", files={"file": ("big.png", _png_bytes(), "image/png")}
    ).status_code == 413

    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10 * 1024 * 1024)
    monkeypatch.setattr(api, "MAX_IMAGE_SIDE", 100)
    monkeypatch.setattr(api, "MAX_IMAGE_PIXELS", 100 * 100)
    assert client.post(
        "/detect", files={"file": ("wide.png", _png_bytes((200, 50)), "image/png")}
    ).status_code == 400


def test_detect_enforces_api_key_when_configured(monkeypatch):
    monkeypatch.setenv("PPE_API_KEY", "secret-token")
    monkeypatch.setattr(api, "get_models", lambda: (_DummyPPEModel(), _DummyPersonModel()))

    missing = client.post("/detect", files={"file": ("w.png", _png_bytes(), "image/png")})
    assert missing.status_code == 401

    wrong = client.post(
        "/detect",
        headers={"X-API-Key": "wrong"},
        files={"file": ("w.png", _png_bytes(), "image/png")},
    )
    assert wrong.status_code == 401

    ok = client.post(
        "/detect",
        headers={"X-API-Key": "secret-token"},
        files={"file": ("w.png", _png_bytes(), "image/png")},
    )
    assert ok.status_code == 200


def test_detect_enforces_rate_limit(monkeypatch):
    monkeypatch.setattr(api, "get_models", lambda: (_DummyPPEModel(), _DummyPersonModel()))
    monkeypatch.setattr(api.rate_limiter, "max_requests", 2)

    assert client.post("/detect", files={"file": ("w.png", _png_bytes(), "image/png")}).status_code == 200
    assert client.post("/detect", files={"file": ("w.png", _png_bytes(), "image/png")}).status_code == 200
    limited = client.post("/detect", files={"file": ("w.png", _png_bytes(), "image/png")})
    assert limited.status_code == 429
    assert "Retry-After" in limited.headers
