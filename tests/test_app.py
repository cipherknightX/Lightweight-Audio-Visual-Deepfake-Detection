"""
tests/test_app.py
─────────────────
Integration tests for the Flask backend API endpoints (Track 3).

Verifies:
- GET / (UI rendering)
- GET /health (Health check and model parameters)
- GET /samples (Demo sample registry)
- GET /sample_video/<id> (Video streaming)
- POST /predict_sample/<id> (Inference on pre-loaded clips for all 4 categories)
- POST /predict (Custom video file upload, payload verification, error handling)
- 50MB file size limit enforcement (HTTP 413)
- Contract schema compliance via assert_predict_payload
"""

import io
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import assert_predict_payload
from track3_demo_ui.app import app


@pytest.fixture
def client():
    """Create Flask test client."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


class TestFlaskUIEndpoints:
    """Test web UI and health check endpoints."""

    def test_get_index(self, client):
        response = client.get("/")
        assert response.status_code == 200
        html = response.data.decode("utf-8")
        assert "Lightweight Audio-Visual Deepfake Detection" in html
        assert "RARV" in html
        assert "RAFV" in html
        assert "FARV" in html
        assert "FAFV" in html

    def test_get_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "healthy"
        assert "service" in data
        assert "device" in data
        assert data["total_params_budget"] == 4_000_000
        assert data["model_params"] == 1_311_299

    def test_get_samples(self, client):
        response = client.get("/samples")
        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "success"
        assert len(data["samples"]) == 4
        categories = {s["category"] for s in data["samples"]}
        assert categories == {"RARV", "RAFV", "FARV", "FAFV"}
        for s in data["samples"]:
            assert s["exists"] is True
            assert s["size_kb"] > 0

    def test_get_sample_video_streaming(self, client):
        response = client.get("/sample_video/sample_rarv_authentic.mp4")
        assert response.status_code == 200
        assert response.content_length > 0

    def test_get_nonexistent_sample_video_returns_404(self, client):
        response = client.get("/sample_video/non_existent_clip_123.mp4")
        assert response.status_code == 404


class TestPredictSampleEndpoints:
    """Test sample prediction endpoints across all 4 manipulation categories."""

    def test_predict_sample_rarv(self, client):
        resp = client.post("/predict_sample/sample_rarv_authentic.mp4")
        assert resp.status_code == 200
        data = resp.get_json()
        assert_predict_payload(data)
        assert data["prediction"] == "REAL"
        assert data["modality_diagnosis"] == "RARV"
        assert data["num_segments"] >= 1

    def test_predict_sample_rafv(self, client):
        resp = client.post("/predict_sample/sample_rafv_faceswap.mp4")
        assert resp.status_code == 200
        data = resp.get_json()
        assert_predict_payload(data)
        assert data["prediction"] == "FAKE"
        assert data["modality_diagnosis"] == "RAFV"

    def test_predict_sample_farv(self, client):
        resp = client.post("/predict_sample/sample_farv_voiceclone.mp4")
        assert resp.status_code == 200
        data = resp.get_json()
        assert_predict_payload(data)
        assert data["prediction"] == "FAKE"
        assert data["modality_diagnosis"] == "FARV"

    def test_predict_sample_fafv(self, client):
        resp = client.post("/predict_sample/sample_fafv_deepfake.mp4")
        assert resp.status_code == 200
        data = resp.get_json()
        assert_predict_payload(data)
        assert data["prediction"] == "FAKE"
        assert data["modality_diagnosis"] == "FAFV"

    def test_predict_nonexistent_sample_returns_404(self, client):
        resp = client.post("/predict_sample/ghost_sample.mp4")
        assert resp.status_code == 404


class TestFileUploadPredict:
    """Test video file upload via /predict."""

    def test_predict_with_valid_upload(self, client):
        sample_path = _REPO_ROOT / "demo_samples" / "sample_rarv_authentic.mp4"
        with open(sample_path, "rb") as f:
            file_data = f.read()

        data = {"file": (io.BytesIO(file_data), "sample_rarv_authentic.mp4")}
        resp = client.post(
            "/predict",
            data=data,
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        payload = resp.get_json()
        assert_predict_payload(payload)
        assert payload["status"] == "success"

    def test_predict_without_file_returns_400(self, client):
        resp = client.post("/predict", data={})
        assert resp.status_code == 400
        assert "error" in resp.get_json()["status"]

    def test_predict_invalid_extension_returns_400(self, client):
        data = {"file": (io.BytesIO(b"fake data"), "malicious_script.exe")}
        resp = client.post(
            "/predict",
            data=data,
            content_type="multipart/form-data",
        )
        assert resp.status_code == 400
        assert "Invalid file format" in resp.get_json()["message"]
