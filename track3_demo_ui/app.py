"""
app.py
──────
Flask backend server for the Lightweight Audio-Visual Deepfake Detection demo.

Endpoints:
- GET  /                     – Demo Web UI
- GET  /health               – Health check & model status
- GET  /samples              – List pre-loaded demo samples
- GET  /sample_video/<id>    – Serve demo video file for browser preview
- POST /predict              – Upload & analyze 10–20s MP4 video
- POST /predict_sample/<id>  – Analyze a pre-loaded demo sample
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

# Ensure repo root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Ensure Numba cache directory is in workspace
if "NUMBA_CACHE_DIR" not in os.environ:
    _numba_cache = _REPO_ROOT / ".numba_cache"
    _numba_cache.mkdir(exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(_numba_cache)

from contracts import assert_predict_payload
from track3_demo_ui.inference import DIAGNOSIS_DETAILS, DeepfakeDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ==============================================================================
# Configuration
# ==============================================================================

MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB upload limit
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
DEMO_SAMPLES_DIR = _REPO_ROOT / "demo_samples"
CHECKPOINT_PATH = _REPO_ROOT / "checkpoints" / "best_model.pth"

app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),
    static_folder=str(Path(__file__).parent / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Initialize Detector (fallback to mock mode if trained checkpoint not present)
detector = DeepfakeDetector(
    checkpoint_path=str(CHECKPOINT_PATH),
    mock_mode=False,
    fallback_to_mock=True,
)


def allowed_file(filename: str) -> bool:
    """Validate file extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# Pre-defined sample registry with clear scientific provenance tagging
SAMPLE_REGISTRY: List[Dict[str, str]] = [
    {
        "id": "sample_rarv_authentic.mp4",
        "name": "Authentic Media (RARV)",
        "category": "RARV",
        "badge_class": "badge-real",
        "sample_type": "Synthetic Demo Fixture",
        "provenance": "Generated synthetic video fixture for CI & pipeline validation. Not a genuine dataset sample.",
        "description": "Synthetic Demo Fixture. Simulated authentic baseline with synchronized facial movements and acoustic tone.",
    },
    {
        "id": "sample_rafv_faceswap.mp4",
        "name": "Face Reenactment (RAFV)",
        "category": "RAFV",
        "badge_class": "badge-fake-vis",
        "sample_type": "Synthetic Demo Fixture",
        "provenance": "Generated synthetic video fixture for CI & pipeline validation. Not a genuine dataset sample.",
        "description": "Synthetic Demo Fixture. Simulated visual face-swap manipulation with authentic audio stream.",
    },
    {
        "id": "sample_farv_voiceclone.mp4",
        "name": "AI Voice Clone (FARV)",
        "category": "FARV",
        "badge_class": "badge-fake-aud",
        "sample_type": "Synthetic Demo Fixture",
        "provenance": "Generated synthetic video fixture for CI & pipeline validation. Not a genuine dataset sample.",
        "description": "Synthetic Demo Fixture. Simulated AI voice cloning manipulation paired with authentic video.",
    },
    {
        "id": "sample_fafv_deepfake.mp4",
        "name": "Multimodal Deepfake (FAFV)",
        "category": "FAFV",
        "badge_class": "badge-fake-both",
        "sample_type": "Synthetic Demo Fixture",
        "provenance": "Generated synthetic video fixture for CI & pipeline validation. Not a genuine dataset sample.",
        "description": "Synthetic Demo Fixture. Simulated multimodal manipulation tampering both video frames and speech.",
    },
]


# ==============================================================================
# Routes
# ==============================================================================

@app.route("/", methods=["GET"])
def index():
    """Render the main demonstration page."""
    return render_template(
        "index.html",
        samples=SAMPLE_REGISTRY,
        is_mock=detector.mock_mode,
        device=str(detector.device),
    )


@app.route("/health", methods=["GET"])
def health():
    """System health check endpoint."""
    return jsonify({
        "status": "healthy",
        "service": "Lightweight Audio-Visual Deepfake Detector",
        "model_loaded": detector.model is not None,
        "mock_mode": detector.mock_mode,
        "device": str(detector.device),
        "threshold": detector.threshold,
        "checkpoint_path": detector.checkpoint_path,
        "total_params_budget": 4_000_000,
        "model_params": 1_311_299,
    })


@app.route("/samples", methods=["GET"])
def list_samples():
    """List available pre-configured demo sample clips."""
    DEMO_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    available_samples = []
    for s in SAMPLE_REGISTRY:
        file_path = DEMO_SAMPLES_DIR / s["id"]
        sample_info = dict(s)
        sample_info["exists"] = file_path.exists()
        sample_info["size_kb"] = round(file_path.stat().st_size / 1024, 1) if file_path.exists() else 0
        available_samples.append(sample_info)

    return jsonify({"status": "success", "samples": available_samples})


@app.route("/sample_video/<path:sample_id>", methods=["GET"])
def serve_sample_video(sample_id: str):
    """Serve a sample video file for browser playback."""
    safe_name = secure_filename(sample_id)
    target_path = DEMO_SAMPLES_DIR / safe_name
    if not target_path.exists():
        return jsonify({"status": "error", "message": f"Sample not found: {safe_name}"}), 404
    return send_from_directory(str(DEMO_SAMPLES_DIR), safe_name)


@app.route("/predict", methods=["POST"])
def predict():
    """Analyze an uploaded video file (10–20s MP4)."""
    if "file" not in request.files and "video" not in request.files:
        return jsonify({"status": "error", "message": "No video file provided in request (use 'file' or 'video')"}), 400

    file = request.files.get("file") or request.files.get("video")
    if file.filename == "":
        return jsonify({"status": "error", "message": "Empty filename"}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "status": "error",
            "message": f"Invalid file format. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        }), 400

    filename = secure_filename(file.filename)
    suffix = Path(filename).suffix.lower()

    temp_path = None
    try:
        # Save to temporary file securely
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            file.save(tmp_file.name)
            temp_path = Path(tmp_file.name)

        # Execute sliding-window inference
        result = detector.predict(str(temp_path), clip_name=filename)
        return jsonify(result), 200

    except Exception as exc:
        logger.exception("Error processing video: %s", exc)
        return jsonify({"status": "error", "message": str(exc)}), 500

    finally:
        # Always clean up temporary file
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception as e:
                logger.warning("Could not delete temp file %s: %s", temp_path, e)


@app.route("/predict_sample/<path:sample_id>", methods=["POST"])
def predict_sample(sample_id: str):
    """Analyze a pre-loaded demo sample clip."""
    safe_name = secure_filename(sample_id)
    sample_path = DEMO_SAMPLES_DIR / safe_name

    if not sample_path.exists():
        return jsonify({"status": "error", "message": f"Demo sample '{safe_name}' not found on server"}), 404

    try:
        result = detector.predict(str(sample_path), clip_name=safe_name)
        return jsonify(result), 200
    except Exception as exc:
        logger.exception("Error analyzing sample %s: %s", safe_name, exc)
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle files exceeding 50 MB limit."""
    return jsonify({
        "status": "error",
        "message": "File exceeds maximum upload size limit (50 MB).",
    }), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logger.info("Starting Audio-Visual Deepfake Detection Server on port %d...", port)
    app.run(host="127.0.0.1", port=port, debug=False)
