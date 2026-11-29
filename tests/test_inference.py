"""
tests/test_inference.py
───────────────────────
Unit tests for the full-video sliding-window inference pipeline (Phase 5).

Verifies:
- Frozen contracts and schema compliance (assert_predict_payload).
- Segment-level timeline generation.
- Aggregation of multimodal, visual, and audio probabilities.
- Modality diagnosis mapping (RARV, RAFV, FARV, FAFV).
- Execution in both mock mode and real checkpoint inference mode.
"""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import (
    AUDIO_SR,
    EMBED_DIM,
    REQUIRED_PREDICT_KEYS,
    VIDEO_FPS,
    assert_predict_payload,
)
from track2_audio_train.audio_fusion import FullAVModel
from track3_demo_ui.inference import (
    DIAGNOSIS_DETAILS,
    DeepfakeDetector,
    extract_sliding_audio_features,
)


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture
def synthetic_multisecond_video(tmp_path):
    """Create a 2-second synthetic video with audio track."""
    video_path = tmp_path / "test_synth_2s.avi"
    fps = VIDEO_FPS
    num_frames = 50  # exactly 2.0 seconds at 25 fps
    width, height = 320, 240

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    rng = np.random.RandomState(42)

    for i in range(num_frames):
        # Draw a synthetic face-like circle to give MediaPipe a chance
        frame = np.ones((height, width, 3), dtype=np.uint8) * 120
        cv2.circle(frame, (width // 2, height // 2), 40, (200, 180, 160), -1)
        writer.write(frame)
    writer.release()
    cv2.destroyAllWindows()

    # Also create companion wav audio
    wav_path = tmp_path / "test_synth_2s.wav"
    audio_data = rng.randn(AUDIO_SR * 2).astype(np.float32) * 0.1
    sf.write(str(wav_path), audio_data, AUDIO_SR)

    return video_path


@pytest.fixture
def dummy_checkpoint_path(tmp_path):
    """Create a valid dummy checkpoint file for testing real model loading."""
    ckpt_path = tmp_path / "dummy_checkpoint.pth"
    model = FullAVModel(embed_dim=EMBED_DIM)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "embed_dim": EMBED_DIM,
        "threshold": 0.5,
        "val_auc": 0.95,
        "total_params": 1311299,
    }
    torch.save(checkpoint, str(ckpt_path))
    return ckpt_path


# ==============================================================================
# Tests
# ==============================================================================

class TestDiagnosisMapping:
    """Verify modality diagnosis logic across all 4 permutations."""

    def test_rarv_diagnosis(self):
        diag = DeepfakeDetector._determine_diagnosis(visual_prob=0.2, audio_prob=0.3)
        assert diag == "RARV"
        assert diag in DIAGNOSIS_DETAILS

    def test_rafv_diagnosis(self):
        diag = DeepfakeDetector._determine_diagnosis(visual_prob=0.8, audio_prob=0.2)
        assert diag == "RAFV"
        assert diag in DIAGNOSIS_DETAILS

    def test_farv_diagnosis(self):
        diag = DeepfakeDetector._determine_diagnosis(visual_prob=0.1, audio_prob=0.9)
        assert diag == "FARV"
        assert diag in DIAGNOSIS_DETAILS

    def test_fafv_diagnosis(self):
        diag = DeepfakeDetector._determine_diagnosis(visual_prob=0.85, audio_prob=0.75)
        assert diag == "FAFV"
        assert diag in DIAGNOSIS_DETAILS

    def test_independent_head_thresholds_diagnosis(self):
        """Verify independent per-modality thresholds change diagnosis appropriately."""
        # Score profile: visual=0.45, audio=0.55
        # Under global 0.5 threshold: visual is real (0.45 < 0.5), audio is fake (0.55 >= 0.5) -> FARV
        global_diag = DeepfakeDetector._determine_diagnosis(
            visual_prob=0.45, audio_prob=0.55, threshold_v=0.5, threshold_a=0.5
        )
        assert global_diag == "FARV"

        # Under calibrated thresholds (th_v=0.40, th_a=0.60):
        # visual is fake (0.45 >= 0.40), audio is real (0.55 < 0.60) -> RAFV!
        calibrated_diag = DeepfakeDetector._determine_diagnosis(
            visual_prob=0.45, audio_prob=0.55, threshold_v=0.40, threshold_a=0.60
        )
        assert calibrated_diag == "RAFV"


class TestMockInferencePipeline:
    """Verify mock inference behavior, contracts, and category hints."""

    def test_mock_inference_payload_contract(self, synthetic_multisecond_video):
        detector = DeepfakeDetector(mock_mode=True)
        result = detector.predict(str(synthetic_multisecond_video))

        # Must pass canonical contract assertion
        assert_predict_payload(result)

        # Verify key types and ranges
        assert result["status"] == "success"
        assert result["prediction"] in ("REAL", "FAKE")
        assert 0.0 <= result["final_prob"] <= 1.0
        assert 0.0 <= result["visual_prob"] <= 1.0
        assert 0.0 <= result["audio_prob"] <= 1.0
        assert result["modality_diagnosis"] in ("RARV", "RAFV", "FARV", "FAFV")
        assert result["inference_fps"] > 0
        assert result["latency_ms"] > 0

        # Segment-level checks
        assert "segments" in result
        assert len(result["segments"]) >= 1
        for seg in result["segments"]:
            assert "segment_index" in seg
            assert "start_time" in seg
            assert "end_time" in seg
            assert "final_prob" in seg
            assert "visual_prob" in seg
            assert "audio_prob" in seg
            assert seg["prediction"] in ("REAL", "FAKE")

    def test_mock_category_hints(self, tmp_path):
        detector = DeepfakeDetector(mock_mode=True)
        # Create a dummy file
        dummy_file = tmp_path / "sample_rafv_clip.mp4"
        dummy_file.write_text("dummy")

        res_rafv = detector.predict(str(dummy_file), clip_name="sample_rafv_clip.mp4")
        assert res_rafv["modality_diagnosis"] == "RAFV"
        assert res_rafv["prediction"] == "FAKE"

        res_rarv = detector.predict(str(dummy_file), clip_name="authentic_rarv_video.mp4")
        assert res_rarv["modality_diagnosis"] == "RARV"
        assert res_rarv["prediction"] == "REAL"

        res_farv = detector.predict(str(dummy_file), clip_name="voiceclone_farv_sample.mp4")
        assert res_farv["modality_diagnosis"] == "FARV"
        assert res_farv["prediction"] == "FAKE"

        res_fafv = detector.predict(str(dummy_file), clip_name="deepfake_fafv_sample.mp4")
        assert res_fafv["modality_diagnosis"] == "FAFV"
        assert res_fafv["prediction"] == "FAKE"

    def test_missing_video_raises_error(self):
        detector = DeepfakeDetector(mock_mode=True)
        with pytest.raises(FileNotFoundError):
            detector.predict("non_existent_file_xyz.mp4")


class TestRealInferencePipeline:
    """Verify real inference with loaded model weights and PyTorch execution."""

    def test_detector_loads_checkpoint(self, dummy_checkpoint_path):
        detector = DeepfakeDetector(
            checkpoint_path=str(dummy_checkpoint_path),
            mock_mode=False,
            device="cpu",
        )
        assert detector.model is not None
        assert not detector.mock_mode

    def test_detector_loads_per_head_thresholds(self, tmp_path):
        """Verify detector extracts threshold_m, threshold_v, threshold_a from checkpoint."""
        ckpt_path = tmp_path / "per_head_ckpt.pth"
        model = FullAVModel(embed_dim=EMBED_DIM)
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "embed_dim": EMBED_DIM,
            "threshold": 0.42,
            "threshold_m": 0.42,
            "threshold_v": 0.58,
            "threshold_a": 0.39,
            "val_auc": 0.95,
            "total_params": 1311299,
        }
        torch.save(checkpoint, str(ckpt_path))

        detector = DeepfakeDetector(
            checkpoint_path=str(ckpt_path),
            mock_mode=False,
            device="cpu",
        )
        assert detector.threshold_m == 0.42
        assert detector.threshold_v == 0.58
        assert detector.threshold_a == 0.39
        assert detector.threshold == 0.42

    def test_real_inference_on_synthetic_video(
        self, dummy_checkpoint_path, synthetic_multisecond_video
    ):
        detector = DeepfakeDetector(
            checkpoint_path=str(dummy_checkpoint_path),
            mock_mode=False,
            device="cpu",
        )

        result = detector.predict(str(synthetic_multisecond_video))

        assert_predict_payload(result)
        assert result["status"] == "success"
        assert result["metadata"]["is_mock"] is False
        assert result["num_segments"] == 2
        assert len(result["segments"]) == 2

        # Check timings
        assert "feature_extraction_ms" in result["metadata"]
        assert "model_forward_ms" in result["metadata"]
        assert result["inference_fps"] > 0
        assert result["latency_ms"] > 0
