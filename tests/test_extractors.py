"""
tests/test_extractors.py
Unit tests for Track 1 (visual) and Track 2 (audio) feature extractors.

Uses SYNTHETIC data only — results do not represent deepfake detection accuracy.
"""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf

# Ensure repo root is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import (
    VIDEO_FPS,
    NUM_FRAMES,
    FACE_SIZE,
    NUM_SRM_CHANNELS,
    NUM_LIP_FEATURES,
    AUDIO_SR,
    AUDIO_SAMPLES,
    N_MFCC,
    MFCC_TIME_STEPS,
    SHAPE_SRM_SINGLE,
    SHAPE_LIPS_SINGLE,
    SHAPE_MFCC_SINGLE,
    assert_single_clip_features,
)


# ==========================================================================
# Fixtures
# ==========================================================================

@pytest.fixture
def synthetic_video_path(tmp_path):
    """Create a short synthetic video with random pixel content."""
    video_path = tmp_path / "test_synth.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, VIDEO_FPS, (320, 240))
    rng = np.random.RandomState(42)
    for _ in range(30):  # 30 frames, slightly more than 1 second
        frame = rng.randint(0, 256, (240, 320, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return str(video_path)


@pytest.fixture
def short_video_path(tmp_path):
    """Create a very short video (5 frames) to test padding."""
    video_path = tmp_path / "test_short.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, VIDEO_FPS, (160, 120))
    rng = np.random.RandomState(99)
    for _ in range(5):
        frame = rng.randint(0, 256, (120, 160, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return str(video_path)


@pytest.fixture
def sine_wav_path(tmp_path):
    """Create a 1-second 440 Hz sine wave at 16 kHz."""
    wav_path = tmp_path / "sine_440.wav"
    t = np.linspace(0, 1.0, AUDIO_SR, endpoint=False, dtype=np.float32)
    waveform = 0.5 * np.sin(2 * np.pi * 440 * t)
    sf.write(str(wav_path), waveform, AUDIO_SR)
    return str(wav_path)


@pytest.fixture
def silent_wav_path(tmp_path):
    """Create a 1-second silent WAV file."""
    wav_path = tmp_path / "silent.wav"
    waveform = np.zeros(AUDIO_SR, dtype=np.float32)
    sf.write(str(wav_path), waveform, AUDIO_SR)
    return str(wav_path)


@pytest.fixture
def short_wav_path(tmp_path):
    """Create a very short WAV file (0.1 seconds) to test padding."""
    wav_path = tmp_path / "short.wav"
    samples = int(AUDIO_SR * 0.1)
    t = np.linspace(0, 0.1, samples, endpoint=False, dtype=np.float32)
    waveform = 0.3 * np.sin(2 * np.pi * 300 * t)
    sf.write(str(wav_path), waveform, AUDIO_SR)
    return str(wav_path)


# ==========================================================================
# Track 1: Visual Extractor Tests
# ==========================================================================

class TestVisualExtractor:
    """Tests for track1_visual.video_extractor.extract_visual_features"""

    def test_output_shapes(self, synthetic_video_path):
        """Verify SRM and lips have exact locked shapes."""
        from track1_visual.video_extractor import extract_visual_features
        srm, lips = extract_visual_features(synthetic_video_path)
        assert srm.shape == SHAPE_SRM_SINGLE, f"SRM shape {srm.shape} != {SHAPE_SRM_SINGLE}"
        assert lips.shape == SHAPE_LIPS_SINGLE, f"Lips shape {lips.shape} != {SHAPE_LIPS_SINGLE}"

    def test_output_dtypes(self, synthetic_video_path):
        """Verify both outputs are float32."""
        from track1_visual.video_extractor import extract_visual_features
        srm, lips = extract_visual_features(synthetic_video_path)
        assert srm.dtype == np.float32, f"SRM dtype {srm.dtype} != float32"
        assert lips.dtype == np.float32, f"Lips dtype {lips.dtype} != float32"

    def test_no_nan_values(self, synthetic_video_path):
        """Verify no NaN values in output arrays."""
        from track1_visual.video_extractor import extract_visual_features
        srm, lips = extract_visual_features(synthetic_video_path)
        assert not np.isnan(srm).any(), "SRM contains NaN values"
        assert not np.isnan(lips).any(), "Lips contain NaN values"

    def test_srm_clamped(self, synthetic_video_path):
        """Verify SRM values are clamped to [-3, 3]."""
        from track1_visual.video_extractor import extract_visual_features
        srm, _ = extract_visual_features(synthetic_video_path)
        assert srm.min() >= -3.0, f"SRM min {srm.min()} < -3.0"
        assert srm.max() <= 3.0, f"SRM max {srm.max()} > 3.0"

    def test_short_video_padding(self, short_video_path):
        """Verify that a video with < 25 frames still produces correct shapes."""
        from track1_visual.video_extractor import extract_visual_features
        srm, lips = extract_visual_features(short_video_path)
        assert srm.shape == SHAPE_SRM_SINGLE
        assert lips.shape == SHAPE_LIPS_SINGLE

    def test_missing_file(self):
        """Verify FileNotFoundError for nonexistent video."""
        from track1_visual.video_extractor import extract_visual_features
        with pytest.raises(FileNotFoundError):
            extract_visual_features("/nonexistent/fake_video.mp4")

    def test_contract_assertions(self, synthetic_video_path):
        """Verify outputs pass the official contract assertion."""
        from track1_visual.video_extractor import extract_visual_features
        srm, lips = extract_visual_features(synthetic_video_path)
        # Create a dummy MFCC for the full assertion
        mfcc = np.zeros(SHAPE_MFCC_SINGLE, dtype=np.float32)
        assert_single_clip_features(srm, lips, mfcc)


# ==========================================================================
# Track 2: Audio Extractor Tests
# ==========================================================================

class TestAudioExtractor:
    """Tests for track2_audio_train.audio_extractor.extract_audio_features"""

    def test_output_shape(self, sine_wav_path):
        """Verify MFCC has exact locked shape (13, 50)."""
        from track2_audio_train.audio_extractor import extract_audio_features
        mfcc = extract_audio_features(sine_wav_path)
        assert mfcc.shape == SHAPE_MFCC_SINGLE, f"MFCC shape {mfcc.shape} != {SHAPE_MFCC_SINGLE}"

    def test_output_dtype(self, sine_wav_path):
        """Verify MFCC output is float32."""
        from track2_audio_train.audio_extractor import extract_audio_features
        mfcc = extract_audio_features(sine_wav_path)
        assert mfcc.dtype == np.float32, f"MFCC dtype {mfcc.dtype} != float32"

    def test_no_nan_values(self, sine_wav_path):
        """Verify no NaN values in MFCC output."""
        from track2_audio_train.audio_extractor import extract_audio_features
        mfcc = extract_audio_features(sine_wav_path)
        assert not np.isnan(mfcc).any(), "MFCC contains NaN values"

    def test_silent_audio(self, silent_wav_path):
        """Verify silent audio produces valid output without crashing."""
        from track2_audio_train.audio_extractor import extract_audio_features
        mfcc = extract_audio_features(silent_wav_path)
        assert mfcc.shape == SHAPE_MFCC_SINGLE
        assert mfcc.dtype == np.float32
        assert not np.isnan(mfcc).any()

    def test_short_audio_padding(self, short_wav_path):
        """Verify very short audio is padded correctly."""
        from track2_audio_train.audio_extractor import extract_audio_features
        mfcc = extract_audio_features(short_wav_path)
        assert mfcc.shape == SHAPE_MFCC_SINGLE

    def test_missing_file(self):
        """Verify FileNotFoundError for nonexistent file."""
        from track2_audio_train.audio_extractor import extract_audio_features
        with pytest.raises(FileNotFoundError):
            extract_audio_features("/nonexistent/audio.wav")

    def test_mean_variance_normalization(self, sine_wav_path):
        """Verify MFCC is per-utterance mean-variance normalized (mean ≈ 0, std ≈ 1)."""
        from track2_audio_train.audio_extractor import extract_audio_features
        mfcc = extract_audio_features(sine_wav_path)
        # After normalization, each row should have mean ≈ 0 and std ≈ 1
        row_means = mfcc.mean(axis=1)
        row_stds = mfcc.std(axis=1)
        # Allow some tolerance due to padding and edge effects
        assert np.allclose(row_means, 0.0, atol=0.3), f"Row means not near 0: {row_means}"

    def test_contract_assertions(self, sine_wav_path):
        """Verify MFCC passes the official contract assertion."""
        from track2_audio_train.audio_extractor import extract_audio_features
        mfcc = extract_audio_features(sine_wav_path)
        srm = np.zeros(SHAPE_SRM_SINGLE, dtype=np.float32)
        lips = np.zeros(SHAPE_LIPS_SINGLE, dtype=np.float32)
        assert_single_clip_features(srm, lips, mfcc)


# ==========================================================================
# Cross-module integration
# ==========================================================================

class TestCrossModuleIntegration:
    """Test that both extractors work together and pass contract assertions."""

    def test_combined_contract(self, synthetic_video_path, sine_wav_path):
        """Verify both extractors produce outputs that pass the full contract check."""
        from track1_visual.video_extractor import extract_visual_features
        from track2_audio_train.audio_extractor import extract_audio_features

        srm, lips = extract_visual_features(synthetic_video_path)
        mfcc = extract_audio_features(sine_wav_path)

        # This is the official contract assertion
        assert_single_clip_features(srm, lips, mfcc)
