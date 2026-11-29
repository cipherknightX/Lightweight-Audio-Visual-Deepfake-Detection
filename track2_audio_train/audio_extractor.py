"""
audio_extractor.py
──────────────────
Extracts MFCC features from a video or audio file for the audio stream of
the Lightweight Audio-Visual Deepfake Detection system.

Output shape: SHAPE_MFCC_SINGLE = (13, 50)   –  float32, NaN-free.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Ensure Numba cache directory is in workspace / temp to avoid permission hangs
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
if "NUMBA_CACHE_DIR" not in os.environ:
    _numba_cache = _REPO_ROOT / ".numba_cache"
    _numba_cache.mkdir(exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(_numba_cache)

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import (                       # noqa: E402
    AUDIO_SR,
    AUDIO_SAMPLES,
    SILENCE_THRESHOLD,
    N_MFCC,
    FFT_SIZE,
    HOP_LENGTH,
    MFCC_TIME_STEPS,
    SHAPE_MFCC_SINGLE,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_audio_features(media_path: str) -> np.ndarray:
    """Extract MFCC features from a video or audio file.

    Parameters
    ----------
    media_path : str
        Path to a ``.mp4``, ``.wav``, or ``.flac`` file.

    Returns
    -------
    np.ndarray
        MFCC feature matrix of shape ``(13, 50)``, dtype ``float32``.

    Raises
    ------
    FileNotFoundError
        If *media_path* does not exist on disk.
    """
    import librosa  # lazy import – heavy dependency

    media_path = Path(media_path)
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    # ------------------------------------------------------------------
    # 1. Load audio waveform
    # ------------------------------------------------------------------
    waveform = _load_audio(media_path, sr=AUDIO_SR)

    if waveform is None or len(waveform) == 0:
        logger.warning("No audio data obtained from %s – returning zeros.", media_path)
        return np.zeros(SHAPE_MFCC_SINGLE, dtype=np.float32)

    # ------------------------------------------------------------------
    # 2. Peak-normalize to [-1, 1]
    # ------------------------------------------------------------------
    peak = np.max(np.abs(waveform))
    if peak > 0:
        waveform = waveform / peak

    # ------------------------------------------------------------------
    # 3. Trim leading silence
    # ------------------------------------------------------------------
    waveform = _trim_leading_silence(waveform, threshold=SILENCE_THRESHOLD)

    # ------------------------------------------------------------------
    # 4. Pad / truncate to exactly AUDIO_SAMPLES samples
    # ------------------------------------------------------------------
    waveform = _fix_length(waveform, target_length=AUDIO_SAMPLES)

    # ------------------------------------------------------------------
    # 5. Compute MFCCs
    # ------------------------------------------------------------------
    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=AUDIO_SR,
        n_mfcc=N_MFCC,
        n_fft=FFT_SIZE,
        hop_length=HOP_LENGTH,
        win_length=FFT_SIZE,
    )
    logger.debug("Raw MFCC shape: %s", mfcc.shape)

    # ------------------------------------------------------------------
    # 6. Enforce exact time dimension == MFCC_TIME_STEPS (50)
    # ------------------------------------------------------------------
    mfcc = _fix_time_steps(mfcc, target=MFCC_TIME_STEPS)

    # ------------------------------------------------------------------
    # 7. Per-utterance mean-variance normalisation
    # ------------------------------------------------------------------
    mean = mfcc.mean(axis=1, keepdims=True)
    std = mfcc.std(axis=1, keepdims=True)
    mfcc = (mfcc - mean) / (std + 1e-8)

    # ------------------------------------------------------------------
    # 8 & 9. Sanitise and cast
    # ------------------------------------------------------------------
    mfcc = np.nan_to_num(mfcc).astype(np.float32)

    assert mfcc.shape == SHAPE_MFCC_SINGLE, (
        f"MFCC shape mismatch: expected {SHAPE_MFCC_SINGLE}, got {mfcc.shape}"
    )
    return mfcc


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_audio(path: Path, sr: int) -> np.ndarray | None:
    """Load audio from *path*, trying librosa first, then soundfile."""
    import librosa

    # Attempt 1: librosa (handles .mp4 via ffmpeg, .wav, .flac, etc.)
    try:
        waveform, _ = librosa.load(str(path), sr=sr, mono=True)
        logger.debug("Loaded audio via librosa: %d samples", len(waveform))
        return waveform
    except Exception as exc:
        logger.debug("librosa.load failed for %s: %s", path, exc)

    # Attempt 2: soundfile (native .wav / .flac only)
    try:
        import soundfile as sf

        waveform, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
        # Convert to mono if multi-channel
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        # Resample if needed
        if orig_sr != sr:
            waveform = librosa.resample(waveform, orig_sr=orig_sr, target_sr=sr)
        logger.debug("Loaded audio via soundfile: %d samples", len(waveform))
        return waveform
    except Exception as exc:
        logger.warning("soundfile fallback also failed for %s: %s", path, exc)

    return None


def _trim_leading_silence(
    waveform: np.ndarray, threshold: float
) -> np.ndarray:
    """Remove leading samples below *threshold*.

    If the **entire** waveform is below threshold the original is returned
    unchanged so that downstream processing never receives an empty array.
    """
    above = np.where(np.abs(waveform) >= threshold)[0]
    if len(above) == 0:
        # Completely silent – keep original
        logger.debug("Waveform is completely silent; keeping as-is.")
        return waveform
    start_idx = above[0]
    if start_idx > 0:
        logger.debug("Trimmed %d leading silent samples.", start_idx)
    return waveform[start_idx:]


def _fix_length(waveform: np.ndarray, target_length: int) -> np.ndarray:
    """Pad (zero) or truncate *waveform* to *target_length* samples."""
    n = len(waveform)
    if n < target_length:
        pad_width = target_length - n
        waveform = np.pad(waveform, (0, pad_width), mode="constant")
        logger.debug("Padded waveform by %d samples.", pad_width)
    elif n > target_length:
        waveform = waveform[:target_length]
        logger.debug("Truncated waveform to %d samples.", target_length)
    return waveform


def _fix_time_steps(mfcc: np.ndarray, target: int) -> np.ndarray:
    """Slice or zero-pad the time axis of *mfcc* to exactly *target* steps."""
    _, t = mfcc.shape
    if t > target:
        return mfcc[:, :target]
    if t < target:
        pad = np.zeros((mfcc.shape[0], target - t), dtype=mfcc.dtype)
        return np.concatenate([mfcc, pad], axis=1)
    return mfcc


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    # --- Test 1: 440 Hz sine wave (1 second @ 16 kHz) ---------------------
    tmp_sine = Path(tempfile.mktemp(suffix=".wav"))
    try:
        import soundfile as sf

        t = np.linspace(0, 1.0, AUDIO_SR, endpoint=False, dtype=np.float32)
        sine_wave = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
        sf.write(str(tmp_sine), sine_wave, AUDIO_SR)
        logger.info("Written test sine WAV to %s", tmp_sine)

        mfcc_sine = extract_audio_features(str(tmp_sine))
        assert mfcc_sine.shape == SHAPE_MFCC_SINGLE, (
            f"Shape mismatch: {mfcc_sine.shape}"
        )
        assert mfcc_sine.dtype == np.float32, f"Dtype mismatch: {mfcc_sine.dtype}"
        assert not np.isnan(mfcc_sine).any(), "NaN values found!"
        print(f"[PASS] Sine-wave test  | shape={mfcc_sine.shape}  dtype={mfcc_sine.dtype}")
    finally:
        if tmp_sine.exists():
            tmp_sine.unlink()

    # --- Test 2: Silent WAV (all zeros) ------------------------------------
    tmp_silent = Path(tempfile.mktemp(suffix=".wav"))
    try:
        silence = np.zeros(AUDIO_SR, dtype=np.float32)
        sf.write(str(tmp_silent), silence, AUDIO_SR)
        logger.info("Written silent WAV to %s", tmp_silent)

        mfcc_silent = extract_audio_features(str(tmp_silent))
        assert mfcc_silent.shape == SHAPE_MFCC_SINGLE, (
            f"Shape mismatch: {mfcc_silent.shape}"
        )
        assert mfcc_silent.dtype == np.float32, f"Dtype mismatch: {mfcc_silent.dtype}"
        assert not np.isnan(mfcc_silent).any(), "NaN values found!"
        print(f"[PASS] Silent-wav test | shape={mfcc_silent.shape}  dtype={mfcc_silent.dtype}")
    finally:
        if tmp_silent.exists():
            tmp_silent.unlink()

    # --- Test 3: Non-existent file → FileNotFoundError ---------------------
    try:
        extract_audio_features("__nonexistent_file__.mp4")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        print("[PASS] FileNotFoundError raised for missing file.")

    print("\nAll audio_extractor self-tests PASSED.")
