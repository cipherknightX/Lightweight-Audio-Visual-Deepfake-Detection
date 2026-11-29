"""
inference.py
────────────
Full-video sliding-window inference pipeline for Audio-Visual Deepfake Detection.

Features:
- Processes 10–20 second MP4 videos using 1.0-second sliding windows.
- Extracts synchronized SRM spatial features, lip geometric features, and MFCC audio features.
- Computes per-segment predictions (p_m, p_v, p_a) across the temporal timeline.
- Aggregates overall video prediction and classifies into modality diagnosis:
  RARV (Real Audio, Real Visual)
  RAFV (Real Audio, Fake Visual)
  FARV (Fake Audio, Real Visual)
  FAFV (Fake Audio, Fake Visual)
- Supports both trained model checkpoints and mock/fallback mode for UI demonstration.
- Enforces frozen contracts and schema compliance.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# Ensure repo root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Ensure Numba cache directory is in workspace
if "NUMBA_CACHE_DIR" not in os.environ:
    _numba_cache = _REPO_ROOT / ".numba_cache"
    _numba_cache.mkdir(exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(_numba_cache)

from contracts import (
    AUDIO_SAMPLES,
    AUDIO_SR,
    EMBED_DIM,
    FACE_SIZE,
    FFT_SIZE,
    HOP_LENGTH,
    MFCC_TIME_STEPS,
    N_MFCC,
    NUM_FRAMES,
    NUM_LIP_FEATURES,
    NUM_SRM_CHANNELS,
    REQUIRED_PREDICT_KEYS,
    SHAPE_LIPS_SINGLE,
    SHAPE_MFCC_SINGLE,
    SHAPE_SRM_SINGLE,
    SILENCE_THRESHOLD,
    VIDEO_FPS,
    assert_predict_payload,
)
from track1_visual.video_extractor import (
    SRM_KERNEL_1,
    SRM_KERNEL_2,
    SRM_KERNEL_3,
    _apply_srm,
    _center_crop_bbox,
    _landmark_dist,
)
from track2_audio_train.audio_extractor import (
    _fix_length,
    _fix_time_steps,
    _load_audio,
    _trim_leading_silence,
)
from track2_audio_train.audio_fusion import FullAVModel

logger = logging.getLogger(__name__)

# Modality Diagnosis Descriptions
DIAGNOSIS_DETAILS: Dict[str, Dict[str, str]] = {
    "RARV": {
        "title": "Real Audio, Real Visual (RARV)",
        "description": "Authentic media. Both facial dynamics and acoustic speech signatures conform to genuine recordings.",
        "risk_level": "LOW",
    },
    "RAFV": {
        "title": "Real Audio, Fake Visual (RAFV)",
        "description": "Visual manipulation detected. Facial video shows synthetic generation artifacts or lip re-synthesis, while audio is authentic.",
        "risk_level": "HIGH",
    },
    "FARV": {
        "title": "Fake Audio, Real Visual (FARV)",
        "description": "Audio manipulation detected. Voice characteristics indicate AI synthesis or voice cloning, while facial video stream is authentic.",
        "risk_level": "HIGH",
    },
    "FAFV": {
        "title": "Fake Audio, Fake Visual (FAFV)",
        "description": "Full multimodal manipulation detected. Both audio and visual streams show strong indicators of synthetic tampering.",
        "risk_level": "CRITICAL",
    },
}


# ==============================================================================
# Feature Extraction Helpers for Sliding Windows
# ==============================================================================

def extract_sliding_video_features(
    video_path: str,
    window_sec: float = 1.0,
    stride_sec: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Extract SRM and Lip geometry features for all 1-second sliding windows.

    Returns
    -------
    srm_windows : np.ndarray
        Shape (W, 25, 3, 112, 112), float32.
    lips_windows : np.ndarray
        Shape (W, 25, 3), float32.
    duration_sec : float
        Total video duration in seconds.
    total_frames : int
        Total frames read from the video.
    """
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = float(VIDEO_FPS)

    frames: List[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    total_frames = len(frames)
    if total_frames == 0:
        raise ValueError(f"Video file contains no frames: {video_path}")

    duration_sec = total_frames / fps
    window_frames = NUM_FRAMES  # 25 frames per 1.0s window
    stride_frames = int(round(stride_sec * fps))
    if stride_frames < 1:
        stride_frames = window_frames

    # Determine window start indices
    start_indices: List[int] = []
    curr = 0
    while curr + window_frames <= total_frames:
        start_indices.append(curr)
        curr += stride_frames

    # If video is shorter than 1 window, pad and use 1 window
    if len(start_indices) == 0:
        start_indices = [0]

    num_windows = len(start_indices)

    srm_windows = np.zeros(
        (num_windows, NUM_FRAMES, NUM_SRM_CHANNELS, FACE_SIZE, FACE_SIZE),
        dtype=np.float32,
    )
    lips_windows = np.zeros(
        (num_windows, NUM_FRAMES, NUM_LIP_FEATURES), dtype=np.float32
    )

    # Initialize MediaPipe detectors in context manager for clean teardown
    with mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.5
    ) as face_det, mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        for w_idx, s_idx in enumerate(start_indices):
            # Extract 25 frames for this window
            win_frames: List[np.ndarray] = []
            for fi in range(s_idx, s_idx + window_frames):
                if fi < total_frames:
                    win_frames.append(frames[fi])
                else:
                    # Repeat last frame if padding needed
                    win_frames.append(frames[-1])

            # Detect face on the first frame of the window for stable bounding box
            ref_frame = win_frames[0]
            ref_rgb = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2RGB)
            det_result = face_det.process(ref_rgb)
            h, w = ref_frame.shape[:2]

            if det_result.detections:
                bb = det_result.detections[0].location_data.relative_bounding_box
                bx = max(0, int(bb.xmin * w))
                by = max(0, int(bb.ymin * h))
                bw = min(w - bx, int(bb.width * w))
                bh = min(h - by, int(bb.height * h))
                # Fall back to center crop if bbox is degenerate
                if bw < 10 or bh < 10:
                    bx, by, bw, bh = _center_crop_bbox(h, w)
            else:
                bx, by, bw, bh = _center_crop_bbox(h, w)

            # Process frames in this window
            prev_lip = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            for fi, frame in enumerate(win_frames):
                fh, fw = frame.shape[:2]
                # Crop face using detected bbox
                face_crop = frame[by : by + bh, bx : bx + bw]
                if face_crop.size == 0:
                    cx, cy, cw, ch = _center_crop_bbox(fh, fw)
                    face_crop = frame[cy : cy + ch, cx : cx + cw]

                face_resized = cv2.resize(
                    face_crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_LINEAR
                )
                srm_windows[w_idx, fi] = _apply_srm(face_resized)

                # Lip landmarks via FaceMesh
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mesh_res = face_mesh.process(frame_rgb)
                if mesh_res.multi_face_landmarks:
                    lms = mesh_res.multi_face_landmarks[0].landmark
                    # m_t: mouth openness ratio
                    m_t = _landmark_dist(lms[13], lms[14], fw, fh) / (
                        _landmark_dist(lms[10], lms[152], fw, fh) + 1e-6
                    )
                    # s_t: lip spread ratio
                    face_w = abs(lms[234].x - lms[454].x) * fw
                    s_t = _landmark_dist(lms[61], lms[291], fw, fh) / (face_w + 1e-6)
                    # r_t: m_t / s_t
                    r_t = m_t / (s_t + 1e-6)

                    lip_vec = np.array([m_t, s_t, r_t], dtype=np.float32)
                    lips_windows[w_idx, fi] = lip_vec
                    prev_lip = lip_vec
                else:
                    lips_windows[w_idx, fi] = prev_lip.copy()

    srm_windows = np.nan_to_num(srm_windows, nan=0.0, posinf=3.0, neginf=-3.0).astype(
        np.float32
    )
    lips_windows = np.nan_to_num(lips_windows, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32
    )

    return srm_windows, lips_windows, duration_sec, total_frames


def extract_sliding_audio_features(
    media_path: str,
    num_windows: int,
    window_sec: float = 1.0,
    stride_sec: float = 1.0,
) -> np.ndarray:
    """Extract MFCC features for all 1-second audio sliding windows.

    Returns
    -------
    np.ndarray
        Shape (num_windows, 13, 50), float32.
    """
    import librosa

    waveform = _load_audio(Path(media_path), sr=AUDIO_SR)
    if waveform is None or len(waveform) == 0:
        logger.warning("No audio found in %s; returning zero MFCCs", media_path)
        return np.zeros((num_windows, N_MFCC, MFCC_TIME_STEPS), dtype=np.float32)

    peak = np.max(np.abs(waveform))
    if peak > 0:
        waveform = waveform / peak

    window_samples = AUDIO_SAMPLES  # 16000 samples = 1 sec
    stride_samples = int(round(stride_sec * AUDIO_SR))

    mfcc_windows = np.zeros((num_windows, N_MFCC, MFCC_TIME_STEPS), dtype=np.float32)

    for w_idx in range(num_windows):
        start_samp = w_idx * stride_samples
        end_samp = start_samp + window_samples

        if start_samp >= len(waveform):
            chunk = np.zeros(window_samples, dtype=np.float32)
        elif end_samp > len(waveform):
            chunk = np.zeros(window_samples, dtype=np.float32)
            avail = len(waveform) - start_samp
            chunk[:avail] = waveform[start_samp:]
        else:
            chunk = waveform[start_samp:end_samp]

        # Fix length exactly
        chunk = _fix_length(chunk, target_length=window_samples)

        mfcc = librosa.feature.mfcc(
            y=chunk,
            sr=AUDIO_SR,
            n_mfcc=N_MFCC,
            n_fft=FFT_SIZE,
            hop_length=HOP_LENGTH,
            win_length=FFT_SIZE,
        )
        mfcc = _fix_time_steps(mfcc, target=MFCC_TIME_STEPS)

        mean = mfcc.mean(axis=1, keepdims=True)
        std = mfcc.std(axis=1, keepdims=True)
        mfcc = (mfcc - mean) / (std + 1e-8)
        mfcc_windows[w_idx] = np.nan_to_num(mfcc).astype(np.float32)

    return mfcc_windows


# ==============================================================================
# Full Video Deepfake Detector
# ==============================================================================

class DeepfakeDetector:
    """End-to-end Audio-Visual Deepfake Detector for 10–20 second videos.

    Supports:
    - Sliding window video and audio feature extraction.
    - FullAVModel forward inference.
    - Temporal segment analysis.
    - Video-level aggregation and RARV/RAFV/FARV/FAFV diagnosis.
    - Fallback / Mock mode for offline demonstration without weights.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = "checkpoints/best_model.pth",
        device: Optional[str] = None,
        mock_mode: bool = False,
        threshold: float = 0.5,
        threshold_v: float = 0.5,
        threshold_a: float = 0.5,
        fallback_to_mock: bool = True,
    ) -> None:
        self.threshold = threshold
        self.threshold_m = threshold
        self.threshold_v = threshold_v
        self.threshold_a = threshold_a
        self.mock_mode = mock_mode
        self.checkpoint_path = checkpoint_path
        self.fallback_to_mock = fallback_to_mock

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model: Optional[FullAVModel] = None

        if not self.mock_mode:
            self._load_or_init_model()

    def _load_or_init_model(self) -> None:
        """Load trained checkpoint weights or initialize model."""
        ckpt_file = Path(self.checkpoint_path) if self.checkpoint_path else None

        if ckpt_file and ckpt_file.exists():
            try:
                logger.info("Loading model checkpoint from %s", ckpt_file)
                checkpoint = torch.load(str(ckpt_file), map_location=self.device, weights_only=False)
                if not isinstance(checkpoint, dict):
                    raise ValueError("Checkpoint must be a dictionary object")

                state_dict = checkpoint.get("model_state_dict")
                if state_dict is None:
                    # Backward compatibility if raw state_dict was saved
                    state_dict = checkpoint

                saved_embed_dim = checkpoint.get("embed_dim", EMBED_DIM)
                if saved_embed_dim != EMBED_DIM:
                    raise ValueError(f"Incompatible embedding dimension: {saved_embed_dim} != {EMBED_DIM}")

                self.model = FullAVModel(embed_dim=EMBED_DIM)
                self.model.load_state_dict(state_dict)
                self.model.to(self.device)
                self.model.eval()

                # Load independent validation-derived thresholds per classifier head
                self.threshold_m = float(checkpoint.get("threshold_m", checkpoint.get("threshold", 0.5)))
                self.threshold_v = float(checkpoint.get("threshold_v", 0.5))
                self.threshold_a = float(checkpoint.get("threshold_a", 0.5))
                self.threshold = self.threshold_m

                logger.info(
                    "Model checkpoint loaded with per-head calibrated thresholds: multimodal=%.4f, visual=%.4f, audio=%.4f",
                    self.threshold_m, self.threshold_v, self.threshold_a,
                )
                return
            except Exception as exc:
                logger.warning("Failed to load checkpoint (%s): %s", ckpt_file, exc)
                if not self.fallback_to_mock:
                    raise

        if self.fallback_to_mock:
            logger.warning(
                "Checkpoint '%s' not found. Operating in MOCK/FALLBACK mode.",
                self.checkpoint_path,
            )
            self.mock_mode = True
        else:
            raise FileNotFoundError(
                f"Checkpoint file not found: {self.checkpoint_path}"
            )

    def predict(
        self,
        video_path: str,
        clip_name: Optional[str] = None,
        mock_mode: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Perform full-video sliding window inference.

        Parameters
        ----------
        video_path : str
            Path to the input video file (e.g. 10–20 second MP4).
        clip_name : Optional[str]
            Optional display name for the clip.
        mock_mode : Optional[bool]
            Override mock mode for this call.

        Returns
        -------
        Dict[str, Any]
            Inference response dictionary conforming to contracts.REQUIRED_PREDICT_KEYS.
        """
        start_time = time.time()
        video_p = Path(video_path)
        if not video_p.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        name = clip_name or video_p.name
        use_mock = self.mock_mode if mock_mode is None else mock_mode

        if use_mock:
            result = self._mock_predict(video_p, name, start_time)
        else:
            result = self._real_predict(video_p, name, start_time)

        # Assert contract shape and required keys
        assert_predict_payload(result)
        return result

    def _real_predict(
        self,
        video_p: Path,
        clip_name: str,
        start_time: float,
    ) -> Dict[str, Any]:
        """Execute real feature extraction and PyTorch inference."""
        t_feat_start = time.time()

        # 1. Extract sliding visual windows (25 fps, 1s window)
        srm_windows, lips_windows, duration_sec, total_frames = extract_sliding_video_features(
            str(video_p), window_sec=1.0, stride_sec=1.0
        )
        num_windows = srm_windows.shape[0]

        # 2. Extract sliding audio windows (16 kHz, 1s window)
        mfcc_windows = extract_sliding_audio_features(
            str(video_p), num_windows=num_windows, window_sec=1.0, stride_sec=1.0
        )

        t_feat_end = time.time()

        # 3. Batch forward pass through FullAVModel
        assert self.model is not None, "Model not initialized"
        srm_t = torch.from_numpy(srm_windows).to(self.device)
        lips_t = torch.from_numpy(lips_windows).to(self.device)
        mfcc_t = torch.from_numpy(mfcc_windows).to(self.device)

        with torch.no_grad():
            outputs = self.model(srm_t, lips_t, mfcc_t)
            probs_m = torch.sigmoid(outputs["logit_m"]).cpu().numpy().flatten()
            probs_v = torch.sigmoid(outputs["logit_v"]).cpu().numpy().flatten()
            probs_a = torch.sigmoid(outputs["logit_a"]).cpu().numpy().flatten()

        t_infer_end = time.time()

        # 4. Construct segment-level breakdown
        segments: List[Dict[str, Any]] = []
        for i in range(num_windows):
            p_m = float(probs_m[i])
            p_v = float(probs_v[i])
            p_a = float(probs_a[i])
            seg_pred = "FAKE" if p_m >= self.threshold else "REAL"

            segments.append({
                "segment_index": i + 1,
                "start_time": round(i * 1.0, 2),
                "end_time": round(min((i + 1) * 1.0, duration_sec), 2),
                "final_prob": round(p_m, 4),
                "visual_prob": round(p_v, 4),
                "audio_prob": round(p_a, 4),
                "prediction": seg_pred,
            })

        # 5. Video-level aggregation
        final_prob = float(np.mean(probs_m))
        visual_prob = float(np.mean(probs_v))
        audio_prob = float(np.mean(probs_a))

        overall_prediction = "FAKE" if final_prob >= self.threshold else "REAL"

        # Modality diagnosis using independent calibrated thresholds
        diagnosis = self._determine_diagnosis(
            visual_prob, audio_prob,
            threshold_v=self.threshold_v,
            threshold_a=self.threshold_a,
        )
        diagnosis_meta = DIAGNOSIS_DETAILS[diagnosis]

        elapsed_sec = max(t_infer_end - start_time, 1e-4)
        fps = round(total_frames / elapsed_sec, 2)
        latency_ms = round(elapsed_sec * 1000.0, 2)

        return {
            "status": "success",
            "clip_name": clip_name,
            "prediction": overall_prediction,
            "final_prob": round(final_prob, 4),
            "visual_prob": round(visual_prob, 4),
            "audio_prob": round(audio_prob, 4),
            "modality_diagnosis": diagnosis,
            "diagnosis_title": diagnosis_meta["title"],
            "diagnosis_description": diagnosis_meta["description"],
            "risk_level": diagnosis_meta["risk_level"],
            "inference_fps": fps,
            "latency_ms": latency_ms,
            "num_segments": num_windows,
            "segments": segments,
            "metadata": {
                "duration_sec": round(duration_sec, 2),
                "total_frames": total_frames,
                "threshold": self.threshold,
                "threshold_m": self.threshold_m,
                "threshold_v": self.threshold_v,
                "threshold_a": self.threshold_a,
                "is_mock": False,
                "feature_extraction_ms": round((t_feat_end - t_feat_start) * 1000, 2),
                "model_forward_ms": round((t_infer_end - t_feat_end) * 1000, 2),
            },
        }

    def _mock_predict(
        self,
        video_p: Path,
        clip_name: str,
        start_time: float,
    ) -> Dict[str, Any]:
        """Generate deterministic, realistic predictions for mock / demo mode."""
        # Inspect video duration if possible
        duration_sec = 10.0
        total_frames = 250
        try:
            cap = cv2.VideoCapture(str(video_p))
            if cap.isOpened():
                total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 25)
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                duration_sec = max(total_frames / fps, 1.0)
                cap.release()
        except Exception:
            pass

        num_windows = max(1, int(round(duration_sec)))

        # Determine category hint from filename if available
        name_lower = clip_name.lower()
        if "rarv" in name_lower or "real" in name_lower or "authentic" in name_lower:
            base_v, base_a = 0.08, 0.07
        elif "rafv" in name_lower or "faceswap" in name_lower:
            base_v, base_a = 0.92, 0.09
        elif "farv" in name_lower or "voiceclone" in name_lower:
            base_v, base_a = 0.11, 0.89
        elif "fafv" in name_lower or "deepfake" in name_lower or "fake" in name_lower:
            base_v, base_a = 0.94, 0.91
        else:
            # Deterministic pseudo-random seed from filename
            seed = sum(ord(c) for c in clip_name) % 100
            base_v = 0.15 if seed < 50 else 0.85
            base_a = 0.12 if seed % 2 == 0 else 0.88

        rng = np.random.RandomState(abs(hash(clip_name)) % (2**31 - 1))

        segments: List[Dict[str, Any]] = []
        seg_pm, seg_pv, seg_pa = [], [], []

        for i in range(num_windows):
            jitter_v = float(rng.normal(0, 0.03))
            jitter_a = float(rng.normal(0, 0.03))
            p_v = np.clip(base_v + jitter_v, 0.01, 0.99)
            p_a = np.clip(base_a + jitter_a, 0.01, 0.99)

            # Multimodal probability: logical OR combination (fake if either modality manipulated)
            p_m = float(np.clip(1.0 - (1.0 - p_v) * (1.0 - p_a), 0.01, 0.99))

            seg_pm.append(p_m)
            seg_pv.append(p_v)
            seg_pa.append(p_a)

            seg_pred = "FAKE" if p_m >= self.threshold else "REAL"
            segments.append({
                "segment_index": i + 1,
                "start_time": round(i * 1.0, 2),
                "end_time": round(min((i + 1) * 1.0, duration_sec), 2),
                "final_prob": round(float(p_m), 4),
                "visual_prob": round(float(p_v), 4),
                "audio_prob": round(float(p_a), 4),
                "prediction": seg_pred,
            })

        final_prob = float(np.mean(seg_pm))
        visual_prob = float(np.mean(seg_pv))
        audio_prob = float(np.mean(seg_pa))

        overall_prediction = "FAKE" if final_prob >= self.threshold else "REAL"
        diagnosis = self._determine_diagnosis(
            visual_prob,
            audio_prob,
            threshold_v=self.threshold_v,
            threshold_a=self.threshold_a,
        )
        diagnosis_meta = DIAGNOSIS_DETAILS[diagnosis]

        elapsed_sec = max(time.time() - start_time, 0.05)
        fps = round(total_frames / elapsed_sec, 2)
        latency_ms = round(elapsed_sec * 1000.0, 2)

        return {
            "status": "success",
            "clip_name": clip_name,
            "prediction": overall_prediction,
            "final_prob": round(final_prob, 4),
            "visual_prob": round(visual_prob, 4),
            "audio_prob": round(audio_prob, 4),
            "modality_diagnosis": diagnosis,
            "diagnosis_title": diagnosis_meta["title"],
            "diagnosis_description": diagnosis_meta["description"],
            "risk_level": diagnosis_meta["risk_level"],
            "inference_fps": fps,
            "latency_ms": latency_ms,
            "num_segments": num_windows,
            "segments": segments,
            "metadata": {
                "duration_sec": round(duration_sec, 2),
                "total_frames": total_frames,
                "threshold": self.threshold,
                "threshold_m": self.threshold_m,
                "threshold_v": self.threshold_v,
                "threshold_a": self.threshold_a,
                "is_mock": True,
            },
        }

    @staticmethod
    def _determine_diagnosis(
        visual_prob: float,
        audio_prob: float,
        threshold_v: float = 0.5,
        threshold_a: float = 0.5,
    ) -> str:
        """Determine modality diagnosis category from visual and audio scores using independent operating thresholds."""
        vis_fake = visual_prob >= threshold_v
        aud_fake = audio_prob >= threshold_a
        if aud_fake and vis_fake:
            return "FAFV"
        elif aud_fake and not vis_fake:
            return "FARV"
        elif not aud_fake and vis_fake:
            return "RAFV"
        else:
            return "RARV"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    detector = DeepfakeDetector(mock_mode=True)
    print("DeepfakeDetector initialized in mock mode.")
