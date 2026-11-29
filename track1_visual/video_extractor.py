"""
video_extractor.py
Extracts SRM noise residuals and MediaPipe lip geometry from a video file.

Returns:
    srm   – (25, 3, 112, 112) float32  SRM high-pass noise residuals per frame
    lips  – (25, 3)            float32  [mouth_openness, spread_ratio, m/s ratio]
"""

import sys
import logging
import tempfile
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import mediapipe as mp

# ---------------------------------------------------------------------------
# Repo-root on sys.path so `contracts` is importable
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import (
    VIDEO_FPS,
    NUM_FRAMES,
    FACE_SIZE,
    NUM_SRM_CHANNELS,
    NUM_LIP_FEATURES,
    SHAPE_SRM_SINGLE,
    SHAPE_LIPS_SINGLE,
)

logger = logging.getLogger(__name__)

# ===========================================================================
# Fixed SRM High-Pass Kernels
# ===========================================================================
# Kernel 1: 1st-order edge detector
SRM_KERNEL_1 = np.array(
    [
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, -1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ],
    dtype=np.float32,
)

# Kernel 2: 2nd-order Laplacian-like
SRM_KERNEL_2 = np.array(
    [
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, -4, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
    ],
    dtype=np.float32,
)

# Kernel 3: 3rd-order square
SRM_KERNEL_3 = (
    np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    )
    / 12.0
)

_SRM_KERNELS = [SRM_KERNEL_1, SRM_KERNEL_2, SRM_KERNEL_3]


# ===========================================================================
# Helper: Euclidean distance between two landmarks (pixel coords)
# ===========================================================================
def _landmark_dist(lm_a, lm_b, w: int, h: int) -> float:
    """Euclidean distance between two MediaPipe landmarks in pixel space."""
    ax, ay = lm_a.x * w, lm_a.y * h
    bx, by = lm_b.x * w, lm_b.y * h
    return float(np.sqrt((ax - bx) ** 2 + (ay - by) ** 2))


# ===========================================================================
# Helper: Center crop bounding box (fallback when face detection fails)
# ===========================================================================
def _center_crop_bbox(frame_h: int, frame_w: int) -> Tuple[int, int, int, int]:
    """Return (x, y, w, h) for a centre 60% crop of the frame."""
    crop_w = int(frame_w * 0.6)
    crop_h = int(frame_h * 0.6)
    x = (frame_w - crop_w) // 2
    y = (frame_h - crop_h) // 2
    return x, y, crop_w, crop_h


# ===========================================================================
# Helper: Apply SRM kernels to a single face crop
# ===========================================================================
def _apply_srm(face_bgr: np.ndarray) -> np.ndarray:
    """
    Apply 3 SRM kernels to a 112×112 BGR face.

    Parameters
    ----------
    face_bgr : (112, 112, 3) uint8 image

    Returns
    -------
    srm : (3, 112, 112) float32 – one channel per kernel, averaged across BGR.
    """
    face_f = face_bgr.astype(np.float32) / 255.0  # [0, 1]
    channels = []
    for kernel in _SRM_KERNELS:
        per_color = []
        for c in range(face_f.shape[2]):
            filtered = cv2.filter2D(face_f[:, :, c], -1, kernel)
            per_color.append(filtered)
        # Average across colour channels → single-channel noise residual
        avg = np.mean(per_color, axis=0)
        avg = np.clip(avg, -3.0, 3.0)
        channels.append(avg)
    return np.stack(channels, axis=0).astype(np.float32)  # (3, 112, 112)


# ===========================================================================
# Main extraction function
# ===========================================================================
def extract_visual_features(
    video_path: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract SRM noise residuals and lip geometry from a video.

    Parameters
    ----------
    video_path : str or Path
        Path to the input video file.

    Returns
    -------
    srm  : np.ndarray, shape (25, 3, 112, 112), float32
    lips : np.ndarray, shape (25, 3),            float32

    Raises
    ------
    FileNotFoundError  – if video_path does not exist.
    ValueError         – if OpenCV cannot open the video.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")

    # ------------------------------------------------------------------
    # 1. Read all available frames
    # ------------------------------------------------------------------
    raw_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        raw_frames.append(frame)
    cap.release()
    logger.info("Read %d raw frames from %s", len(raw_frames), video_path.name)

    # Edge case: zero frames
    if len(raw_frames) == 0:
        logger.warning("Zero frames decoded from %s – returning zero arrays", video_path)
        srm = np.zeros(SHAPE_SRM_SINGLE, dtype=np.float32)
        lips = np.zeros(SHAPE_LIPS_SINGLE, dtype=np.float32)
        return srm, lips

    # ------------------------------------------------------------------
    # 2. Sample exactly NUM_FRAMES (25) frames
    # ------------------------------------------------------------------
    if len(raw_frames) < NUM_FRAMES:
        # Pad by repeating last valid frame
        last = raw_frames[-1]
        while len(raw_frames) < NUM_FRAMES:
            raw_frames.append(last.copy())
    else:
        raw_frames = raw_frames[:NUM_FRAMES]

    frame_h, frame_w = raw_frames[0].shape[:2]
    logger.info("Frame size: %dx%d, sampled %d frames", frame_w, frame_h, len(raw_frames))

    # ------------------------------------------------------------------
    # 3. Face detection (MediaPipe Face Detection) for bounding boxes
    # ------------------------------------------------------------------
    face_det = mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.5
    )

    bboxes: list = []  # (x, y, w, h) in pixel coords
    for idx, frame in enumerate(raw_frames):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_det.process(rgb)
        if result.detections:
            det = result.detections[0]
            bb = det.location_data.relative_bounding_box
            x = max(0, int(bb.xmin * frame_w))
            y = max(0, int(bb.ymin * frame_h))
            w = min(int(bb.width * frame_w), frame_w - x)
            h = min(int(bb.height * frame_h), frame_h - y)
            if w > 0 and h > 0:
                bboxes.append((x, y, w, h))
            else:
                # Detection returned degenerate box → reuse or centre crop
                if bboxes:
                    bboxes.append(bboxes[-1])
                else:
                    bboxes.append(_center_crop_bbox(frame_h, frame_w))
        else:
            # No detection → reuse previous or centre crop
            if bboxes:
                bboxes.append(bboxes[-1])
            else:
                bboxes.append(_center_crop_bbox(frame_h, frame_w))

    face_det.close()

    # ------------------------------------------------------------------
    # 4–5. Crop → resize → SRM
    # ------------------------------------------------------------------
    srm_list: list = []
    for idx, frame in enumerate(raw_frames):
        x, y, w, h = bboxes[idx]
        face_crop = frame[y : y + h, x : x + w]
        # Safety: if crop is empty somehow, use centre crop
        if face_crop.size == 0:
            cx, cy, cw, ch = _center_crop_bbox(frame_h, frame_w)
            face_crop = frame[cy : cy + ch, cx : cx + cw]
        face_resized = cv2.resize(
            face_crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_LINEAR
        )
        srm_list.append(_apply_srm(face_resized))

    srm = np.stack(srm_list, axis=0).astype(np.float32)  # (25, 3, 112, 112)

    # ------------------------------------------------------------------
    # 6. Lip geometry via MediaPipe Face Mesh (468+ landmarks)
    # ------------------------------------------------------------------
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )

    lips_list: list = []
    prev_lip = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    for idx, frame in enumerate(raw_frames):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)
        if result.multi_face_landmarks:
            lms = result.multi_face_landmarks[0].landmark
            img_w, img_h = frame.shape[1], frame.shape[0]

            # m_t: mouth openness ratio
            m_t = _landmark_dist(lms[13], lms[14], img_w, img_h) / (
                _landmark_dist(lms[10], lms[152], img_w, img_h) + 1e-6
            )

            # s_t: lip spread ratio
            face_width = abs(lms[234].x - lms[454].x) * img_w
            s_t = _landmark_dist(lms[61], lms[291], img_w, img_h) / (
                face_width + 1e-6
            )

            # r_t: m / s
            r_t = m_t / (s_t + 1e-6)

            lip_vec = np.array([m_t, s_t, r_t], dtype=np.float32)
            lips_list.append(lip_vec)
            prev_lip = lip_vec
        else:
            # Reuse previous frame values
            lips_list.append(prev_lip.copy())

    face_mesh.close()

    lips = np.stack(lips_list, axis=0).astype(np.float32)  # (25, 3)

    # ------------------------------------------------------------------
    # 7–8. NaN safety
    # ------------------------------------------------------------------
    srm = np.nan_to_num(srm, nan=0.0, posinf=3.0, neginf=-3.0).astype(np.float32)
    lips = np.nan_to_num(lips, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # ------------------------------------------------------------------
    # 9. Shape / dtype assertions
    # ------------------------------------------------------------------
    assert srm.shape == SHAPE_SRM_SINGLE, (
        f"SRM shape mismatch: expected {SHAPE_SRM_SINGLE}, got {srm.shape}"
    )
    assert lips.shape == SHAPE_LIPS_SINGLE, (
        f"Lips shape mismatch: expected {SHAPE_LIPS_SINGLE}, got {lips.shape}"
    )
    assert srm.dtype == np.float32, f"SRM dtype must be float32, got {srm.dtype}"
    assert lips.dtype == np.float32, f"Lips dtype must be float32, got {lips.dtype}"

    logger.info(
        "Visual features extracted  srm=%s  lips=%s", srm.shape, lips.shape
    )
    return srm, lips


# ===========================================================================
# Self-test
# ===========================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

    # 1. Create a synthetic test video (10 frames, 320x240, random pixels)
    tmp_dir = Path(tempfile.gettempdir())
    tmp_video = tmp_dir / "test_video_extractor.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(tmp_video), fourcc, VIDEO_FPS, (320, 240))
    rng = np.random.RandomState(42)
    for _ in range(10):
        frame = rng.randint(0, 256, (240, 320, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    logger.info("Wrote synthetic test video to %s", tmp_video)

    # 2. Extract features
    srm, lips = extract_visual_features(str(tmp_video))

    # 3. Assert shapes and dtypes
    assert srm.shape == SHAPE_SRM_SINGLE, f"SRM shape {srm.shape} != {SHAPE_SRM_SINGLE}"
    assert lips.shape == SHAPE_LIPS_SINGLE, f"Lips shape {lips.shape} != {SHAPE_LIPS_SINGLE}"
    assert srm.dtype == np.float32, f"SRM dtype {srm.dtype} != float32"
    assert lips.dtype == np.float32, f"Lips dtype {lips.dtype} != float32"
    assert not np.isnan(srm).any(), "SRM contains NaN"
    assert not np.isnan(lips).any(), "Lips contains NaN"

    # 4. Print PASS
    print(f"PASS  srm={srm.shape}  lips={lips.shape}")

    # 5. Clean up
    try:
        tmp_video.unlink()
        logger.info("Cleaned up %s", tmp_video)
    except OSError:
        pass
