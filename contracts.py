"""
contracts.py
Frozen system-wide constants, label definitions, and tensor shape assertions.
ALL team members and AI agents must import from this file rather than hardcoding shapes.
"""

from typing import Dict
import numpy as np
import torch

# ==========================================
# 1. FROZEN ARCHITECTURAL CONSTANTS
# ==========================================
MAX_TOTAL_PARAMS = 4_000_000
EMBED_DIM = 128

# Video / Visual Stream Constants
VIDEO_FPS = 25
NUM_FRAMES = 25
FACE_SIZE = 112
NUM_SRM_CHANNELS = 3
NUM_LIP_FEATURES = 3

# Audio Stream Constants
AUDIO_SR = 16000
AUDIO_SAMPLES = 16000
SILENCE_THRESHOLD = 5e-4
N_MFCC = 13
FFT_SIZE = 512
HOP_LENGTH = 320
MFCC_TIME_STEPS = 50

# Loss Weights (Review 1 Specification)
WEIGHT_CE = 1.0
WEIGHT_LCMR = 0.25
WEIGHT_LWMR = 0.25
CONTRASTIVE_MARGIN = 0.2

# ==========================================
# 2. LOCKED SHAPES
# ==========================================
SHAPE_SRM_SINGLE = (NUM_FRAMES, NUM_SRM_CHANNELS, FACE_SIZE, FACE_SIZE)   # (25, 3, 112, 112)
SHAPE_LIPS_SINGLE = (NUM_FRAMES, NUM_LIP_FEATURES)                      # (25, 3)
SHAPE_MFCC_SINGLE = (N_MFCC, MFCC_TIME_STEPS)                           # (13, 50)

# ==========================================
# 3. FAKEAVCELEB CATEGORY -> LABEL MAPPING
# ==========================================
CATEGORY_TO_LABELS: Dict[str, Dict[str, int]] = {
    "RARV": {"y_m": 0, "y_v": 0, "y_a": 0},
    "RAFV": {"y_m": 1, "y_v": 1, "y_a": 0},
    "FARV": {"y_m": 1, "y_v": 0, "y_a": 1},
    "FAFV": {"y_m": 1, "y_v": 1, "y_a": 1},
}

REQUIRED_PREDICT_KEYS = {
    "status",
    "clip_name",
    "prediction",
    "final_prob",
    "visual_prob",
    "audio_prob",
    "modality_diagnosis",
    "inference_fps",
    "latency_ms",
}


# ==========================================
# 4. VALIDATION HELPERS (CALL IN UNIT TESTS)
# ==========================================
def assert_single_clip_features(srm: np.ndarray, lips: np.ndarray, mfcc: np.ndarray) -> None:
    assert isinstance(srm, np.ndarray) and srm.dtype == np.float32, f"srm must be float32, got {type(srm)}/{getattr(srm, 'dtype', None)}"
    assert srm.shape == SHAPE_SRM_SINGLE, f"Expected srm shape {SHAPE_SRM_SINGLE}, got {srm.shape}"
    assert not np.isnan(srm).any(), "srm contains NaN values"

    assert isinstance(lips, np.ndarray) and lips.dtype == np.float32, f"lips must be float32, got {type(lips)}/{getattr(lips, 'dtype', None)}"
    assert lips.shape == SHAPE_LIPS_SINGLE, f"Expected lips shape {SHAPE_LIPS_SINGLE}, got {lips.shape}"
    assert not np.isnan(lips).any(), "lips contains NaN values"

    assert isinstance(mfcc, np.ndarray) and mfcc.dtype == np.float32, f"mfcc must be float32, got {type(mfcc)}/{getattr(mfcc, 'dtype', None)}"
    assert mfcc.shape == SHAPE_MFCC_SINGLE, f"Expected mfcc shape {SHAPE_MFCC_SINGLE}, got {mfcc.shape}"
    assert not np.isnan(mfcc).any(), "mfcc contains NaN values"


def assert_model_param_budget(model: torch.nn.Module) -> int:
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params < MAX_TOTAL_PARAMS, (
        f"Parameter budget exceeded! Got {total_params:,}, limit is {MAX_TOTAL_PARAMS:,}"
    )
    return total_params


def assert_predict_payload(payload: dict) -> None:
    missing = REQUIRED_PREDICT_KEYS - set(payload.keys())
    assert not missing, f"Missing required JSON keys in /predict payload: {missing}"
    assert payload["prediction"] in ("REAL", "FAKE"), f"Invalid prediction value: {payload['prediction']}"
