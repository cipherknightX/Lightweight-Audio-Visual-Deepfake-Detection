# AI AGENT ENGINEERING GUIDELINES & SYSTEM CONTRACT
**Project:** Lightweight Audio-Visual Deepfake Detection via Cross-Modality Regularization and Geometric Sync  
**Target Environment:** Python 3.10+, PyTorch 2.2+, CUDA 12.1 (6GB VRAM budget), OpenCV, MediaPipe 0.10+, Librosa 0.10+, Flask  
**Purpose:** Feed this file directly as system/project context to your AI coding agent before generating any code.

---

## 0. CRITICAL RULES FOR ALL AI AGENTS (DO NOT VIOLATE)
1. **NEVER alter function signatures, class names, tensor shapes, or JSON dictionary keys** defined in this document.
2. **NO Heavy Models:** Total trainable parameters of the combined network (`VisualEncoder` + `AudioEncoder` + `MultimodalFusionHead` + `AuxiliaryModalityHeads`) **MUST BE STRICTLY `< 4,000,000` (4.0M)**. Do not use ResNet-50, ViT, Wav2Vec2, HuBERT, or large transformers.
3. **Device Agnosticism:** Never hardcode `.cuda()` or `device="cuda"`. Always use `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
4. **Deterministic Shapes & Types:** All `.npy` cached features and tensor inputs/outputs must be `float32`. All ground-truth labels must be `int64` (for classification) or `float32` (for `BCEWithLogitsLoss`).
5. **No Silent Failures on Media Files:** Videos in FakeAVCeleb or live uploads may have missing frames, rotated faces, or silent audio tracks. Every extractor must handle edge cases gracefully without crashing.
6. **Relative Paths Only:** Never hardcode user-specific paths like `C:/Users/Girish/...`. Use `pathlib.Path` relative to the repository root.

---

## 1. LOCKED REPOSITORY STRUCTURE
Every team member must generate files strictly inside their designated folder and never modify another member's files during parallel development:

```text
av_deepfake_detector/
├── AGENTS_GUIDELINES.md          # THIS FILE (Read-only reference for AI agents)
├── contracts.py                  # Shared constants, shape assertions & label maps (DO NOT MODIFY)
├── requirements.txt              # Shared pinned dependencies
├── track1_visual/                # [MEMBER 1 ONLY]
│   ├── __init__.py
│   ├── video_extractor.py        # Video -> srm.npy [25, 3, 112, 112] & lips.npy [25, 3]
│   ├── visual_encoder.py         # VisualEncoder(nn.Module) -> f_v [B, 128]
│   └── build_visual_cache.py     # Batch FakeAVCeleb visual extraction + speaker-disjoint split
├── track2_audio_train/           # [MEMBER 2 ONLY]
│   ├── __init__.py
│   ├── audio_extractor.py        # Video/Audio -> mfcc.npy [13, 50]
│   ├── audio_fusion.py           # AudioEncoder, MultimodalFusionHead, AuxiliaryModalityHeads, FullAVModel
│   ├── losses.py                 # CompositeAVLoss (L_CE + 0.25*L_LCMR + 0.25*L_LWMR)
│   ├── dataset.py                # PyTorch Dataset loading cached .npy files
│   └── train.py                  # Training loop, validation, test metrics, model export
├── track3_demo_ui/               # [MEMBER 3 ONLY]
│   ├── __init__.py
│   ├── inference.py              # DeepfakeDetector class (supports mock_mode=True/False)
│   ├── app.py                    # Flask REST API (/predict, /samples, /predict_sample/<id>)
│   ├── templates/
│   │   └── index.html            # Single-page Demo UI
│   └── static/
│       ├── style.css
│       └── app.js
├── demo_samples/                 # 4 pre-verified sample clips (rarv.mp4, rafv.mp4, farv.mp4, fafv.mp4)
└── checkpoints/
    └── best_model.pth            # Saved state_dict + metadata from Track 2
```

---

## 2. FROZEN DATA, TENSOR & LABEL CONTRACT

### 2.1 Feature Tensor Specifications
| Feature Name | File Name | Numpy Dtype | Torch Dtype | Single Clip Shape | Batched Shape | Value Range / Normalization |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SRM Visual Residuals** | `srm.npy` | `np.float32` | `torch.float32` | `(25, 3, 112, 112)` | `(B, 25, 3, 112, 112)` | Channel-wise standardized / clamped `[-3.0, 3.0]` |
| **Lip Geometry** | `lips.npy` | `np.float32` | `torch.float32` | `(25, 3)` | `(B, 25, 3)` | Normalized ratios `[m_t, s_t, r_t]` |
| **Audio MFCCs** | `mfcc.npy` | `np.float32` | `torch.float32` | `(13, 50)` | `(B, 13, 50)` | Per-utterance mean-variance normalized |
| **Visual Embedding** | `f_v` | — | `torch.float32` | `(128,)` | `(B, 128)` | L2-normalized (`F.normalize(f_v, dim=-1)`) |
| **Audio Embedding** | `f_a` | — | `torch.float32` | `(128,)` | `(B, 128)` | L2-normalized (`F.normalize(f_a, dim=-1)`) |

### 2.2 FakeAVCeleb Ground-Truth Label Mapping
Every clip directory in the cache must contain a `meta.json` file with the following exact schema:
```json
{
  "clip_id": "id00012_00001",
  "speaker_id": "id00012",
  "category": "RAFV",
  "y_m": 1,
  "y_v": 1,
  "y_a": 0
}
```
* **RARV** (Real Audio, Real Video): `y_m = 0, y_v = 0, y_a = 0`
* **RAFV** (Real Audio, Fake Video): `y_m = 1, y_v = 1, y_a = 0`
* **FARV** (Fake Audio, Real Video): `y_m = 1, y_v = 0, y_a = 1`
* **FAFV** (Fake Audio, Fake Video): `y_m = 1, y_v = 1, y_a = 1`

---

## 3. EXACT MODULE INTERFACES (COPY THESE SIGNATURES VERBATIM)

### 3.1 Track 1 Interface (`track1_visual/`)
**File: `track1_visual/video_extractor.py`**
```python
def extract_visual_features(video_path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Extracts SRM noise residuals and MediaPipe lip geometry from a video file.
    
    Processing requirements:
    1. Read video at 25 FPS and sample T=25 consecutive frames (1.0 second).
       - If video has < 25 frames, repeat the last valid frame.
       - If video has > 25 frames, take the middle or first 25 frames consistently.
    2. Detect face bounding box per frame, crop face ROI, resize to 112x112.
       - Fallback: If face detection fails on frame t, reuse frame t-1 bbox; if frame 0 fails, center-crop.
    3. Apply 3 fixed (non-learnable) high-pass SRM kernels to each 112x112 frame -> shape (25, 3, 112, 112).
    4. Extract MediaPipe Face Mesh (468 landmarks) per frame and compute 3 metrics:
       - m_t = dist(landmark_13, landmark_14) / (dist(landmark_10, landmark_152) + 1e-6)
       - s_t = dist(landmark_61, landmark_291) / (face_width + 1e-6)
       - r_t = m_t / (s_t + 1e-6)
       -> shape (25, 3).
    
    Returns:
        srm: np.ndarray of shape (25, 3, 112, 112), dtype np.float32
        lips: np.ndarray of shape (25, 3), dtype np.float32
    """
```

**File: `track1_visual/visual_encoder.py`**
```python
class VisualEncoder(nn.Module):
    def __init__(self, embed_dim: int = 128, pretrained: bool = True):
        """
        Lightweight visual encoder using MobileNetV3-Small + Lip Geometry projection.
        Parameter budget: < 2,500,000 parameters.
        """
        super().__init__()

    def forward(self, srm: torch.Tensor, lips: torch.Tensor) -> torch.Tensor:
        """
        Args:
            srm: Tensor of shape [B, 25, 3, 112, 112], dtype float32
            lips: Tensor of shape [B, 25, 3], dtype float32
        Returns:
            f_v: L2-normalized Tensor of shape [B, 128], dtype float32
        """
```

---

### 3.2 Track 2 Interface (`track2_audio_train/`)
**File: `track2_audio_train/audio_extractor.py`**
```python
def extract_audio_features(media_path: str) -> np.ndarray:
    """
    Extracts mono 16kHz audio, trims leading silence, and computes 13x50 MFCCs.
    
    Processing requirements:
    1. Load audio from video (.mp4) or audio (.wav) at sr=16000, mono=True.
    2. Normalize waveform peak to [-1, 1] (if non-silent) and trim leading samples
       where abs(amplitude) < 5e-4 (shortcut prevention).
    3. Pad with zeros or truncate trimmed waveform to exact length 16000 samples (1.0 sec).
    4. Compute 13 MFCCs with n_fft=512, hop_length=320, win_length=512.
    5. Enforce exact output time dimension = 50 (slice [:50] or pad trailing edge to 50).
    
    Returns:
        mfcc: np.ndarray of shape (13, 50), dtype np.float32
    """
```

**File: `track2_audio_train/audio_fusion.py`**
```python
class AudioEncoder(nn.Module):
    def __init__(self, embed_dim: int = 128):
        """3-layer 1D-CNN + Global Average Pooling -> [B, 128]. Budget: < 600,000 params."""
        super().__init__()

    def forward(self, mfcc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mfcc: Tensor of shape [B, 13, 50], dtype float32
        Returns:
            f_a: L2-normalized Tensor of shape [B, 128], dtype float32
        """

class FullAVModel(nn.Module):
    def __init__(self, visual_encoder: nn.Module, embed_dim: int = 128):
        """
        Combines VisualEncoder, AudioEncoder, MultimodalFusionHead, and AuxiliaryModalityHeads.
        Total model parameters MUST be < 4,000,000.
        """
        super().__init__()

    def forward(
        self, srm: torch.Tensor, lips: torch.Tensor, mfcc: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        Returns dictionary with exact keys:
            "logit_m": Tensor [B, 1]  (fused multimodal raw logit)
            "logit_v": Tensor [B, 1]  (auxiliary visual-only raw logit)
            "logit_a": Tensor [B, 1]  (auxiliary audio-only raw logit)
            "f_v":     Tensor [B, 128] (L2-normalized visual embedding)
            "f_a":     Tensor [B, 128] (L2-normalized audio embedding)
        """
```

**Checkpoint Format (`checkpoints/best_model.pth`):**
When `train.py` saves `best_model.pth`, it must save a dictionary with these exact keys:
```python
torch.save({
    "model_state_dict": model.state_dict(),
    "embed_dim": 128,
    "threshold": 0.5,
    "val_auc": best_val_auc,
    "total_params": total_params
}, "checkpoints/best_model.pth")
```

---

### 3.3 Track 3 Interface (`track3_demo_ui/`)
**File: `track3_demo_ui/inference.py`**
```python
class DeepfakeDetector:
    def __init__(self, checkpoint_path: str = "checkpoints/best_model.pth", mock_mode: bool = True):
        """
        If mock_mode=True: Do not import Track 1/2 extractors or require best_model.pth.
        If mock_mode=False: Load VisualEncoder + FullAVModel from checkpoint_path in eval() mode.
        """

    def predict(self, video_path: str) -> dict:
        """
        Runs end-to-end prediction on a single .mp4 file and measures wall-clock FPS.
        MUST return a JSON-serializable dict with these exact keys and types:
        {
            "status": "success",
            "clip_name": str,
            "prediction": "REAL" | "FAKE",
            "final_prob": float,         # sigmoid(logit_m), rounded to 4 decimals
            "visual_prob": float,        # sigmoid(logit_v), rounded to 4 decimals
            "audio_prob": float,         # sigmoid(logit_a), rounded to 4 decimals
            "modality_diagnosis": str,   # e.g. "Authentic Audio & Video (RARV)" |
                                         #      "Visual Manipulation Detected (RAFV Pattern)" |
                                         #      "Audio Manipulation Detected (FARV Pattern)" |
                                         #      "Both Streams Manipulated (FAFV Pattern)"
            "inference_fps": float,      # 1.0 / elapsed_seconds (or frame-level FPS)
            "latency_ms": float          # elapsed_seconds * 1000
        }
        """
```

**Flask REST Endpoints (`track3_demo_ui/app.py`):**
* `GET /` -> Renders `index.html`.
* `POST /predict` -> Accepts `multipart/form-data` with field name `file` (`.mp4`). Saves to a temp file, calls `detector.predict(temp_path)`, deletes temp file in a `finally:` block, returns HTTP `200` JSON (or HTTP `400` with `{"status": "error", "message": "..."}`).
* `GET /samples` -> Returns JSON list of available demo clips in `demo_samples/`.
* `POST /predict_sample/<sample_id>` -> Runs `detector.predict(...)` on one of the 4 pre-packaged clips (`rarv`, `rafv`, `farv`, `fafv`) and returns the exact `/predict` JSON schema.

---

## 4. ANTI-BUG & MERGE PREVENTION CHECKLIST FOR AGENTS
Before finishing any file, the AI agent must verify:
1. **No `NaN` or `Inf` values:** Add `np.nan_to_num(..., nan=0.0, posinf=0.0, neginf=0.0)` at the end of `extract_visual_features` and `extract_audio_features`.
2. **Batch Size = 1 Safety:** `BatchNorm1d` crashes in `.train()` mode if `B == 1`. Ensure `DataLoader(..., drop_last=True)` is used during training, and `model.eval()` is always called during inference.
3. **Import Guardrails:** In `track3_demo_ui/inference.py`, only import `extract_visual_features`, `extract_audio_features`, `VisualEncoder`, and `FullAVModel` inside the `if not self.mock_mode:` branch so Member 3 can run Flask without needing MediaPipe or Librosa installed during UI testing.
4. **Standalone Self-Test Block:** Every `.py` file must end with an `if __name__ == "__main__":` block that runs a self-contained assertion test verifying tensor shapes, dtypes, and parameter counts.