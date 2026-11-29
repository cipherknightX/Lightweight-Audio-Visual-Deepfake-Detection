# Lightweight Audio-Visual Deepfake Detection

A lightweight multimodal deepfake detection system that analyses both visual and audio streams to identify manipulated media.

## Project Overview

This system processes 10–20 second MP4 videos using a sliding-window approach (1-second windows) to detect:
- **Authentic Audio & Video (RARV)** — both streams genuine
- **Real Audio, Fake Video (RAFV)** — visual manipulation detected
- **Fake Audio, Real Video (FARV)** — audio manipulation detected
- **Fake Audio, Fake Video (FAFV)** — both streams manipulated

## Architecture

| Component | Description | Parameter Budget |
|-----------|-------------|-----------------|
| Visual Encoder | MobileNetV3-Small + SRM + Lip Geometry | < 2,500,000 |
| Audio Encoder | 3-layer 1D CNN + Global Avg Pool | < 600,000 |
| Fusion Head | Linear(256,128) → BN → ReLU → Dropout → Linear(128,1) | ~35,000 |
| **Total** | **Full AV Model** | **< 4,000,000** |

## Repository Structure

```
├── contracts.py                 # Frozen constants & shape assertions
├── requirements.txt             # Dependencies
├── colab_run.ipynb              # Colab GPU runner notebook
├── track1_visual/               # Visual feature extraction & encoder
├── track2_audio_train/          # Audio extraction, model, training
├── track3_demo_ui/              # Flask backend & demo interface
├── tests/                       # Pytest test suite
├── checkpoints/                 # Trained model weights
├── demo_samples/                # Pre-verified demo clips
└── docs/                        # Project documentation
```

## Quick Start

### 1. Local Setup (CPU Inference)

```bash
pip install -r requirements.txt
```

### 2. Run Demo (Mock Mode — No Trained Weights Required)

```bash
cd track3_demo_ui
python app.py --mock
```

Open `http://localhost:5000` and upload an MP4 video.

### 3. Training (Requires GPU via Google Colab)

1. Open `colab_run.ipynb` in Antigravity IDE.
2. Connect to a Colab GPU runtime.
3. Follow the notebook cells sequentially.

### 4. Run with Trained Weights

```bash
cd track3_demo_ui
python app.py --checkpoint ../checkpoints/best_model.pth
```

## Frozen Contracts

All tensor shapes and constants are defined in `contracts.py`:

- SRM features: `(25, 3, 112, 112)` float32
- Lip geometry: `(25, 3)` float32
- MFCC features: `(13, 50)` float32
- Embeddings: `(B, 128)` L2-normalized float32

## Development

```bash
# Run tests
pytest tests/ -v

# Run individual module self-tests
python track1_visual/video_extractor.py
python track2_audio_train/audio_extractor.py
```

## Status

See [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for current progress.
