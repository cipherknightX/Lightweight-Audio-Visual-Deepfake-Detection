# Lightweight Audio-Visual Deepfake Detection

A lightweight multimodal deepfake detection system that analyses both visual and audio streams to identify manipulated media.

## Project Overview

This system processes 10–20 second MP4 videos using a sliding-window approach (1-second windows) to detect:
- **Authentic Audio & Video (RARV)** — both streams genuine
- **Real Audio, Fake Video (RAFV)** — visual manipulation detected
- **Fake Audio, Real Video (FARV)** — audio manipulation detected
- **Fake Audio, Fake Video (FAFV)** — both streams manipulated

## Architecture

| Component | Description | Parameter Budget | Actual Parameters |
|-----------|-------------|-----------------|-------------------|
| Visual Encoder | MobileNetV3-Small features + SRM (3ch) + Lip Geometry | < 2,500,000 | **1,118,144** (44.7%) |
| Audio Encoder | Compact 3-layer 1D CNN + Global Avg Pool | < 600,000 | **159,616** (26.6%) |
| Fusion & Aux Heads | Multimodal Head + Auxiliary Modality Heads | ~35,000 | **33,539** |
| **Total FullAVModel** | **Complete Multimodal Architecture** | **< 4,000,000** | **1,311,299** (32.8%) |

## Repository Structure

```
├── contracts.py                 # Frozen constants & shape assertions
├── requirements.txt             # Dependencies
├── colab_run.ipynb              # Colab GPU runner notebook (Drive sync, GPU check)
├── notebooks/
│   └── train_colab.ipynb        # Colab training notebook
├── track1_visual/
│   ├── video_extractor.py       # SRM filtering & lip geometry extraction
│   ├── visual_encoder.py        # Lightweight visual backbone (1.118M params)
│   └── build_visual_cache.py    # Disjoint dataset splitting & caching
├── track2_audio_train/
│   ├── audio_extractor.py       # 16kHz mono MFCC extraction (13x50)
│   ├── audio_fusion.py          # Audio encoder (159K params) & FullAVModel
│   ├── losses.py                # CompositeAVLoss (CE + LCMR + LWMR)
│   ├── dataset.py               # AVDeepfakeDataset & speaker-disjoint loader
│   └── train.py                 # AdamW / CosineAnnealing training engine
├── track3_demo_ui/
│   ├── app.py                   # Flask backend REST server
│   ├── inference.py             # 10–20s sliding-window inference pipeline
│   ├── templates/index.html     # Responsive demo web interface
│   └── static/                  # CSS styling & JavaScript client logic
├── demo_samples/                # Pre-loaded 10s demo video clips (RARV/RAFV/FARV/FAFV)
├── tests/                       # 87 automated unit & integration tests
├── checkpoints/                 # Model checkpoints (best_model.pth)
└── docs/
    └── PROJECT_STATUS.md        # Comprehensive project ledger
```

## Quick Start

### 1. Local Setup

```bash
pip install -r requirements.txt
```

### 2. Launch Local Web Application

```bash
python track3_demo_ui/app.py
```

Then open `http://127.0.0.1:5000` in your web browser. You can:
1. Click **"Analyze Sample"** on any of the 4 pre-loaded scenarios (RARV, RAFV, FARV, FAFV).
2. Or drag-and-drop any **10–20 second MP4 video** to receive:
   - Primary **REAL** or **FAKE** verdict with confidence score.
   - Separate **multimodal**, **visual**, and **audio** manipulation scores.
   - **Modality Diagnosis** with risk level and forensic explanation.
   - Interactive **second-by-second timeline** of manipulation scores.
   - Technical **performance diagnostics** (FPS, latency in ms).

### 3. Run Remote GPU Training (Google Colab)

1. Open `colab_run.ipynb` or `notebooks/train_colab.ipynb` inside Antigravity IDE using the official Google Colab extension.
2. Select a GPU runtime (e.g. NVIDIA T4).
3. Follow the notebook cells sequentially to mount Drive, pull latest repository code, run a smoke test, and execute full training with AdamW and `CompositeAVLoss`.
4. Export the resulting `checkpoints/best_model.pth` back to the repository.

### 4. Run Automated Test Suite

```bash
pytest tests/ -v
```
Currently passes **87/87 tests (100%)** with zero errors.
