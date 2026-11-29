"""
generate_demo_samples.py
────────────────────────
Generates 4 synthetic 10-second demo sample MP4/AVI clips for the UI demonstration:
1. sample_rarv_authentic.mp4 (RARV - Authentic)
2. sample_rafv_faceswap.mp4  (RAFV - Real Audio, Fake Visual)
3. sample_farv_voiceclone.mp4 (FARV - Fake Audio, Real Visual)
4. sample_fafv_deepfake.mp4  (FAFV - Fake Audio, Fake Visual)

Note: Synthetic data for demonstration purposes only.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = _REPO_ROOT / "demo_samples"
DEMO_DIR.mkdir(parents=True, exist_ok=True)

FPS = 25
DURATION_SEC = 10
TOTAL_FRAMES = FPS * DURATION_SEC  # 250 frames
WIDTH, HEIGHT = 320, 240
AUDIO_SR = 16000
TOTAL_SAMPLES = AUDIO_SR * DURATION_SEC


def generate_clip(clip_id: str, category: str, label: str) -> None:
    video_path = DEMO_DIR / clip_id
    wav_path = DEMO_DIR / f"{Path(clip_id).stem}.wav"

    print(f"Generating demo sample: {clip_id} ({category})...")

    # 1. Create Video
    # Use MP4V or MJPG codec
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, FPS, (WIDTH, HEIGHT))

    # Base colors for categories
    colors = {
        "RARV": (180, 210, 180),  # Soft natural green tint
        "RAFV": (180, 180, 220),  # Soft red tint
        "FARV": (220, 200, 180),  # Soft blue tint
        "FAFV": (210, 180, 210),  # Soft purple tint
    }
    bg_color = colors.get(category, (200, 200, 200))

    rng = np.random.RandomState(abs(hash(clip_id)) % (2**31 - 1))

    for frame_idx in range(TOTAL_FRAMES):
        frame = np.full((HEIGHT, WIDTH, 3), bg_color, dtype=np.uint8)

        # Draw simulated human face silhouette
        center_x = WIDTH // 2
        center_y = HEIGHT // 2 - 10
        # Face contour
        cv2.ellipse(frame, (center_x, center_y), (45, 60), 0, 0, 360, (210, 180, 160), -1)
        cv2.ellipse(frame, (center_x, center_y), (45, 60), 0, 0, 360, (140, 110, 90), 2)

        # Eyes
        eye_y = center_y - 12
        cv2.circle(frame, (center_x - 18, eye_y), 5, (255, 255, 255), -1)
        cv2.circle(frame, (center_x + 18, eye_y), 5, (255, 255, 255), -1)
        cv2.circle(frame, (center_x - 18, eye_y), 2, (50, 40, 30), -1)
        cv2.circle(frame, (center_x + 18, eye_y), 2, (50, 40, 30), -1)

        # Animated mouth (talking movement)
        mouth_open = int(8 + 6 * math.sin(frame_idx * 0.4))
        mouth_y = center_y + 25
        cv2.ellipse(frame, (center_x, mouth_y), (14, mouth_open), 0, 0, 360, (120, 60, 60), -1)

        # Add label text on video
        cv2.putText(
            frame,
            f"SAMPLE: {category}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (30, 30, 30),
            2,
        )
        time_sec = frame_idx / FPS
        cv2.putText(
            frame,
            f"Time: {time_sec:.1f}s / {DURATION_SEC}.0s",
            (10, HEIGHT - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (60, 60, 60),
            1,
        )

        # Add subtle noise or visual artifact for RAFV / FAFV
        if "F" in category[2:]:  # Fake Visual
            noise = rng.randint(0, 30, (HEIGHT, WIDTH, 3), dtype=np.uint8)
            frame = cv2.add(frame, noise)

        writer.write(frame)

    writer.release()

    # 2. Create Audio Track (.wav)
    t = np.linspace(0, DURATION_SEC, TOTAL_SAMPLES, endpoint=False)
    # Fundamental voice frequency around 150-200 Hz with formants
    base_freq = 180.0 if "R" in category[:2] else 280.0  # Real vs synthetic pitch
    audio_signal = 0.3 * np.sin(2 * np.pi * base_freq * t) + 0.15 * np.sin(2 * np.pi * (base_freq * 2) * t)

    # Modulate with speech-like envelope
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t)
    audio_signal = (audio_signal * envelope).astype(np.float32)

    sf.write(str(wav_path), audio_signal, AUDIO_SR)
    print(f"Generated {video_path} and {wav_path} successfully ({TOTAL_FRAMES} frames, {TOTAL_SAMPLES} samples).")


def main():
    samples = [
        ("sample_rarv_authentic.mp4", "RARV", "Authentic Interview"),
        ("sample_rafv_faceswap.mp4", "RAFV", "Face Reenactment"),
        ("sample_farv_voiceclone.mp4", "FARV", "Voice Clone"),
        ("sample_fafv_deepfake.mp4", "FAFV", "Multimodal Deepfake"),
    ]
    for clip_id, cat, label in samples:
        generate_clip(clip_id, cat, label)


if __name__ == "__main__":
    main()
