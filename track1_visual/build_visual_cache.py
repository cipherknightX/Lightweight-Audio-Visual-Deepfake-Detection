"""
build_visual_cache.py
Batch extract visual and audio features from a dataset directory and save as
cached .npy files. Also supports creating speaker-disjoint train/val/test splits.

This script processes videos from the FakeAVCeleb dataset (or any directory
organized with the expected structure) and stores per-clip cached features.

Usage:
    python track1_visual/build_visual_cache.py \
        --input-dir /path/to/dataset \
        --output-dir cached_features \
        --generate-splits

Expected input structure (FakeAVCeleb):
    dataset_root/
    ├── RealVideo-RealAudio/     (RARV)
    │   └── <speaker_id>/
    │       └── <clip>.mp4
    ├── RealVideo-FakeAudio/     (FARV)
    │   └── ...
    ├── FakeVideo-RealAudio/     (RAFV)
    │   └── ...
    └── FakeVideo-FakeAudio/     (FAFV)
        └── ...

Output per clip:
    cached_features/<clip_id>/
    ├── srm.npy     (25, 3, 112, 112) float32
    ├── lips.npy    (25, 3) float32
    ├── mfcc.npy    (13, 50) float32
    └── meta.json   {clip_id, speaker_id, category, y_m, y_v, y_a}
"""

import sys
import json
import logging
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np

# Repo root
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import (
    CATEGORY_TO_LABELS,
    SHAPE_SRM_SINGLE,
    SHAPE_LIPS_SINGLE,
    SHAPE_MFCC_SINGLE,
)

logger = logging.getLogger(__name__)

# Mapping from FakeAVCeleb folder names to our category codes
FOLDER_TO_CATEGORY = {
    "RealVideo-RealAudio": "RARV",
    "RealAudio-RealVideo": "RARV",
    "FakeVideo-RealAudio": "RAFV",
    "RealAudio-FakeVideo": "RAFV",
    "RealVideo-FakeAudio": "FARV",
    "FakeAudio-RealVideo": "FARV",
    "FakeVideo-FakeAudio": "FAFV",
    "FakeAudio-FakeVideo": "FAFV",
}


def discover_clips(input_dir: Path) -> list:
    """
    Discover video clips and their categories from the dataset directory.

    Returns a list of dicts with keys: video_path, speaker_id, clip_id, category.
    """
    clips = []

    for category_dir in sorted(input_dir.iterdir()):
        if not category_dir.is_dir():
            continue

        category = FOLDER_TO_CATEGORY.get(category_dir.name)
        if category is None:
            logger.warning("Unknown category directory: %s", category_dir.name)
            continue

        for speaker_dir in sorted(category_dir.iterdir()):
            if not speaker_dir.is_dir():
                continue
            speaker_id = speaker_dir.name

            for video_file in sorted(speaker_dir.glob("*.mp4")):
                clip_id = f"{speaker_id}_{video_file.stem}"
                clips.append({
                    "video_path": str(video_file),
                    "speaker_id": speaker_id,
                    "clip_id": clip_id,
                    "category": category,
                })

    logger.info("Discovered %d clips across %d categories",
                len(clips), len(set(c["category"] for c in clips)))
    return clips


def generate_speaker_disjoint_splits(
    clips: list,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict:
    """
    Create speaker-disjoint train/val/test splits.

    No speaker appears in more than one split. The splits are balanced
    by assigning speakers (not clips) to splits.

    Returns:
        dict with keys "train", "val", "test", each a list of clip_ids.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    # Group speakers
    speaker_clips = defaultdict(list)
    for clip in clips:
        speaker_clips[clip["speaker_id"]].append(clip["clip_id"])

    speakers = sorted(speaker_clips.keys())
    rng = np.random.RandomState(seed)
    rng.shuffle(speakers)

    n_speakers = len(speakers)
    n_train = max(1, int(n_speakers * train_ratio))
    n_val = max(1, int(n_speakers * val_ratio))

    train_speakers = speakers[:n_train]
    val_speakers = speakers[n_train:n_train + n_val]
    test_speakers = speakers[n_train + n_val:]

    splits = {
        "train": [],
        "val": [],
        "test": [],
    }

    for sp in train_speakers:
        splits["train"].extend(speaker_clips[sp])
    for sp in val_speakers:
        splits["val"].extend(speaker_clips[sp])
    for sp in test_speakers:
        splits["test"].extend(speaker_clips[sp])

    logger.info(
        "Split: %d train (%d speakers), %d val (%d speakers), %d test (%d speakers)",
        len(splits["train"]), len(train_speakers),
        len(splits["val"]), len(val_speakers),
        len(splits["test"]), len(test_speakers),
    )

    return splits


def process_single_clip(video_path: str, output_dir: Path, clip_id: str,
                        speaker_id: str, category: str) -> bool:
    """
    Extract features from a single clip and save to output_dir.

    Returns True on success, False on failure.
    """
    # Lazy imports to avoid loading heavy libraries at module level
    from track1_visual.video_extractor import extract_visual_features
    from track2_audio_train.audio_extractor import extract_audio_features

    clip_dir = output_dir / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Visual features
        srm, lips = extract_visual_features(video_path)
        np.save(str(clip_dir / "srm.npy"), srm)
        np.save(str(clip_dir / "lips.npy"), lips)

        # Audio features
        mfcc = extract_audio_features(video_path)
        np.save(str(clip_dir / "mfcc.npy"), mfcc)

        # Metadata
        labels = CATEGORY_TO_LABELS[category]
        meta = {
            "clip_id": clip_id,
            "speaker_id": speaker_id,
            "category": category,
            "y_m": labels["y_m"],
            "y_v": labels["y_v"],
            "y_a": labels["y_a"],
        }
        with open(str(clip_dir / "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        logger.info("Processed: %s (%s)", clip_id, category)
        return True

    except Exception as e:
        logger.error("Failed to process %s: %s", clip_id, e)
        return False


def main():
    parser = argparse.ArgumentParser(description="Build visual/audio feature cache")
    parser.add_argument("--input-dir", type=str, required=True,
                        help="Root directory of the dataset")
    parser.add_argument("--output-dir", type=str, default="cached_features",
                        help="Output directory for cached features")
    parser.add_argument("--generate-splits", action="store_true",
                        help="Generate speaker-disjoint splits.json")
    parser.add_argument("--max-clips", type=int, default=None,
                        help="Max clips to process (for testing)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        logger.error("Input directory does not exist: %s", input_dir)
        return

    # Discover clips
    clips = discover_clips(input_dir)
    if not clips:
        logger.error("No clips found in %s", input_dir)
        return

    if args.max_clips:
        clips = clips[:args.max_clips]
        logger.info("Limiting to %d clips", len(clips))

    # Process clips
    success, fail = 0, 0
    for clip in clips:
        ok = process_single_clip(
            clip["video_path"], output_dir,
            clip["clip_id"], clip["speaker_id"], clip["category"]
        )
        if ok:
            success += 1
        else:
            fail += 1

    logger.info("Done: %d succeeded, %d failed out of %d total", success, fail, len(clips))

    # Generate splits
    if args.generate_splits:
        processed_clips = [c for c in clips if (output_dir / c["clip_id"] / "meta.json").exists()]
        if processed_clips:
            splits = generate_speaker_disjoint_splits(processed_clips, seed=args.seed)
            splits_path = Path(_REPO_ROOT) / "splits.json"
            with open(str(splits_path), "w") as f:
                json.dump(splits, f, indent=2)
            logger.info("Splits saved to %s", splits_path)
        else:
            logger.warning("No successfully processed clips — splits not generated")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )

    # Quick self-test: verify the split logic with synthetic data
    print("Self-test: speaker-disjoint split logic...")
    fake_clips = []
    for i in range(50):
        speaker = f"spk_{i // 5:03d}"
        fake_clips.append({
            "video_path": f"/fake/{speaker}/clip_{i}.mp4",
            "speaker_id": speaker,
            "clip_id": f"{speaker}_clip_{i}",
            "category": ["RARV", "RAFV", "FARV", "FAFV"][i % 4],
        })

    splits = generate_speaker_disjoint_splits(fake_clips)

    # Verify no speaker overlap
    train_speakers = set(c.split("_clip_")[0] for c in splits["train"])
    val_speakers = set(c.split("_clip_")[0] for c in splits["val"])
    test_speakers = set(c.split("_clip_")[0] for c in splits["test"])

    assert len(train_speakers & val_speakers) == 0, "Speaker overlap between train and val!"
    assert len(train_speakers & test_speakers) == 0, "Speaker overlap between train and test!"
    assert len(val_speakers & test_speakers) == 0, "Speaker overlap between val and test!"

    total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
    assert total == 50, f"Expected 50 total clips, got {total}"

    print(f"PASS  train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    print("      Speaker disjoint: verified (zero overlap)")
