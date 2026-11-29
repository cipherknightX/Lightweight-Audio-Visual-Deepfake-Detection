"""
build_visual_cache.py
─────────────────────
Batch extract visual and audio features from dataset directory and save as
cached .npy files. Generates source/speaker-disjoint train/val/test splits.

Features:
- Compatible with FakeAVCeleb directory structure and meta_data.csv manifests.
- Extracts synchronized visual (srm, lips) and audio (mfcc) for each 1.0-sec window.
- Incremental caching: Skips existing valid clips unless --overwrite is set.
- Source/Speaker-disjoint splitting (80/10/10) preventing identity & source leakage.
- Validates split disjointness before saving splits.json.

Output per clip:
    cached_features/<clip_id>/
    ├── srm.npy     (25, 3, 112, 112) float32
    ├── lips.npy    (25, 3) float32
    ├── mfcc.npy    (13, 50) float32
    └── meta.json   {clip_id, speaker_id, source_id, category, y_m, y_v, y_a}
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

# Ensure repo root is on sys.path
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

# FakeAVCeleb directory category mapping
FOLDER_TO_CATEGORY: Dict[str, str] = {
    "RealVideo-RealAudio": "RARV",
    "RealAudio-RealVideo": "RARV",
    "FakeVideo-RealAudio": "RAFV",
    "RealAudio-FakeVideo": "RAFV",
    "RealVideo-FakeAudio": "FARV",
    "FakeAudio-RealVideo": "FARV",
    "FakeVideo-FakeAudio": "FAFV",
    "FakeAudio-FakeVideo": "FAFV",
}


def discover_clips_from_csv(csv_path: Path, dataset_root: Path) -> List[Dict[str, str]]:
    """
    Discover clips using a FakeAVCeleb metadata CSV file.
    Extracts clip path, source speaker ID, and manipulation category.
    """
    clips = []
    with open(csv_path, mode="r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # FakeAVCeleb CSV typically has 'source', 'target', 'category', 'path'/filename
            cat_raw = row.get("category", "").strip()
            cat = FOLDER_TO_CATEGORY.get(cat_raw, cat_raw.upper())
            if cat not in CATEGORY_TO_LABELS:
                continue

            source_id = row.get("source", "").strip() or row.get("speaker_id", "").strip() or "unknown"
            video_rel_path = row.get("path", "") or row.get("filename", "")
            video_full_path = dataset_root / video_rel_path

            if not video_full_path.exists():
                # Try finding under category folder
                video_full_path = dataset_root / cat_raw / source_id / Path(video_rel_path).name

            clip_id = f"{source_id}_{Path(video_rel_path).stem}"
            clips.append({
                "video_path": str(video_full_path),
                "speaker_id": source_id,
                "source_id": source_id,
                "clip_id": clip_id,
                "category": cat,
            })

    logger.info("Discovered %d clips from metadata CSV %s", len(clips), csv_path.name)
    return clips


def discover_clips_from_directory(input_dir: Path) -> List[Dict[str, str]]:
    """
    Discover video clips and categories by traversing standard FakeAVCeleb directory hierarchy:
        input_dir/<Category>/<Speaker_ID>/<video>.mp4
    """
    clips = []
    for category_dir in sorted(input_dir.iterdir()):
        if not category_dir.is_dir():
            continue

        category = FOLDER_TO_CATEGORY.get(category_dir.name)
        if category is None:
            # Check if name is already category acronym
            if category_dir.name.upper() in CATEGORY_TO_LABELS:
                category = category_dir.name.upper()
            else:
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
                    "source_id": speaker_id,
                    "clip_id": clip_id,
                    "category": category,
                })

    logger.info("Discovered %d clips across directory structure at %s", len(clips), input_dir.name)
    return clips


def discover_dataset(input_dir: Path) -> List[Dict[str, str]]:
    """
    Automatically detects whether a metadata CSV exists in input_dir,
    falling back to directory traversal.
    """
    csv_candidates = list(input_dir.glob("*.csv"))
    if csv_candidates:
        logger.info("Found metadata CSV: %s", csv_candidates[0].name)
        clips = discover_clips_from_csv(csv_candidates[0], input_dir)
        if clips:
            return clips

    return discover_clips_from_directory(input_dir)


def validate_splits_disjointness(
    splits: Dict[str, List[str]],
    clip_to_source: Optional[Dict[str, str]] = None,
) -> bool:
    """
    Validates that:
    1. No clip ID appears in multiple splits.
    2. No source/speaker ID appears in multiple splits (if clip_to_source provided).

    Raises AssertionError if leakage is detected.
    """
    train_clips = set(splits.get("train", []))
    val_clips = set(splits.get("val", []))
    test_clips = set(splits.get("test", []))

    # 1. Clip-level disjointness
    assert len(train_clips & val_clips) == 0, f"Clip overlap between train and val: {train_clips & val_clips}"
    assert len(train_clips & test_clips) == 0, f"Clip overlap between train and test: {train_clips & test_clips}"
    assert len(val_clips & test_clips) == 0, f"Clip overlap between val and test: {val_clips & test_clips}"

    # 2. Source/Speaker-level disjointness
    if clip_to_source:
        train_sources = {clip_to_source[c] for c in train_clips if c in clip_to_source}
        val_sources = {clip_to_source[c] for c in val_clips if c in clip_to_source}
        test_sources = {clip_to_source[c] for c in test_clips if c in clip_to_source}

        assert len(train_sources & val_sources) == 0, (
            f"Speaker/Source leakage between train and val! Leaked IDs: {train_sources & val_sources}"
        )
        assert len(train_sources & test_sources) == 0, (
            f"Speaker/Source leakage between train and test! Leaked IDs: {train_sources & test_sources}"
        )
        assert len(val_sources & test_sources) == 0, (
            f"Speaker/Source leakage between val and test! Leaked IDs: {val_sources & test_sources}"
        )

    logger.info("Splits validation PASSED: Zero clip and zero source-identity leakage.")
    return True


def generate_speaker_disjoint_splits(
    clips: List[Dict[str, str]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Groups all clips by original source/speaker identity and assigns entire groups
    to train, val, or test splits. All manipulated derivatives of the same source
    remain strictly within the same split.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Split ratios must sum to 1.0"

    # Group by source_id
    source_to_clips: Dict[str, List[str]] = defaultdict(list)
    clip_to_source: Dict[str, str] = {}
    for clip in clips:
        src = clip.get("source_id", clip.get("speaker_id", "unknown"))
        c_id = clip["clip_id"]
        source_to_clips[src].append(c_id)
        clip_to_source[c_id] = src

    sources = sorted(source_to_clips.keys())
    rng = np.random.RandomState(seed)
    rng.shuffle(sources)

    n_sources = len(sources)
    if n_sources >= 3:
        n_train = max(1, int(round(n_sources * train_ratio)))
        n_val = max(1, int(round(n_sources * val_ratio)))
        # Ensure train, val, and test each receive at least 1 speaker
        if n_train + n_val >= n_sources:
            n_train = max(1, n_sources - 2)
            n_val = 1
    elif n_sources == 2:
        n_train = 1
        n_val = 1
    else:
        n_train = 1
        n_val = 0

    train_sources = sources[:n_train]
    val_sources = sources[n_train:n_train + n_val]
    test_sources = sources[n_train + n_val:]

    splits: Dict[str, List[str]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    for s in train_sources:
        splits["train"].extend(source_to_clips[s])
    for s in val_sources:
        splits["val"].extend(source_to_clips[s])
    for s in test_sources:
        splits["test"].extend(source_to_clips[s])

    # Validate disjointness
    validate_splits_disjointness(splits, clip_to_source)

    logger.info(
        "Speaker-Disjoint Splits Generated (seed=%d):\n"
        "  Train: %d clips (%d source identities)\n"
        "  Val:   %d clips (%d source identities)\n"
        "  Test:  %d clips (%d source identities)",
        seed,
        len(splits["train"]), len(train_sources),
        len(splits["val"]), len(val_sources),
        len(splits["test"]), len(test_sources),
    )
    return splits


def is_clip_cached(clip_dir: Path) -> bool:
    """Check if valid cached features already exist for this clip."""
    srm_p = clip_dir / "srm.npy"
    lips_p = clip_dir / "lips.npy"
    mfcc_p = clip_dir / "mfcc.npy"
    meta_p = clip_dir / "meta.json"

    if not (srm_p.exists() and lips_p.exists() and mfcc_p.exists() and meta_p.exists()):
        return False

    # Quick size/integrity check
    try:
        if srm_p.stat().st_size == 0 or lips_p.stat().st_size == 0 or mfcc_p.stat().st_size == 0:
            return False
        with open(meta_p, "r", encoding="utf-8") as f:
            json.load(f)
        return True
    except Exception:
        return False


def process_single_clip(
    video_path: str,
    output_dir: Path,
    clip_id: str,
    speaker_id: str,
    category: str,
    source_id: Optional[str] = None,
    overwrite: bool = False,
) -> bool:
    """
    Extracts and stores features for a single clip.
    Supports incremental caching: skips if already validly cached.
    """
    from track1_visual.video_extractor import extract_visual_features
    from track2_audio_train.audio_extractor import extract_audio_features

    clip_dir = output_dir / clip_id
    if not overwrite and is_clip_cached(clip_dir):
        logger.debug("Clip %s already cached, skipping.", clip_id)
        return True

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
            "source_id": source_id or speaker_id,
            "category": category,
            "y_m": labels["y_m"],
            "y_v": labels["y_v"],
            "y_a": labels["y_a"],
        }
        with open(str(clip_dir / "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        logger.info("Successfully cached clip: %s (%s)", clip_id, category)
        return True

    except Exception as e:
        logger.error("Failed to process clip %s from %s: %s", clip_id, video_path, e)
        return False


def main():
    parser = argparse.ArgumentParser(description="Build Audio-Visual feature cache")
    parser.add_argument("--input-dir", type=str, required=True, help="Path to raw dataset")
    parser.add_argument("--output-dir", type=str, default="cached_features", help="Path to output cache")
    parser.add_argument("--generate-splits", action="store_true", help="Generate speaker-disjoint splits.json")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing cache")
    parser.add_argument("--max-clips", type=int, default=None, help="Limit number of clips to process")
    parser.add_argument("--seed", type=int, default=42, help="Seed for splitting")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        logger.error("Input directory does not exist: %s", input_dir)
        return

    clips = discover_dataset(input_dir)
    if not clips:
        logger.error("No clips discovered in %s", input_dir)
        return

    if args.max_clips:
        clips = clips[:args.max_clips]

    success = 0
    for clip in clips:
        ok = process_single_clip(
            video_path=clip["video_path"],
            output_dir=output_dir,
            clip_id=clip["clip_id"],
            speaker_id=clip["speaker_id"],
            category=clip["category"],
            source_id=clip.get("source_id"),
            overwrite=args.overwrite,
        )
        if ok:
            success += 1

    logger.info("Caching complete: %d/%d successfully processed.", success, len(clips))

    if args.generate_splits:
        processed = [c for c in clips if is_clip_cached(output_dir / c["clip_id"])]
        if processed:
            splits = generate_speaker_disjoint_splits(processed, seed=args.seed)
            splits_file = Path(_REPO_ROOT) / "splits.json"
            with open(splits_file, "w", encoding="utf-8") as f:
                json.dump(splits, f, indent=2)
            logger.info("Saved splits to %s", splits_file)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

    print("Running build_visual_cache self-tests...")
    # Test speaker disjointness logic
    test_clips = []
    for i in range(60):
        src = f"speaker_{i // 6:02d}"
        cat = ["RARV", "RAFV", "FARV", "FAFV"][i % 4]
        test_clips.append({
            "video_path": f"/fake/{src}/{i}.mp4",
            "speaker_id": src,
            "source_id": src,
            "clip_id": f"{src}_{cat}_{i}",
            "category": cat,
        })

    splits = generate_speaker_disjoint_splits(test_clips, seed=42)
    assert len(splits["train"]) > 0
    assert len(splits["val"]) > 0
    assert len(splits["test"]) > 0

    clip_src_map = {c["clip_id"]: c["source_id"] for c in test_clips}
    assert validate_splits_disjointness(splits, clip_src_map)

    print("build_visual_cache self-tests PASSED.")
