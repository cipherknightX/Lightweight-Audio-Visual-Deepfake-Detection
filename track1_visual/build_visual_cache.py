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
from collections import Counter, defaultdict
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


UNKNOWN_IDENTITY = "UNKNOWN"


def is_known_identity(ident: Optional[str]) -> bool:
    """Checks whether an identity string represents a known, verified identity."""
    if not ident:
        return False
    clean = str(ident).strip().upper()
    return clean not in ("", UNKNOWN_IDENTITY, "UNKNOWN_DONOR", "NONE", "-", "N/A", "NULL")


def extract_identities_from_filename(filename_stem: str, directory_speaker: str) -> Optional[Tuple[str, str]]:
    """
    Attempts to extract (source_id, target_id) from filename tokens if present.
    Example patterns:
      - 'spk_A_spk_B_...' or 'id00109_id00234_...'
    Returns (donor_id, target_id) if two distinct identity patterns are detected, else None.
    """
    import re
    tokens = re.split(r"[_\-]", filename_stem)
    id_tokens = [t for t in tokens if re.match(r"^(id\d{4,6}|spk_\w+|speaker_\w+)$", t, re.IGNORECASE)]
    if len(id_tokens) >= 2 and id_tokens[0].lower() != id_tokens[1].lower():
        if id_tokens[0].lower() == directory_speaker.lower():
            return id_tokens[1], id_tokens[0]
        elif id_tokens[1].lower() == directory_speaker.lower():
            return id_tokens[0], id_tokens[1]
        else:
            return id_tokens[0], id_tokens[1]
    return None


def discover_clips_from_csv(csv_path: Path, dataset_root: Path) -> List[Dict[str, str]]:
    """
    Discover clips using a FakeAVCeleb metadata CSV file.
    Extracts clip path, source speaker ID, target speaker ID, manipulation category,
    and provenance verification status.
    """
    clips = []
    with open(csv_path, mode="r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cat_raw = (row.get("category") or row.get("type") or "").strip()
            cat = FOLDER_TO_CATEGORY.get(cat_raw, cat_raw.upper())
            if cat not in CATEGORY_TO_LABELS:
                continue

            source_raw = (row.get("source") or row.get("donor") or row.get("source_id") or "").strip()
            target_raw = (row.get("target") or row.get("target_id") or row.get("speaker_id") or "").strip()

            video_rel_path = (row.get("path") or row.get("filename") or row.get("video_path") or "").strip()
            video_full_path = dataset_root / video_rel_path

            if not video_full_path.exists():
                video_full_path = dataset_root / cat_raw / (target_raw or source_raw or "unknown") / Path(video_rel_path).name

            if cat == "RARV":
                # Authentic video: subject is both source and target
                target_id = target_raw or source_raw or "unknown"
                source_id = target_id
                donor_verified = True
            else:
                # Manipulated video: target is recipient, source is donor
                target_id = target_raw or "unknown"
                if is_known_identity(source_raw):
                    source_id = source_raw
                    donor_verified = True
                else:
                    source_id = UNKNOWN_IDENTITY
                    donor_verified = False

            clip_id = f"{target_id}_{Path(video_rel_path).stem}"
            clips.append({
                "video_path": str(video_full_path),
                "speaker_id": target_id,
                "source_id": source_id,
                "target_id": target_id,
                "donor_verified": donor_verified,
                "clip_id": clip_id,
                "category": cat,
            })

    logger.info("Discovered %d clips from metadata CSV %s", len(clips), csv_path.name)
    return clips


def discover_clips_from_directory(input_dir: Path) -> List[Dict[str, str]]:
    """
    Discover video clips and categories by traversing FakeAVCeleb directory hierarchy:
        input_dir/<Category>/.../<Speaker_ID>/<video>.mp4
    Supports:
      1. Standard FakeAVCeleb deep nesting: <Category>/<Ethnicity>/<Gender>/<Speaker_ID>/<video>.mp4
      2. Shallow hierarchy: <Category>/<Speaker_ID>/<video>.mp4

    Identity Provenance:
      - In authentic clips (RARV), the video subject is the sole speaker:
        source_id = speaker_id, target_id = speaker_id, donor_verified = True.
      - In manipulated clips (RAFV, FARV, FAFV), <Speaker_ID> is strictly the target (video subject).
        If the filename contains a distinguishable donor identity, it is extracted.
        Otherwise, donor identity cannot be assumed and is marked UNKNOWN (donor_verified = False).
    """
    clips = []
    for category_dir in sorted(input_dir.iterdir()):
        if not category_dir.is_dir():
            continue

        category = FOLDER_TO_CATEGORY.get(category_dir.name)
        if category is None:
            if category_dir.name.upper() in CATEGORY_TO_LABELS:
                category = category_dir.name.upper()
            else:
                continue

        video_files = sorted(list(category_dir.rglob("*.mp4")) + list(category_dir.rglob("*.avi")))
        for video_file in video_files:
            speaker_id = video_file.parent.name
            clip_id = f"{speaker_id}_{video_file.stem}"

            if category == "RARV":
                source_id = speaker_id
                target_id = speaker_id
                donor_verified = True
            else:
                target_id = speaker_id
                extracted = extract_identities_from_filename(video_file.stem, speaker_id)
                if extracted is not None:
                    source_id, target_id = extracted
                    donor_verified = True
                else:
                    source_id = UNKNOWN_IDENTITY
                    donor_verified = False

            clips.append({
                "video_path": str(video_file),
                "speaker_id": speaker_id,
                "source_id": source_id,
                "target_id": target_id,
                "donor_verified": donor_verified,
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


class DisjointnessReport(dict):
    """Structured report of split disjointness validation that evaluates truthy."""
    def __bool__(self) -> bool:
        return self.get("is_valid", False)


def validate_splits_disjointness(
    splits: Dict[str, List[str]],
    clip_to_source: Optional[Dict[str, str]] = None,
    clip_to_target: Optional[Dict[str, str]] = None,
    clip_to_category: Optional[Dict[str, str]] = None,
) -> DisjointnessReport:
    """
    Validates that:
    1. No clip ID appears in multiple splits.
    2. No known target ID appears in multiple splits.
    3. No known source ID appears in multiple splits.
    4. No known source appears as target in another split (zero cross-identity leakage).

    Rigorous Leakage Guarantees:
    - Distinguishes VERIFIED_SOURCE_TARGET_DISJOINT, TARGET_ONLY_DISJOINT, and VERIFIED_SPEAKER_DISJOINT.
    - Explicitly REFUSES to claim zero source-target leakage when manipulated clips have unverified donor identities.

    Raises AssertionError if any known identity leaks across splits.
    """
    train_clips = set(splits.get("train", []))
    val_clips = set(splits.get("val", []))
    test_clips = set(splits.get("test", []))
    all_clips = train_clips | val_clips | test_clips

    # 1. Clip-level disjointness
    assert len(train_clips & val_clips) == 0, f"Clip overlap between train and val: {train_clips & val_clips}"
    assert len(train_clips & test_clips) == 0, f"Clip overlap between train and test: {train_clips & test_clips}"
    assert len(val_clips & test_clips) == 0, f"Clip overlap between val and test: {val_clips & test_clips}"

    # 2. Target-level disjointness (only known targets)
    if clip_to_target:
        train_targets = {clip_to_target[c] for c in train_clips if c in clip_to_target and is_known_identity(clip_to_target[c])}
        val_targets = {clip_to_target[c] for c in val_clips if c in clip_to_target and is_known_identity(clip_to_target[c])}
        test_targets = {clip_to_target[c] for c in test_clips if c in clip_to_target and is_known_identity(clip_to_target[c])}

        assert len(train_targets & val_targets) == 0, f"Target identity leakage between train and val: {train_targets & val_targets}"
        assert len(train_targets & test_targets) == 0, f"Target identity leakage between train and test: {train_targets & test_targets}"
        assert len(val_targets & test_targets) == 0, f"Target identity leakage between val and test: {val_targets & test_targets}"

    # 3. Source-level disjointness (only known sources)
    if clip_to_source:
        train_sources = {clip_to_source[c] for c in train_clips if c in clip_to_source and is_known_identity(clip_to_source[c])}
        val_sources = {clip_to_source[c] for c in val_clips if c in clip_to_source and is_known_identity(clip_to_source[c])}
        test_sources = {clip_to_source[c] for c in test_clips if c in clip_to_source and is_known_identity(clip_to_source[c])}

        assert len(train_sources & val_sources) == 0, f"Source identity leakage between train and val: {train_sources & val_sources}"
        assert len(train_sources & test_sources) == 0, f"Source identity leakage between train and test: {train_sources & test_sources}"
        assert len(val_sources & test_sources) == 0, f"Source identity leakage between val and test: {val_sources & test_sources}"

        if clip_to_target:
            # Cross-leakage: source in one split appearing as target in another
            assert len(train_sources & val_targets) == 0, f"Train source leaked as val target: {train_sources & val_targets}"
            assert len(train_sources & test_targets) == 0, f"Train source leaked as test target: {train_sources & test_targets}"
            assert len(val_sources & test_targets) == 0, f"Val source leaked as test target: {val_sources & test_targets}"
            assert len(val_sources & train_targets) == 0, f"Val source leaked as train target: {val_sources & train_targets}"
            assert len(test_sources & train_targets) == 0, f"Test source leaked as train target: {test_sources & train_targets}"
            assert len(test_sources & val_targets) == 0, f"Test source leaked as val target: {test_sources & val_targets}"

    # Evaluate Provenance & Guarantee Level
    unknown_donors = [c for c in all_clips if clip_to_source and not is_known_identity(clip_to_source.get(c))]
    manip_clips = [c for c in all_clips if clip_to_category and clip_to_category.get(c) in ("RAFV", "FARV", "FAFV")]

    if len(manip_clips) == 0:
        disjointness_type = "VERIFIED_SPEAKER_DISJOINT"
        message = "All media clips are authentic single-speaker recordings. 100% verified speaker disjointness."
    elif len(unknown_donors) == 0:
        disjointness_type = "VERIFIED_SOURCE_TARGET_DISJOINT"
        message = "All manipulated clips have verified donor and target identities. 100% verified source-target disjointness (zero identity leakage)."
    else:
        disjointness_type = "TARGET_ONLY_DISJOINT"
        message = (
            f"Target/subject identities are verified 100% disjoint across splits. "
            f"However, donor identities are unknown/unverified for {len(unknown_donors)}/{len(all_clips)} clips. "
            f"Zero source-target leakage CANNOT be claimed because unverified donors could coincide with identities in other splits."
        )

    report = DisjointnessReport({
        "is_valid": True,
        "disjointness_type": disjointness_type,
        "message": message,
        "total_clips": len(all_clips),
        "unknown_donors_count": len(unknown_donors),
        "target_disjoint_verified": True,
        "source_disjoint_verified": len(unknown_donors) == 0,
    })

    if disjointness_type == "TARGET_ONLY_DISJOINT":
        logger.warning("SPLIT VALIDATION: %s", message)
    else:
        logger.info("SPLIT VALIDATION PASSED (%s): %s", disjointness_type, message)

    return report


def inspect_connected_components(clips: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    Inspects and diagnoses connected components of speaker identities across clips.

    Uses Disjoint Set Union (DSU) to connect verified source and target identities:
    - Real clips: source == target == speaker_id
    - Manipulated derivatives: source != target (e.g. face donor and base video)
    - Unverified/Unknown donors: Isolated as singletons; NEVER unioned together to avoid false clusters.

    Detects:
    - Giant connected components (>80% of clips).
    - Impossible split configurations (n_components < 3 or category starvation).
    - Per-component class distributions and confined categories.
    """
    parent: Dict[str, str] = {}

    def find(i: str) -> str:
        parent.setdefault(i, i)
        if parent[i] != i:
            parent[i] = find(parent[i])
        return parent[i]

    def union(i: str, j: str) -> None:
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    all_known_identities: Set[str] = set()
    for clip in clips:
        src = clip.get("source_id", "")
        tgt = clip.get("target_id", clip.get("speaker_id", ""))
        if is_known_identity(src):
            all_known_identities.add(src)
        if is_known_identity(tgt):
            all_known_identities.add(tgt)
        if is_known_identity(src) and is_known_identity(tgt):
            union(src, tgt)

    cluster_to_clips: Dict[str, List[str]] = defaultdict(list)
    cluster_to_identities: Dict[str, Set[str]] = defaultdict(set)
    cluster_to_categories: Dict[str, Counter] = defaultdict(Counter)

    for clip in clips:
        src = clip.get("source_id", "")
        tgt = clip.get("target_id", clip.get("speaker_id", ""))
        cat = clip.get("category", "RARV")
        c_id = clip["clip_id"]

        if is_known_identity(tgt):
            cluster = find(tgt)
            cluster_to_identities[cluster].add(tgt)
            if is_known_identity(src):
                cluster_to_identities[cluster].add(src)
        elif is_known_identity(src):
            cluster = find(src)
            cluster_to_identities[cluster].add(src)
        else:
            cluster = f"isolated_{c_id}"

        cluster_to_clips[cluster].append(c_id)
        cluster_to_categories[cluster][cat] += 1

    total_clips = len(clips)
    total_identities = len(all_known_identities)
    n_components = len(cluster_to_clips)

    # Sort components descending by clip count
    component_details = []
    for cluster_id, c_clips in sorted(cluster_to_clips.items(), key=lambda item: len(item[1]), reverse=True):
        c_idents = cluster_to_identities[cluster_id]
        clip_count = len(c_clips)
        ratio = clip_count / total_clips if total_clips > 0 else 0.0
        component_details.append({
            "root_identity": cluster_id,
            "clip_count": clip_count,
            "clip_percentage": round(ratio * 100, 2),
            "identity_count": len(c_idents),
            "identities": sorted(list(c_idents)),
            "category_distribution": dict(cluster_to_categories[cluster_id]),
        })

    largest_size = component_details[0]["clip_count"] if component_details else 0
    largest_ratio = (largest_size / total_clips) if total_clips > 0 else 0.0
    giant_component = (largest_ratio > 0.80) or (n_components < 3 and total_clips >= 3)

    # Detect confined categories (100% of a category locked in a single cluster)
    total_cat_counts = Counter(c.get("category", "RARV") for c in clips)
    confined_categories = {}
    for cat, total_c in total_cat_counts.items():
        for comp in component_details:
            if comp["category_distribution"].get(cat, 0) == total_c and total_c > 0:
                confined_categories[cat] = {
                    "cluster": comp["root_identity"],
                    "count": total_c,
                    "explanation": f"100% of {cat} clips ({total_c}) are confined to cluster '{comp['root_identity']}'.",
                }

    # Detect impossible split configurations
    impossible_split_reasons = []
    if n_components < 3 and total_clips >= 3:
        impossible_split_reasons.append(
            f"Only {n_components} connected component(s) exist for {total_clips} clips. "
            f"A 3-way disjoint split (train, val, test) mathematically requires at least 3 disjoint components."
        )
    if largest_ratio > 0.80:
        impossible_split_reasons.append(
            f"Giant component '{component_details[0]['root_identity']}' contains {largest_size}/{total_clips} clips ({largest_ratio*100:.1f}%). "
            f"It exceeds the 80% train allocation and prevents achieving the target 80/10/10 ratio without split distortion."
        )

    diagnostics = {
        "total_clips": total_clips,
        "total_identities": total_identities,
        "num_connected_components": n_components,
        "largest_component_size": largest_size,
        "largest_component_ratio": round(largest_ratio, 4),
        "giant_component_detected": giant_component,
        "confined_categories": confined_categories,
        "impossible_split_detected": len(impossible_split_reasons) > 0,
        "impossible_split_reasons": impossible_split_reasons,
        "components": component_details,
    }

    if giant_component:
        logger.warning(
            "GIANT CONNECTED COMPONENT DETECTED! The largest component contains %d/%d clips (%.1f%%). "
            "A standard 80/10/10 speaker-disjoint split cannot be achieved without split size distortion.",
            largest_size, total_clips, largest_ratio * 100,
        )
    if confined_categories:
        for cat, info in confined_categories.items():
            logger.warning("CATEGORY CONFINED TO SINGLE COMPONENT: %s", info["explanation"])
    if impossible_split_reasons:
        for r in impossible_split_reasons:
            logger.warning("IMPOSSIBLE SPLIT WARNING: %s", r)

    return diagnostics


def generate_speaker_disjoint_splits(
    clips: List[Dict[str, str]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Groups all clips by original source and target speaker identities (using connected
    components to link manipulated derivatives and base targets). Assigns entire
    connected identity clusters to train, val, or test splits to strictly prevent
    both source and target video/voice leakage.

    Features:
    - Guaranteed cluster integrity: all clips in an identity component stay together.
    - Category-aware bin packing: prioritizes distributing clips from all four categories
      (RARV, RAFV, FARV, FAFV) across splits where possible.
    - Reports split class distribution and detects missing categories per split.
    - Strictly runs validate_splits_disjointness.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Split ratios must sum to 1.0"

    diagnostics = inspect_connected_components(clips)
    n_components = diagnostics["num_connected_components"]
    total_clips = diagnostics["total_clips"]

    if n_components == 0:
        return {"train": [], "val": [], "test": []}

    parent: Dict[str, str] = {}

    def find(i: str) -> str:
        parent.setdefault(i, i)
        if parent[i] != i:
            parent[i] = find(parent[i])
        return parent[i]

    def union(i: str, j: str) -> None:
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    for clip in clips:
        src = clip.get("source_id", "")
        tgt = clip.get("target_id", clip.get("speaker_id", ""))
        if is_known_identity(src) and is_known_identity(tgt):
            union(src, tgt)

    cluster_to_clips: Dict[str, List[str]] = defaultdict(list)
    cluster_to_categories: Dict[str, Set[str]] = defaultdict(set)
    clip_to_source: Dict[str, str] = {}
    clip_to_target: Dict[str, str] = {}
    clip_to_category: Dict[str, str] = {}

    for clip in clips:
        src = clip.get("source_id", "")
        tgt = clip.get("target_id", clip.get("speaker_id", ""))
        cat = clip.get("category", "RARV")
        c_id = clip["clip_id"]

        if is_known_identity(tgt):
            cluster = find(tgt)
        elif is_known_identity(src):
            cluster = find(src)
        else:
            cluster = f"isolated_{c_id}"

        cluster_to_clips[cluster].append(c_id)
        cluster_to_categories[cluster].add(cat)
        clip_to_source[c_id] = src
        clip_to_target[c_id] = tgt
        clip_to_category[c_id] = cat

    splits: Dict[str, List[str]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    split_targets = {
        "train": total_clips * train_ratio,
        "val": total_clips * val_ratio,
        "test": total_clips * test_ratio,
    }
    split_counts = {"train": 0, "val": 0, "test": 0}
    split_cluster_counts = {"train": 0, "val": 0, "test": 0}
    split_categories: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}

    rng = np.random.RandomState(seed)
    cluster_keys = sorted(cluster_to_clips.keys())
    tie_breakers = {c: rng.rand() for c in cluster_keys}
    sorted_clusters = sorted(
        cluster_keys,
        key=lambda c: (len(cluster_to_clips[c]), tie_breakers[c]),
        reverse=True,
    )

    unassigned_clusters = set(sorted_clusters)
    dataset_categories = sorted(list({c.get("category", "RARV") for c in clips}))

    if n_components >= 3:
        # Phase 1: Category seeding for small splits (test and val)
        # Ensure test and val receive diverse categories without starving
        for target_split in ["test", "val"]:
            for cat in dataset_categories:
                if cat not in split_categories[target_split]:
                    # Find candidate unassigned cluster containing this category
                    candidates = [
                        c for c in unassigned_clusters
                        if cat in cluster_to_categories[c]
                    ]
                    if candidates:
                        # Pick smallest candidate cluster
                        best_candidate = min(candidates, key=lambda c: (len(cluster_to_clips[c]), tie_breakers[c]))
                        # Check that assigning won't grossly overshoot split target
                        c_len = len(cluster_to_clips[best_candidate])
                        if split_counts[target_split] == 0 or split_counts[target_split] + c_len <= max(2, split_targets[target_split] * 1.5):
                            splits[target_split].extend(cluster_to_clips[best_candidate])
                            split_counts[target_split] += c_len
                            split_cluster_counts[target_split] += 1
                            split_categories[target_split].update(cluster_to_categories[best_candidate])
                            unassigned_clusters.remove(best_candidate)

        # Ensure test and val each have at least 1 cluster if not yet assigned
        for target_split in ["test", "val"]:
            if split_cluster_counts[target_split] == 0 and unassigned_clusters:
                smallest = min(unassigned_clusters, key=lambda c: (len(cluster_to_clips[c]), tie_breakers[c]))
                splits[target_split].extend(cluster_to_clips[smallest])
                split_counts[target_split] += len(cluster_to_clips[smallest])
                split_cluster_counts[target_split] += 1
                split_categories[target_split].update(cluster_to_categories[smallest])
                unassigned_clusters.remove(smallest)

        # Phase 2: Greedy bin-packing for remaining clusters
        remaining_sorted = sorted(
            list(unassigned_clusters),
            key=lambda c: (len(cluster_to_clips[c]), tie_breakers[c]),
            reverse=True,
        )

        for c in remaining_sorted:
            c_clips = cluster_to_clips[c]
            c_len = len(c_clips)

            deficits = {
                s: split_targets[s] - split_counts[s]
                for s in ["train", "val", "test"]
            }
            best_split = max(deficits.keys(), key=lambda s: deficits[s])

            splits[best_split].extend(c_clips)
            split_counts[best_split] += c_len
            split_cluster_counts[best_split] += 1
            split_categories[best_split].update(cluster_to_categories[c])

    elif n_components == 2:
        splits["train"].extend(cluster_to_clips[sorted_clusters[0]])
        splits["val"].extend(cluster_to_clips[sorted_clusters[1]])
        split_cluster_counts["train"] += 1
        split_cluster_counts["val"] += 1
    else:
        splits["train"].extend(cluster_to_clips[sorted_clusters[0]])
        split_cluster_counts["train"] += 1

    # Class distributions per split
    split_class_distributions = {
        s: {cat: sum(1 for cid in splits[s] if clip_to_category.get(cid) == cat) for cat in ["RARV", "RAFV", "FARV", "FAFV"]}
        for s in ["train", "val", "test"]
    }

    # Missing category diagnostics
    missing_categories = {
        s: [cat for cat in dataset_categories if split_class_distributions[s].get(cat, 0) == 0]
        for s in ["train", "val", "test"]
    }
    for s, missing in missing_categories.items():
        if missing:
            logger.warning("Split '%s' is missing categories: %s (cluster constraints prevent allocation)", s, missing)

    # Validate disjointness for both sources and targets
    report = validate_splits_disjointness(
        splits,
        clip_to_source=clip_to_source,
        clip_to_target=clip_to_target,
        clip_to_category=clip_to_category,
    )

    logger.info(
        "Speaker-Disjoint Splits Generated (bin-packed):\n"
        "  Guarantee: %s\n"
        "  Train: %d clips (%d clusters, target %.1f) -> %s\n"
        "  Val:   %d clips (%d clusters, target %.1f) -> %s\n"
        "  Test:  %d clips (%d clusters, target %.1f) -> %s",
        report["disjointness_type"],
        len(splits["train"]), split_cluster_counts["train"], split_targets["train"], split_class_distributions["train"],
        len(splits["val"]), split_cluster_counts["val"], split_targets["val"], split_class_distributions["val"],
        len(splits["test"]), split_cluster_counts["test"], split_targets["test"], split_class_distributions["test"],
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
    parser.add_argument("--max-clips", type=int, default=None, help="Limit total number of clips to process")
    parser.add_argument("--max-per-cat", type=int, default=None, help="Limit number of clips to process per category")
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

    if args.max_per_cat:
        cat_grouped = defaultdict(list)
        for c in clips:
            if len(cat_grouped[c["category"]]) < args.max_per_cat:
                cat_grouped[c["category"]].append(c)
        clips = [c for c_list in cat_grouped.values() for c in c_list]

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
            # Save inside output cache directory as well as repo root
            splits_file_cache = output_dir / "splits.json"
            splits_file_root = Path(_REPO_ROOT) / "splits.json"
            with open(splits_file_cache, "w", encoding="utf-8") as f:
                json.dump(splits, f, indent=2)
            try:
                with open(splits_file_root, "w", encoding="utf-8") as f:
                    json.dump(splits, f, indent=2)
            except Exception:
                pass
            logger.info("Saved splits to %s and %s", splits_file_cache, splits_file_root)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

    if len(sys.argv) > 1:
        main()
    else:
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
