"""
tests/test_smoke_test.py
────────────────────────
Unit tests for the small-data smoke test and cache verification engine.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import (
    AUDIO_SR,
    SHAPE_LIPS_SINGLE,
    SHAPE_MFCC_SINGLE,
    SHAPE_SRM_SINGLE,
    VIDEO_FPS,
)
from track1_visual.dataset_smoke_test import (
    inspect_dataset_structure,
    run_dataset_smoke_test,
    verify_cached_features,
)


@pytest.fixture
def mock_raw_dataset(tmp_path):
    """Creates a miniature mock dataset with genuine MP4 files across 4 categories."""
    ds_root = tmp_path / "mock_fakeav"
    categories = ["RealVideo-RealAudio", "FakeVideo-RealAudio", "RealVideo-FakeAudio", "FakeVideo-FakeAudio"]
    fps = VIDEO_FPS
    num_frames = 25
    width, height = 160, 120

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")

    for cat in categories:
        for spk_idx in range(2):
            spk_id = f"spk_{cat.replace('-', '_')}_{spk_idx}"
            spk_dir = ds_root / cat / spk_id
            spk_dir.mkdir(parents=True, exist_ok=True)
            vid_p = spk_dir / f"clip_{spk_idx}.mp4"

            writer = cv2.VideoWriter(str(vid_p), fourcc, fps, (width, height))
            for _ in range(num_frames):
                frame = np.ones((height, width, 3), dtype=np.uint8) * 100
                cv2.circle(frame, (width // 2, height // 2), 20, (200, 180, 160), -1)
                writer.write(frame)
            writer.release()
            cv2.destroyAllWindows()

            # Companion audio for video
            wav_p = spk_dir / f"clip_{spk_idx}.wav"
            audio_data = np.random.randn(AUDIO_SR).astype(np.float32) * 0.05
            sf.write(str(wav_p), audio_data, AUDIO_SR)

    return ds_root


class TestDatasetSmokeTest:
    """Verifies dataset inspection, bounded sampling, and cache verification."""

    def test_inspect_dataset_structure_success(self, mock_raw_dataset):
        insp = inspect_dataset_structure(mock_raw_dataset)
        assert insp["total_clips"] == 8  # 4 categories * 2 speakers * 1 clip
        assert len(insp["category_counts"]) == 4
        assert insp["category_counts"]["RARV"] == 2
        assert insp["category_counts"]["RAFV"] == 2
        assert insp["category_counts"]["FARV"] == 2
        assert insp["category_counts"]["FAFV"] == 2
        assert insp["num_connected_components"] > 0
        assert not insp["giant_component_detected"]
        assert "TARGET_ONLY_DISJOINT" in insp["leakage_guarantee_level"]

    def test_missing_dataset_dir_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            inspect_dataset_structure(Path("non_existent_raw_dir_12345"))

    def test_inspect_only_flag_does_not_extract(self, mock_raw_dataset, tmp_path):
        out_cache = tmp_path / "inspect_only_out"
        res = run_dataset_smoke_test(
            dataset_dir=mock_raw_dataset,
            output_dir=out_cache,
            sample_limit_per_cat=1,
            inspect_only=True,
        )
        assert res["total_clips"] == 8
        assert not out_cache.exists() or len(list(out_cache.iterdir())) == 0

    def test_bounded_smoke_test_execution_and_verification(self, mock_raw_dataset, tmp_path):
        out_cache = tmp_path / "smoke_cache_out"
        summary = run_dataset_smoke_test(
            dataset_dir=mock_raw_dataset,
            output_dir=out_cache,
            sample_limit_per_cat=1,  # Strictly bounded to at most 1 clip per category
            inspect_only=False,
            seed=42,
        )
        assert summary["status"] == "success"
        assert summary["total_cached_clips"] == 4  # exactly 1 per category * 4 categories
        assert summary["forward_probe_passed"] is True
        assert (out_cache / "splits.json").exists()

        # Check that exactly 4 clip directories exist
        clip_dirs = [d for d in out_cache.iterdir() if d.is_dir()]
        assert len(clip_dirs) == 4

        # Verify each directory via verify_cached_features
        for d in clip_dirs:
            verified = verify_cached_features(d)
            assert verified["srm_shape"] == list(SHAPE_SRM_SINGLE)
            assert verified["lips_shape"] == list(SHAPE_LIPS_SINGLE)
            assert verified["mfcc_shape"] == list(SHAPE_MFCC_SINGLE)

    def test_verify_cached_features_detects_nan(self, tmp_path):
        corrupt_dir = tmp_path / "corrupt_clip"
        corrupt_dir.mkdir()
        nan_srm = np.zeros(SHAPE_SRM_SINGLE, dtype=np.float32)
        nan_srm[0, 0, 0, 0] = np.nan
        np.save(str(corrupt_dir / "srm.npy"), nan_srm)
        np.save(str(corrupt_dir / "lips.npy"), np.zeros(SHAPE_LIPS_SINGLE, dtype=np.float32))
        np.save(str(corrupt_dir / "mfcc.npy"), np.zeros(SHAPE_MFCC_SINGLE, dtype=np.float32))
        with open(corrupt_dir / "meta.json", "w") as f:
            json.dump({"clip_id": "c1", "speaker_id": "s1", "category": "RARV", "y_m": 0, "y_v": 0, "y_a": 0}, f)

        with pytest.raises(ValueError, match="NaN detected"):
            verify_cached_features(corrupt_dir)
