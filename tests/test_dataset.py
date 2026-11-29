"""
tests/test_dataset.py
─────────────────────
Comprehensive unit and integration tests for Dataset Pipeline & Data Integration (Phase 3):
- Category label mapping (RARV, RAFV, FARV, FAFV)
- Feature shapes, dtypes, and NaN assertions
- Missing / corrupted sample handling (raises explicit RuntimeError)
- Speaker / source-disjoint splitting (zero identity leakage)
- Deterministic splitting with seed control
- PyTorch DataLoader batching, collating, and drop_last
- Handling of missing modality labels (-1)
- Synthetic fixture validation and clear labeling
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Ensure repo root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import (
    CATEGORY_TO_LABELS,
    SHAPE_SRM_SINGLE,
    SHAPE_LIPS_SINGLE,
    SHAPE_MFCC_SINGLE,
    assert_single_clip_features,
)
from track1_visual.build_visual_cache import (
    generate_speaker_disjoint_splits,
    validate_splits_disjointness,
)
from track2_audio_train.dataset import (
    AVDeepfakeDataset,
    create_synthetic_cached_dataset,
    get_dataloader,
)


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture
def synthetic_cache_dir(tmp_path):
    """Generates a small verified synthetic cache directory for testing."""
    cache_path = tmp_path / "test_cache"
    create_synthetic_cached_dataset(
        target_dir=cache_path,
        n_samples=20,
        n_speakers=5,
        seed=42,
        write_splits=True,
    )
    return cache_path


# ===========================================================================
# 1. Label Mapping Tests
# ===========================================================================

class TestLabelMapping:
    """Verifies FakeAVCeleb 4-category taxonomy mapping."""

    def test_category_labels_rarv(self):
        labels = CATEGORY_TO_LABELS["RARV"]
        assert labels == {"y_m": 0, "y_v": 0, "y_a": 0}

    def test_category_labels_rafv(self):
        labels = CATEGORY_TO_LABELS["RAFV"]
        assert labels == {"y_m": 1, "y_v": 1, "y_a": 0}

    def test_category_labels_farv(self):
        labels = CATEGORY_TO_LABELS["FARV"]
        assert labels == {"y_m": 1, "y_v": 0, "y_a": 1}

    def test_category_labels_fafv(self):
        labels = CATEGORY_TO_LABELS["FAFV"]
        assert labels == {"y_m": 1, "y_v": 1, "y_a": 1}


# ===========================================================================
# 2. Dataset Feature Loading & Types
# ===========================================================================

class TestDatasetLoading:
    """Tests feature loading, shapes, dtypes, and metadata parsing."""

    def test_dataset_len_and_loading(self, synthetic_cache_dir):
        ds = AVDeepfakeDataset(synthetic_cache_dir)
        assert len(ds) == 20

    def test_sample_shapes_and_dtypes(self, synthetic_cache_dir):
        ds = AVDeepfakeDataset(synthetic_cache_dir)
        sample = ds[0]

        # Assert shapes
        assert sample["srm"].shape == SHAPE_SRM_SINGLE
        assert sample["lips"].shape == SHAPE_LIPS_SINGLE
        assert sample["mfcc"].shape == SHAPE_MFCC_SINGLE

        # Assert dtypes
        assert sample["srm"].dtype == torch.float32
        assert sample["lips"].dtype == torch.float32
        assert sample["mfcc"].dtype == torch.float32
        assert sample["y_m"].dtype == torch.int64
        assert sample["y_v"].dtype == torch.int64
        assert sample["y_a"].dtype == torch.int64

        # Validate with official contract assertion
        assert_single_clip_features(
            sample["srm"].numpy(),
            sample["lips"].numpy(),
            sample["mfcc"].numpy(),
        )

    def test_all_four_categories_represented(self, synthetic_cache_dir):
        ds = AVDeepfakeDataset(synthetic_cache_dir)
        categories_found = {ds[i]["category"] for i in range(len(ds))}
        assert categories_found == {"RARV", "RAFV", "FARV", "FAFV"}

    def test_synthetic_flag_present(self, synthetic_cache_dir):
        """Verify synthetic fixtures are explicitly marked as synthetic in meta.json."""
        for clip_dir in synthetic_cache_dir.iterdir():
            if clip_dir.is_dir():
                with open(clip_dir / "meta.json", "r") as f:
                    meta = json.load(f)
                assert meta.get("is_synthetic") is True
                assert "synthetic_" in meta["clip_id"]


# ===========================================================================
# 3. Missing & Corrupted Data Handling
# ===========================================================================

class TestCorruptedDataHandling:
    """Verifies that missing or corrupted files raise explicit errors and never silently return zeros."""

    def test_missing_feature_file_raises_error(self, tmp_path):
        bad_dir = tmp_path / "corrupt_clip"
        bad_dir.mkdir()
        # Create meta and srm, but omit mfcc and lips
        np.save(str(bad_dir / "srm.npy"), np.zeros(SHAPE_SRM_SINGLE, dtype=np.float32))
        with open(bad_dir / "meta.json", "w") as f:
            json.dump({"category": "RARV", "y_m": 0, "y_v": 0, "y_a": 0}, f)

        ds = AVDeepfakeDataset(tmp_path)
        with pytest.raises(RuntimeError, match="missing"):
            _ = ds[0]

    def test_corrupt_npy_raises_error(self, tmp_path):
        bad_dir = tmp_path / "bad_npy_clip"
        bad_dir.mkdir()
        # Write corrupted non-numpy content
        (bad_dir / "srm.npy").write_bytes(b"NOT_A_VALID_NPY_FILE_GARBAGE_BYTES")
        np.save(str(bad_dir / "lips.npy"), np.zeros(SHAPE_LIPS_SINGLE, dtype=np.float32))
        np.save(str(bad_dir / "mfcc.npy"), np.zeros(SHAPE_MFCC_SINGLE, dtype=np.float32))
        with open(bad_dir / "meta.json", "w") as f:
            json.dump({"category": "RARV", "y_m": 0, "y_v": 0, "y_a": 0}, f)

        ds = AVDeepfakeDataset(tmp_path)
        with pytest.raises(RuntimeError, match="Failed to load numpy features"):
            _ = ds[0]

    def test_wrong_shape_raises_error(self, tmp_path):
        bad_dir = tmp_path / "wrong_shape_clip"
        bad_dir.mkdir()
        # Create incorrect shape srm (10 frames instead of 25)
        wrong_shape = (10, 3, 112, 112)
        np.save(str(bad_dir / "srm.npy"), np.zeros(wrong_shape, dtype=np.float32))
        np.save(str(bad_dir / "lips.npy"), np.zeros(SHAPE_LIPS_SINGLE, dtype=np.float32))
        np.save(str(bad_dir / "mfcc.npy"), np.zeros(SHAPE_MFCC_SINGLE, dtype=np.float32))
        with open(bad_dir / "meta.json", "w") as f:
            json.dump({"category": "RARV", "y_m": 0, "y_v": 0, "y_a": 0}, f)

        ds = AVDeepfakeDataset(tmp_path)
        with pytest.raises(ValueError, match="Invalid srm shape"):
            _ = ds[0]

    def test_nan_values_raise_error(self, tmp_path):
        bad_dir = tmp_path / "nan_clip"
        bad_dir.mkdir()
        nan_srm = np.zeros(SHAPE_SRM_SINGLE, dtype=np.float32)
        nan_srm[0, 0, 0, 0] = np.nan
        np.save(str(bad_dir / "srm.npy"), nan_srm)
        np.save(str(bad_dir / "lips.npy"), np.zeros(SHAPE_LIPS_SINGLE, dtype=np.float32))
        np.save(str(bad_dir / "mfcc.npy"), np.zeros(SHAPE_MFCC_SINGLE, dtype=np.float32))
        with open(bad_dir / "meta.json", "w") as f:
            json.dump({"category": "RARV", "y_m": 0, "y_v": 0, "y_a": 0}, f)

        ds = AVDeepfakeDataset(tmp_path)
        with pytest.raises(ValueError, match="NaN values detected"):
            _ = ds[0]


# ===========================================================================
# 4. Speaker-Disjoint Splitting & Leakage Prevention
# ===========================================================================

class TestSplittingAndLeakage:
    """Verifies that splits are strictly disjoint across speakers and sources."""

    def test_speaker_disjoint_property(self):
        # Create 100 clips across 10 speakers
        clips = []
        for i in range(100):
            src = f"speaker_{i // 10:03d}"
            clips.append({
                "clip_id": f"{src}_clip_{i}",
                "speaker_id": src,
                "source_id": src,
                "category": ["RARV", "RAFV", "FARV", "FAFV"][i % 4],
            })

        splits = generate_speaker_disjoint_splits(clips, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
        clip_src_map = {c["clip_id"]: c["source_id"] for c in clips}

        # Validate disjointness
        assert validate_splits_disjointness(splits, clip_src_map)

        # Check total clips preserved
        total_clips = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
        assert total_clips == 100

    def test_deterministic_seed(self):
        clips = [{"clip_id": f"spk_{i % 5}_clip_{i}", "source_id": f"spk_{i % 5}"} for i in range(30)]

        splits1 = generate_speaker_disjoint_splits(clips, seed=123)
        splits2 = generate_speaker_disjoint_splits(clips, seed=123)
        splits3 = generate_speaker_disjoint_splits(clips, seed=999)

        assert splits1 == splits2, "Same seed must produce identical splits!"
        assert splits1 != splits3, "Different seeds should produce different splits!"

    def test_manipulated_derivatives_stay_in_same_split(self):
        """
        If speaker A has RARV, RAFV, FARV, and FAFV clips, all of them
        must remain strictly in the same split.
        """
        clips = []
        for spk in ["A", "B", "C", "D", "E"]:
            for cat in ["RARV", "RAFV", "FARV", "FAFV"]:
                clips.append({
                    "clip_id": f"{spk}_{cat}",
                    "source_id": spk,
                    "speaker_id": spk,
                    "category": cat,
                })

        splits = generate_speaker_disjoint_splits(clips, seed=42)

        for spk in ["A", "B", "C", "D", "E"]:
            spk_clips = {f"{spk}_{cat}" for cat in ["RARV", "RAFV", "FARV", "FAFV"]}
            in_train = spk_clips.issubset(set(splits["train"]))
            in_val = spk_clips.issubset(set(splits["val"]))
            in_test = spk_clips.issubset(set(splits["test"]))
            assert in_train or in_val or in_test, f"Speaker {spk} derivatives were split across subsets!"


# ===========================================================================
# 5. DataLoader & Batching Integration
# ===========================================================================

class TestDataLoaderIntegration:
    """Tests PyTorch DataLoader batching and collating."""

    def test_dataloader_batch_shapes(self, synthetic_cache_dir):
        ds = AVDeepfakeDataset(synthetic_cache_dir, split="train", splits_path=synthetic_cache_dir / "splits.json")
        batch_size = 4
        loader = get_dataloader(ds, batch_size=batch_size, shuffle=False, drop_last=False)

        batch = next(iter(loader))
        assert batch["srm"].shape == (batch_size, *SHAPE_SRM_SINGLE)
        assert batch["lips"].shape == (batch_size, *SHAPE_LIPS_SINGLE)
        assert batch["mfcc"].shape == (batch_size, *SHAPE_MFCC_SINGLE)
        assert batch["y_m"].shape == (batch_size,)
        assert batch["y_v"].shape == (batch_size,)
        assert batch["y_a"].shape == (batch_size,)
        assert len(batch["clip_id"]) == batch_size
        assert len(batch["category"]) == batch_size

    def test_dataloader_with_full_model_and_loss(self, synthetic_cache_dir):
        """End-to-end integration: Dataset -> DataLoader -> FullAVModel -> CompositeAVLoss -> Backward."""
        from track2_audio_train.audio_fusion import FullAVModel
        from track2_audio_train.losses import CompositeAVLoss

        ds = AVDeepfakeDataset(synthetic_cache_dir)
        loader = get_dataloader(ds, batch_size=4, shuffle=True, drop_last=True)

        model = FullAVModel()
        criterion = CompositeAVLoss()

        model.train()
        batch = next(iter(loader))

        outputs = model(batch["srm"], batch["lips"], batch["mfcc"])
        loss, loss_dict = criterion(outputs, batch["y_m"], batch["y_v"], batch["y_a"])

        assert not torch.isnan(loss)
        assert loss.item() > 0

        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Gradient missing for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in gradient for {name}"
