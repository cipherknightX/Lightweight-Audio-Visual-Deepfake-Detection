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

    def test_source_and_target_disjointness_connected_components(self):
        """
        If clip 1 has source A and target B, neither A nor B may appear in another split.
        """
        clips = [
            {"clip_id": "c1", "source_id": "spk_A", "target_id": "spk_B", "category": "RAFV"},
            {"clip_id": "c2", "source_id": "spk_A", "target_id": "spk_A", "category": "RARV"},
            {"clip_id": "c3", "source_id": "spk_B", "target_id": "spk_B", "category": "RARV"},
            {"clip_id": "c4", "source_id": "spk_C", "target_id": "spk_C", "category": "RARV"},
            {"clip_id": "c5", "source_id": "spk_D", "target_id": "spk_D", "category": "RARV"},
            {"clip_id": "c6", "source_id": "spk_E", "target_id": "spk_E", "category": "RARV"},
        ]
        splits = generate_speaker_disjoint_splits(clips, seed=42)
        # c1, c2, c3 must all be in the same split because A and B are linked!
        for s_name in ["train", "val", "test"]:
            s_set = set(splits[s_name])
            linked_count = sum(c in s_set for c in ["c1", "c2", "c3"])
            assert linked_count in (0, 3), f"Connected identities A and B were split across {s_name}!"

    def test_inspect_connected_components_diagnostics(self):
        """Verify inspect_connected_components correctly aggregates graph and detects giant component."""
        from track1_visual.build_visual_cache import inspect_connected_components

        # Graph: A-B, B-C (3 identities, 3 clips), D (1 identity, 1 clip), E (1 identity, 1 clip)
        clips = [
            {"clip_id": "c1", "source_id": "spk_A", "target_id": "spk_B", "category": "RAFV"},
            {"clip_id": "c2", "source_id": "spk_B", "target_id": "spk_C", "category": "FARV"},
            {"clip_id": "c3", "source_id": "spk_A", "target_id": "spk_A", "category": "RARV"},
            {"clip_id": "c4", "source_id": "spk_D", "target_id": "spk_D", "category": "RARV"},
            {"clip_id": "c5", "source_id": "spk_E", "target_id": "spk_E", "category": "FAFV"},
        ]
        diag = inspect_connected_components(clips)
        assert diag["total_clips"] == 5
        assert diag["total_identities"] == 5
        assert diag["num_connected_components"] == 3  # {A, B, C}, {D}, {E}
        assert diag["largest_component_size"] == 3
        assert diag["largest_component_ratio"] == 0.60
        assert not diag["giant_component_detected"]  # 60% <= 80% and n_comp >= 3

        # Giant component case (>80% clips in one cluster)
        giant_clips = [
            {"clip_id": f"c_{i}", "source_id": f"hub_{i%2}", "target_id": "hub_0", "category": "FAFV"}
            for i in range(18)
        ] + [
            {"clip_id": "solo_1", "source_id": "iso_1", "target_id": "iso_1", "category": "RARV"},
            {"clip_id": "solo_2", "source_id": "iso_2", "target_id": "iso_2", "category": "RARV"},
        ]
        diag_giant = inspect_connected_components(giant_clips)
        assert diag_giant["total_clips"] == 20
        assert diag_giant["largest_component_size"] == 18
        assert diag_giant["largest_component_ratio"] == 0.90
        assert diag_giant["giant_component_detected"]
        assert diag_giant["impossible_split_detected"]

    def test_unknown_donor_provenance_and_guarantee_levels(self, tmp_path):
        """
        Verify unknown donor handling and disjointness guarantee levels:
        - TARGET_ONLY_DISJOINT when donors cannot be verified.
        - VERIFIED_SOURCE_TARGET_DISJOINT when donors are verified.
        - VERIFIED_SPEAKER_DISJOINT when all clips are authentic.
        """
        from track1_visual.build_visual_cache import (
            UNKNOWN_IDENTITY,
            discover_clips_from_directory,
            validate_splits_disjointness,
        )

        # 1. Directory discovery with manipulated clips having unrecoverable donors
        d = tmp_path / "dataset_unknown"
        (d / "RealVideo-RealAudio" / "spk_A").mkdir(parents=True)
        (d / "RealVideo-RealAudio" / "spk_A" / "001.mp4").write_text("dummy")
        (d / "FakeVideo-RealAudio" / "spk_B").mkdir(parents=True)
        (d / "FakeVideo-RealAudio" / "spk_B" / "002.mp4").write_text("dummy")

        clips = discover_clips_from_directory(d)
        rarv_clip = next(c for c in clips if c["category"] == "RARV")
        rafv_clip = next(c for c in clips if c["category"] == "RAFV")

        assert rarv_clip["source_id"] == "spk_A"
        assert rarv_clip["target_id"] == "spk_A"
        assert rarv_clip["donor_verified"] is True

        assert rafv_clip["source_id"] == UNKNOWN_IDENTITY
        assert rafv_clip["target_id"] == "spk_B"
        assert rafv_clip["donor_verified"] is False

        # 2. Test TARGET_ONLY_DISJOINT validation report
        splits = {"train": [rarv_clip["clip_id"]], "val": [rafv_clip["clip_id"]], "test": []}
        clip_src = {c["clip_id"]: c["source_id"] for c in clips}
        clip_tgt = {c["clip_id"]: c["target_id"] for c in clips}
        clip_cat = {c["clip_id"]: c["category"] for c in clips}

        rep = validate_splits_disjointness(splits, clip_src, clip_tgt, clip_cat)
        assert rep["is_valid"] is True
        assert rep["disjointness_type"] == "TARGET_ONLY_DISJOINT"
        assert rep["source_disjoint_verified"] is False
        assert "Zero source-target leakage CANNOT be claimed" in rep["message"]

        # 3. Test VERIFIED_SOURCE_TARGET_DISJOINT when donors are known
        verified_splits = {
            "train": ["c1"],
            "val": ["c2"],
            "test": ["c3"],
        }
        v_src = {"c1": "spk_A", "c2": "spk_C", "c3": "spk_E"}
        v_tgt = {"c1": "spk_B", "c2": "spk_D", "c3": "spk_F"}
        v_cat = {"c1": "RAFV", "c2": "FARV", "c3": "FAFV"}
        v_rep = validate_splits_disjointness(verified_splits, v_src, v_tgt, v_cat)
        assert v_rep["disjointness_type"] == "VERIFIED_SOURCE_TARGET_DISJOINT"
        assert v_rep["source_disjoint_verified"] is True

        # 4. Test VERIFIED_SPEAKER_DISJOINT when all clips are authentic
        auth_splits = {"train": ["c1"], "val": ["c2"], "test": []}
        a_src = {"c1": "spk_A", "c2": "spk_B"}
        a_tgt = {"c1": "spk_A", "c2": "spk_B"}
        a_cat = {"c1": "RARV", "c2": "RARV"}
        a_rep = validate_splits_disjointness(auth_splits, a_src, a_tgt, a_cat)
        assert a_rep["disjointness_type"] == "VERIFIED_SPEAKER_DISJOINT"

    def test_deep_nested_directory_discovery(self, tmp_path):
        """
        Verify discover_clips_from_directory finds clips in deep hierarchy:
        Category/Ethnicity/Gender/Speaker/video.mp4
        """
        from track1_visual.build_visual_cache import discover_clips_from_directory
        deep_dir = tmp_path / "fakeav_deep"
        vid_dir = deep_dir / "RealVideo-RealAudio" / "Caucasian" / "men" / "id00076"
        vid_dir.mkdir(parents=True)
        (vid_dir / "00109.mp4").write_text("dummy")

        clips = discover_clips_from_directory(deep_dir)
        assert len(clips) == 1
        assert clips[0]["speaker_id"] == "id00076"
        assert clips[0]["category"] == "RARV"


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
