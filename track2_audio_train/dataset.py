"""
dataset.py
──────────
PyTorch Dataset and DataLoader integration for Audio-Visual Deepfake Detection.

Features:
- Loads cached multimodal features (srm.npy, lips.npy, mfcc.npy, meta.json).
- Supports speaker-disjoint splits (train / val / test) via splits.json or explicit clip lists.
- Strict tensor validation: asserts exact shapes and float32 dtypes on every load.
- Avoids silent zero-substitution on corrupt or missing files (raises explicit errors).
- Supports missing modality labels (-1 convention).
- Generates verified synthetic fixtures for CI, debugging, and local pipeline tests.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Ensure repo root is on sys.path
# ---------------------------------------------------------------------------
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


class AVDeepfakeDataset(Dataset):
    """
    PyTorch Dataset loading pre-extracted, cached audio-visual deepfake features.

    Each item directory must contain:
    - srm.npy:   (25, 3, 112, 112) float32
    - lips.npy:  (25, 3) float32
    - mfcc.npy:  (13, 50) float32
    - meta.json: {clip_id, speaker_id, category, y_m, y_v, y_a}
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        split: Optional[str] = None,
        splits_path: Optional[Union[str, Path]] = None,
        clip_ids: Optional[List[str]] = None,
        transform: Optional[Callable] = None,
    ):
        """
        Args:
            data_dir: Path to directory containing cached clip subdirectories.
            split: Split name to filter ("train", "val", "test"), or None for all.
            splits_path: Path to splits.json manifest file.
            clip_ids: Explicit list of clip folder names to load.
            transform: Optional transform callable applied to the feature tensors.
        """
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.data_dir}")

        # 1. Determine clip IDs to include
        selected_clip_ids: Optional[Set[str]] = None

        if clip_ids is not None:
            selected_clip_ids = set(clip_ids)
        elif split is not None:
            # Load from splits_path or default to data_dir/splits.json or repo_root/splits.json
            splits_file: Optional[Path] = None
            if splits_path is not None:
                splits_file = Path(splits_path)
            elif (self.data_dir / "splits.json").exists():
                splits_file = self.data_dir / "splits.json"
            elif (_REPO_ROOT / "splits.json").exists():
                splits_file = _REPO_ROOT / "splits.json"

            if splits_file and splits_file.exists():
                with open(splits_file, "r", encoding="utf-8") as f:
                    splits_manifest = json.load(f)
                if split not in splits_manifest:
                    raise KeyError(f"Split '{split}' not found in {splits_file}. Available: {list(splits_manifest.keys())}")
                selected_clip_ids = set(splits_manifest[split])
                logger.info("Loaded %d clip IDs for split '%s' from %s", len(selected_clip_ids), split, splits_file.name)
            else:
                logger.warning("Split '%s' specified but splits.json was not found at %s. Loading all discoverable clips.", split, splits_file)

        # 2. Discover clip directories
        self.clip_dirs: List[Path] = []
        for p in sorted(self.data_dir.iterdir()):
            if not p.is_dir():
                continue
            if selected_clip_ids is not None and p.name not in selected_clip_ids:
                continue

            # Verify directory looks like a valid cached clip
            if (p / "meta.json").exists() or (p / "srm.npy").exists():
                self.clip_dirs.append(p)

        logger.info(
            "AVDeepfakeDataset initialized: %d clips from %s (split: %s)",
            len(self.clip_dirs), self.data_dir, split or "all"
        )

    def __len__(self) -> int:
        return len(self.clip_dirs)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str]]:
        clip_dir = self.clip_dirs[idx]

        # 1. Check file existence
        srm_path = clip_dir / "srm.npy"
        lips_path = clip_dir / "lips.npy"
        mfcc_path = clip_dir / "mfcc.npy"
        meta_path = clip_dir / "meta.json"

        for p in (srm_path, lips_path, mfcc_path, meta_path):
            if not p.exists():
                raise RuntimeError(f"Corrupt dataset record: missing {p.name} in {clip_dir}")

        # 2. Load and validate numpy arrays
        try:
            srm = np.load(str(srm_path))
            lips = np.load(str(lips_path))
            mfcc = np.load(str(mfcc_path))
        except Exception as e:
            raise RuntimeError(f"Failed to load numpy features in {clip_dir}: {e}")

        # Validate shapes and dtypes
        if srm.shape != SHAPE_SRM_SINGLE:
            raise ValueError(f"Invalid srm shape in {clip_dir}: expected {SHAPE_SRM_SINGLE}, got {srm.shape}")
        if lips.shape != SHAPE_LIPS_SINGLE:
            raise ValueError(f"Invalid lips shape in {clip_dir}: expected {SHAPE_LIPS_SINGLE}, got {lips.shape}")
        if mfcc.shape != SHAPE_MFCC_SINGLE:
            raise ValueError(f"Invalid mfcc shape in {clip_dir}: expected {SHAPE_MFCC_SINGLE}, got {mfcc.shape}")

        if np.isnan(srm).any() or np.isnan(lips).any() or np.isnan(mfcc).any():
            raise ValueError(f"NaN values detected in feature arrays for clip {clip_dir.name}")

        # 3. Load metadata
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as e:
            raise RuntimeError(f"Failed to parse meta.json in {clip_dir}: {e}")

        category = meta.get("category", "RARV")
        y_m = meta.get("y_m", CATEGORY_TO_LABELS.get(category, {}).get("y_m", 0))
        y_v = meta.get("y_v", CATEGORY_TO_LABELS.get(category, {}).get("y_v", 0))
        y_a = meta.get("y_a", CATEGORY_TO_LABELS.get(category, {}).get("y_a", 0))

        # 4. Convert to PyTorch tensors
        srm_t = torch.from_numpy(srm).float()
        lips_t = torch.from_numpy(lips).float()
        mfcc_t = torch.from_numpy(mfcc).float()

        if self.transform is not None:
            srm_t, lips_t, mfcc_t = self.transform(srm_t, lips_t, mfcc_t)

        return {
            "srm": srm_t,
            "lips": lips_t,
            "mfcc": mfcc_t,
            "y_m": torch.tensor(y_m, dtype=torch.int64),
            "y_v": torch.tensor(y_v, dtype=torch.int64),
            "y_a": torch.tensor(y_a, dtype=torch.int64),
            "clip_id": meta.get("clip_id", clip_dir.name),
            "speaker_id": meta.get("speaker_id", "unknown"),
            "category": category,
        }


def get_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """
    Returns a configured PyTorch DataLoader.
    Ensures drop_last=True by default to prevent BatchNorm1d crashes on B=1 during training.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last if len(dataset) > batch_size else False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def create_synthetic_cached_dataset(
    target_dir: Union[str, Path],
    n_samples: int = 20,
    n_speakers: int = 4,
    seed: int = 42,
    write_splits: bool = True,
) -> Dict[str, List[str]]:
    """
    Generates a synthetic cached feature directory for testing and CI.
    Clearly marked as synthetic:
    - Clip IDs prefixed with 'synthetic_'
    - meta.json explicitly contains '"is_synthetic": True'
    - Covers all 4 categories (RARV, RAFV, FARV, FAFV)

    Never represents synthetic data as genuine FakeAVCeleb records.
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)

    categories = ["RARV", "RAFV", "FARV", "FAFV"]
    clips_manifest = []

    for i in range(n_samples):
        spk_idx = i % n_speakers
        speaker_id = f"synthetic_spk_{spk_idx:03d}"
        category = categories[i % len(categories)]
        clip_id = f"{speaker_id}_clip_{i:04d}_{category}"

        clip_dir = target_dir / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)

        # Synthetic feature arrays matching locked contracts
        srm = rng.randn(*SHAPE_SRM_SINGLE).astype(np.float32)
        srm = np.clip(srm, -3.0, 3.0)

        lips = rng.uniform(0.1, 1.0, size=SHAPE_LIPS_SINGLE).astype(np.float32)
        mfcc = rng.randn(*SHAPE_MFCC_SINGLE).astype(np.float32)

        np.save(str(clip_dir / "srm.npy"), srm)
        np.save(str(clip_dir / "lips.npy"), lips)
        np.save(str(clip_dir / "mfcc.npy"), mfcc)

        labels = CATEGORY_TO_LABELS[category]
        meta = {
            "clip_id": clip_id,
            "speaker_id": speaker_id,
            "source_id": speaker_id,
            "category": category,
            "y_m": labels["y_m"],
            "y_v": labels["y_v"],
            "y_a": labels["y_a"],
            "is_synthetic": True,
            "notes": "SYNTHETIC FIXTURE FOR TESTING ONLY. NOT REAL DEEPFAKE DATA.",
        }
        with open(clip_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        clips_manifest.append({
            "clip_id": clip_id,
            "speaker_id": speaker_id,
            "source_id": speaker_id,
            "category": category,
        })

    # Generate source-disjoint splits
    from track1_visual.build_visual_cache import generate_speaker_disjoint_splits
    splits = generate_speaker_disjoint_splits(clips_manifest, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=seed)

    if write_splits:
        with open(target_dir / "splits.json", "w", encoding="utf-8") as f:
            json.dump(splits, f, indent=2)

    logger.info("Generated synthetic cached dataset: %d clips across %d speakers in %s",
                n_samples, n_speakers, target_dir)
    return splits


if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    print("Running AVDeepfakeDataset self-tests...")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        # 1. Create synthetic fixture dataset
        splits = create_synthetic_cached_dataset(tmp_path, n_samples=16, n_speakers=4, seed=42)

        # 2. Test dataset loading
        ds_train = AVDeepfakeDataset(tmp_path, split="train", splits_path=tmp_path / "splits.json")
        ds_val = AVDeepfakeDataset(tmp_path, split="val", splits_path=tmp_path / "splits.json")
        ds_test = AVDeepfakeDataset(tmp_path, split="test", splits_path=tmp_path / "splits.json")

        print(f"Dataset split sizes: Train={len(ds_train)}, Val={len(ds_val)}, Test={len(ds_test)}")
        assert len(ds_train) > 0
        assert len(ds_val) > 0
        assert len(ds_test) > 0

        # 3. Check single item shapes and types
        sample = ds_train[0]
        assert sample["srm"].shape == SHAPE_SRM_SINGLE
        assert sample["lips"].shape == SHAPE_LIPS_SINGLE
        assert sample["mfcc"].shape == SHAPE_MFCC_SINGLE
        assert sample["srm"].dtype == torch.float32
        assert sample["lips"].dtype == torch.float32
        assert sample["mfcc"].dtype == torch.float32
        assert sample["y_m"].dtype == torch.int64
        print(f"Sample 0 verified: clip_id={sample['clip_id']}, category={sample['category']}")

        # 4. Test DataLoader integration
        loader = get_dataloader(ds_train, batch_size=4, shuffle=True, drop_last=False)
        batch = next(iter(loader))
        assert batch["srm"].shape == (4, *SHAPE_SRM_SINGLE)
        assert batch["lips"].shape == (4, *SHAPE_LIPS_SINGLE)
        assert batch["mfcc"].shape == (4, *SHAPE_MFCC_SINGLE)
        assert batch["y_m"].shape == (4,)
        print("DataLoader batching: SUCCESS")

        # 5. Integration test: pass batch through FullAVModel and CompositeAVLoss
        from track2_audio_train.audio_fusion import FullAVModel
        from track2_audio_train.losses import CompositeAVLoss

        model = FullAVModel()
        criterion = CompositeAVLoss()

        model.eval()
        with torch.no_grad():
            outputs = model(batch["srm"], batch["lips"], batch["mfcc"])
            loss, loss_dict = criterion(outputs, batch["y_m"], batch["y_v"], batch["y_a"])

        assert not torch.isnan(loss)
        print(f"End-to-end model forward & loss: SUCCESS (Loss = {loss.item():.4f})")

    print("\nAVDeepfakeDataset self-tests PASSED.")
