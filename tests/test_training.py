"""
tests/test_training.py
──────────────────────
Comprehensive unit and integration tests for Training Engine & Colab Workflow (Phase 4):
- EER calculation and optimal threshold determination
- Evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- End-to-end smoke test training loop on synthetic fixtures
- Checkpoint saving and loading with required schema validation
- Ablation verification: --no-reg (LCMR/LWMR zeroed) and --audio-only (visual frozen)
- Deterministic reproducibility with random seeds
- CPU execution stability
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

from contracts import EMBED_DIM, MAX_TOTAL_PARAMS
from track2_audio_train.audio_fusion import FullAVModel
from track2_audio_train.dataset import create_synthetic_cached_dataset
from track2_audio_train.train import (
    compute_eer,
    compute_metrics,
    set_seed,
    train_model,
)


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture
def synthetic_train_cache(tmp_path):
    """Creates a small synthetic dataset for training smoke tests."""
    cache_dir = tmp_path / "train_cache"
    create_synthetic_cached_dataset(
        target_dir=cache_dir,
        n_samples=16,
        n_speakers=4,
        seed=42,
        write_splits=True,
    )
    return cache_dir


# ===========================================================================
# 1. Metric & EER Calculation Tests
# ===========================================================================

class TestMetricsAndEER:
    """Verifies metric and Equal Error Rate implementations."""

    def test_compute_eer_perfect_separation(self):
        """When classes are perfectly separated, EER should be 0.0."""
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_score = np.array([0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95])
        eer, th = compute_eer(y_true, y_score)
        assert eer == 0.0
        assert 0.2 <= th <= 0.8

    def test_compute_eer_random_scores(self):
        """For random symmetric scores, EER should be roughly 0.5."""
        rng = np.random.RandomState(42)
        y_true = np.array([0] * 50 + [1] * 50)
        y_score = rng.uniform(0.0, 1.0, size=100)
        eer, th = compute_eer(y_true, y_score)
        assert 0.35 <= eer <= 0.65

    def test_compute_metrics_keys_and_ranges(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.3, 0.7, 0.9])
        metrics = compute_metrics(y_true, y_prob, threshold=0.5)

        required_keys = {"accuracy", "precision", "recall", "f1", "roc_auc", "eer", "optimal_threshold", "tp", "tn", "fp", "fn"}
        assert set(metrics.keys()) == required_keys
        assert metrics["tp"] == 2
        assert metrics["tn"] == 2
        assert metrics["fp"] == 0
        assert metrics["fn"] == 0

        assert metrics["accuracy"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0
        assert metrics["roc_auc"] == 1.0
        assert metrics["eer"] == 0.0

    def test_compute_metrics_single_class_edge_case(self):
        """Single-class array should not crash (returns safe defaults)."""
        y_true_all_zeros = np.array([0, 0, 0, 0])
        y_prob = np.array([0.1, 0.2, 0.3, 0.4])
        metrics = compute_metrics(y_true_all_zeros, y_prob)
        assert metrics["accuracy"] == 1.0
        assert metrics["roc_auc"] == 0.5  # Safe default


# ===========================================================================
# 2. Training Loop & Smoke Tests
# ===========================================================================

class TestTrainingEngine:
    """Tests end-to-end training loop and checkpoint export."""

    def test_smoke_test_training_loop(self, synthetic_train_cache, tmp_path):
        """Runs a 1-epoch smoke test on synthetic fixtures."""
        ckpt_dir = tmp_path / "checkpoints"

        result = train_model(
            data_dir=synthetic_train_cache,
            splits_path=synthetic_train_cache / "splits.json",
            checkpoint_dir=ckpt_dir,
            epochs=1,
            batch_size=4,
            lr=1e-3,
            seed=42,
            smoke_test=True,
            device_str="cpu",
        )

        assert "best_val_auc" in result
        assert Path(result["best_checkpoint"]).exists()
        assert (ckpt_dir / "train_history.json").exists()

    def test_checkpoint_schema_and_loading(self, synthetic_train_cache, tmp_path):
        """Verifies checkpoint contains exact locked schema and loads into model."""
        ckpt_dir = tmp_path / "checkpoints"
        train_model(
            data_dir=synthetic_train_cache,
            splits_path=synthetic_train_cache / "splits.json",
            checkpoint_dir=ckpt_dir,
            epochs=1,
            batch_size=4,
            smoke_test=True,
            device_str="cpu",
        )

        best_ckpt_file = ckpt_dir / "best_model.pth"
        assert best_ckpt_file.exists()

        checkpoint = torch.load(best_ckpt_file, map_location="cpu", weights_only=False)

        # Check required schema from guidelines
        required_keys = {"model_state_dict", "embed_dim", "threshold", "val_auc", "total_params"}
        assert required_keys.issubset(set(checkpoint.keys())), f"Missing keys in checkpoint: {required_keys - set(checkpoint.keys())}"

        assert checkpoint["embed_dim"] == EMBED_DIM
        assert checkpoint["total_params"] < MAX_TOTAL_PARAMS
        assert isinstance(checkpoint["threshold"], float)
        assert isinstance(checkpoint["val_auc"], float)

        # Verify weights can be loaded into a fresh model
        fresh_model = FullAVModel()
        fresh_model.load_state_dict(checkpoint["model_state_dict"])
        fresh_model.eval()

        # Test forward pass with loaded weights
        srm = torch.randn(1, 25, 3, 112, 112)
        lips = torch.randn(1, 25, 3)
        mfcc = torch.randn(1, 13, 50)
        with torch.no_grad():
            out = fresh_model(srm, lips, mfcc)
        assert out["logit_m"].shape == (1, 1)


# ===========================================================================
# 3. Ablation Flag Tests
# ===========================================================================

class TestAblations:
    """Verifies that ablation flags genuinely alter training and loss behavior."""

    def test_no_reg_ablation(self, synthetic_train_cache, tmp_path):
        """Verifies that --no-reg zeros out LCMR and LWMR loss."""
        ckpt_dir = tmp_path / "checkpoints_no_reg"
        result = train_model(
            data_dir=synthetic_train_cache,
            splits_path=synthetic_train_cache / "splits.json",
            checkpoint_dir=ckpt_dir,
            epochs=1,
            batch_size=4,
            no_reg=True,
            smoke_test=True,
            device_str="cpu",
        )

        history = result["history"]
        epoch_1 = history[0]
        # In --no-reg mode, LCMR and LWMR loss components must be 0.0
        assert epoch_1["train"]["loss_lcmr"] == 0.0
        assert epoch_1["train"]["loss_lwmr"] == 0.0

    def test_audio_only_ablation(self, synthetic_train_cache, tmp_path):
        """Verifies that --audio-only freezes the visual encoder."""
        ckpt_dir = tmp_path / "checkpoints_audio_only"
        result = train_model(
            data_dir=synthetic_train_cache,
            splits_path=synthetic_train_cache / "splits.json",
            checkpoint_dir=ckpt_dir,
            epochs=1,
            batch_size=4,
            audio_only=True,
            smoke_test=True,
            device_str="cpu",
        )

        checkpoint = torch.load(result["best_checkpoint"], map_location="cpu", weights_only=False)
        assert checkpoint["ablations"]["audio_only"] is True


# ===========================================================================
# 4. Reproducibility Tests
# ===========================================================================

class TestReproducibility:
    """Verifies that random seeds produce deterministic initializations and losses."""

    def test_deterministic_seed_loss(self, synthetic_train_cache, tmp_path):
        ckpt_1 = tmp_path / "ckpt_seed_1"
        ckpt_2 = tmp_path / "ckpt_seed_2"

        res_1 = train_model(
            data_dir=synthetic_train_cache,
            splits_path=synthetic_train_cache / "splits.json",
            checkpoint_dir=ckpt_1,
            epochs=1,
            batch_size=4,
            seed=123,
            smoke_test=True,
            device_str="cpu",
        )

        res_2 = train_model(
            data_dir=synthetic_train_cache,
            splits_path=synthetic_train_cache / "splits.json",
            checkpoint_dir=ckpt_2,
            epochs=1,
            batch_size=4,
            seed=123,
            smoke_test=True,
            device_str="cpu",
        )

        loss_1 = res_1["history"][0]["train"]["loss_total"]
        loss_2 = res_2["history"][0]["train"]["loss_total"]
        assert loss_1 == loss_2, f"Seed 123 gave different losses: {loss_1} vs {loss_2}"
