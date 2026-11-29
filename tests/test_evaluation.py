"""
tests/test_evaluation.py
────────────────────────
Unit tests for the independent test evaluation engine (Phase 9).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import EMBED_DIM
from track2_audio_train.audio_fusion import FullAVModel
from track2_audio_train.dataset import create_synthetic_cached_dataset
from track2_audio_train.evaluate_test import evaluate_checkpoint


@pytest.fixture
def eval_test_fixtures(tmp_path):
    """Creates a synthetic dataset cache and valid checkpoint for evaluation testing."""
    cache_dir = tmp_path / "eval_cache"
    create_synthetic_cached_dataset(
        target_dir=cache_dir,
        n_samples=20,
        n_speakers=5,
        seed=42,
    )

    ckpt_path = tmp_path / "test_model.pth"
    model = FullAVModel(embed_dim=EMBED_DIM)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "embed_dim": EMBED_DIM,
        "threshold": 0.45,
        "val_auc": 0.92,
        "total_params": model.total_params,
    }
    torch.save(checkpoint, str(ckpt_path))

    return {
        "cache_dir": cache_dir,
        "splits_path": cache_dir / "splits.json",
        "ckpt_path": ckpt_path,
    }


class TestIndependentEvaluation:
    """Tests evaluate_checkpoint behavior, metrics, and schema assertions."""

    def test_evaluate_checkpoint_success(self, eval_test_fixtures):
        res = evaluate_checkpoint(
            checkpoint_path=eval_test_fixtures["ckpt_path"],
            data_dir=eval_test_fixtures["cache_dir"],
            splits_path=eval_test_fixtures["splits_path"],
            device=torch.device("cpu"),
        )

        assert res["status"] == "success"
        assert "dataset_info" in res
        assert "model_info" in res
        assert "confusion_matrix" in res
        assert "classification_metrics" in res
        assert "modality_breakdown" in res

        # Check 4-class evaluation structure
        assert "four_class_evaluation" in res
        fc = res["four_class_evaluation"]
        assert "confusion_matrix_4x4" in fc
        assert "per_class_metrics" in fc
        assert "macro_f1" in fc
        assert "overall_accuracy" in fc

        cm4 = fc["confusion_matrix_4x4"]
        total_4c = sum(cm4[r][c] for r in cm4 for c in cm4[r])
        assert total_4c == res["dataset_info"]["test_sample_count"]

        for cat in ["RARV", "RAFV", "FARV", "FAFV"]:
            assert cat in fc["per_class_metrics"]
            m = fc["per_class_metrics"][cat]
            assert "precision" in m
            assert "recall" in m
            assert "f1" in m
            assert "support" in m

        # Check separate modality head evaluations
        assert "visual_head_evaluation" in res
        v_eval = res["visual_head_evaluation"]
        assert "accuracy" in v_eval
        assert "visual_fake_detection_rate (RAFV+FAFV)" in v_eval
        assert "visual_real_pass_rate (RARV+FARV)" in v_eval

        assert "audio_head_evaluation" in res
        a_eval = res["audio_head_evaluation"]
        assert "accuracy" in a_eval
        assert "audio_fake_detection_rate (FARV+FAFV)" in a_eval
        assert "audio_real_pass_rate (RARV+RAFV)" in a_eval

        # Check model info
        assert res["model_info"]["operating_threshold"] == 0.45
        assert res["model_info"]["operating_threshold_m"] == 0.45
        assert res["model_info"]["operating_threshold_v"] == 0.5
        assert res["model_info"]["operating_threshold_a"] == 0.5
        assert res["model_info"]["operating_threshold_source"] == "frozen_validation_checkpoint"
        assert "test_integrity_guarantee" in res["model_info"]
        assert res["model_info"]["total_parameters"] == 1311299

    def test_evaluate_with_independent_head_thresholds(self, tmp_path, eval_test_fixtures):
        """Verify checkpoints with explicit per-head calibrated thresholds are respected."""
        ckpt_path = tmp_path / "per_head_model.pth"
        model = FullAVModel(embed_dim=EMBED_DIM)
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "embed_dim": EMBED_DIM,
            "threshold": 0.42,
            "threshold_m": 0.42,
            "threshold_v": 0.58,
            "threshold_a": 0.39,
            "val_auc": 0.95,
            "total_params": model.total_params,
        }
        torch.save(checkpoint, str(ckpt_path))

        res = evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            data_dir=eval_test_fixtures["cache_dir"],
            splits_path=eval_test_fixtures["splits_path"],
            device=torch.device("cpu"),
        )
        assert res["model_info"]["operating_threshold_m"] == 0.42
        assert res["model_info"]["operating_threshold_v"] == 0.58
        assert res["model_info"]["operating_threshold_a"] == 0.39
        assert res["classification_metrics"]["visual_head_accuracy"] is not None
        assert res["classification_metrics"]["audio_head_accuracy"] is not None

    def test_manual_threshold_override(self, eval_test_fixtures):
        """Verify explicitly provided threshold overrides checkpoint threshold."""
        res = evaluate_checkpoint(
            checkpoint_path=eval_test_fixtures["ckpt_path"],
            data_dir=eval_test_fixtures["cache_dir"],
            splits_path=eval_test_fixtures["splits_path"],
            device=torch.device("cpu"),
            threshold=0.60,
        )
        assert res["model_info"]["operating_threshold"] == 0.60
        assert res["model_info"]["operating_threshold_source"] == "manual_override"

        # Check confusion matrix
        cm = res["confusion_matrix"]
        total_cm = (
            cm["true_positives (TP - Fake correctly flagged)"]
            + cm["true_negatives (TN - Real correctly passed)"]
            + cm["false_positives (FP - Real falsely flagged as Fake)"]
            + cm["false_negatives (FN - Fake missed as Real)"]
        )
        assert total_cm == res["dataset_info"]["test_sample_count"]

    def test_invalid_checkpoint_schema_raises_error(self, tmp_path, eval_test_fixtures):
        corrupt_ckpt = tmp_path / "corrupt.pth"
        torch.save({"bad_key": 123}, str(corrupt_ckpt))

        with pytest.raises(ValueError, match="missing 'model_state_dict'"):
            evaluate_checkpoint(
                checkpoint_path=corrupt_ckpt,
                data_dir=eval_test_fixtures["cache_dir"],
                splits_path=eval_test_fixtures["splits_path"],
                device=torch.device("cpu"),
            )

    def test_incompatible_embed_dim_raises_error(self, tmp_path, eval_test_fixtures):
        bad_dim_ckpt = tmp_path / "bad_dim.pth"
        torch.save({"model_state_dict": {}, "embed_dim": 512}, str(bad_dim_ckpt))

        with pytest.raises(ValueError, match="Incompatible embedding dim"):
            evaluate_checkpoint(
                checkpoint_path=bad_dim_ckpt,
                data_dir=eval_test_fixtures["cache_dir"],
                splits_path=eval_test_fixtures["splits_path"],
                device=torch.device("cpu"),
            )

    def test_missing_checkpoint_raises_file_not_found(self, eval_test_fixtures):
        with pytest.raises(FileNotFoundError):
            evaluate_checkpoint(
                checkpoint_path=Path("non_existent_ckpt.pth"),
                data_dir=eval_test_fixtures["cache_dir"],
                splits_path=eval_test_fixtures["splits_path"],
                device=torch.device("cpu"),
            )
