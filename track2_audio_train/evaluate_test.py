"""
evaluate_test.py
────────────────
Independent evaluation engine for evaluating trained checkpoints on the untouched
test split of the FakeAVCeleb audio-visual deepfake detection dataset.

Reports:
- Confusion Matrix (TP, FP, TN, FN)
- Per-class Precision, Recall, Specificity, F1
- Overall ROC-AUC, Accuracy, EER, and Operating Threshold
- Modality-level breakdown (RARV, RAFV, FARV, FAFV detection accuracy)
- Trainable Parameter count and Checkpoint file size
- Rigorous handling and explanation of undefined metrics
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Ensure Numba cache directory is in workspace
if "NUMBA_CACHE_DIR" not in os.environ:
    _numba_cache = _REPO_ROOT / ".numba_cache"
    _numba_cache.mkdir(exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(_numba_cache)

from contracts import EMBED_DIM, MAX_TOTAL_PARAMS
from track2_audio_train.audio_fusion import FullAVModel
from track2_audio_train.dataset import AVDeepfakeDataset, get_dataloader
from track2_audio_train.train import compute_eer

logger = logging.getLogger("evaluate_test")


def evaluate_checkpoint(
    checkpoint_path: Path,
    data_dir: Path,
    splits_path: Path,
    device: Optional[torch.device] = None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluates a saved checkpoint on the untouched test split."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    logger.info("Loading checkpoint for independent test evaluation: %s", ckpt_path)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)

    # 1. Strict Schema & Architecture Validation
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Invalid checkpoint schema: missing 'model_state_dict'")

    saved_embed_dim = ckpt.get("embed_dim", EMBED_DIM)
    if saved_embed_dim != EMBED_DIM:
        raise ValueError(f"Incompatible embedding dim: {saved_embed_dim} != {EMBED_DIM}")

    # Extract independent validation-derived thresholds from checkpoint
    frozen_th_m = threshold if threshold is not None else float(ckpt.get("threshold_m", ckpt.get("threshold", 0.5)))
    frozen_th_v = float(ckpt.get("threshold_v", 0.5))
    frozen_th_a = float(ckpt.get("threshold_a", 0.5))
    operating_threshold = frozen_th_m

    # Initialize model
    model = FullAVModel(embed_dim=EMBED_DIM).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    total_params = model.total_params
    ckpt_size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

    # 2. Load Untouched Test Dataset
    test_ds = AVDeepfakeDataset(data_dir=data_dir, split="test", splits_path=splits_path)
    if len(test_ds) == 0:
        raise ValueError(f"Test split is empty in {data_dir} using {splits_path}")

    test_loader = get_dataloader(test_ds, batch_size=16, shuffle=False, drop_last=False)
    logger.info("Loaded test split: %d samples", len(test_ds))

    # 3. Model Inference over Test Split
    all_y_m = []
    all_y_v = []
    all_y_a = []
    all_prob_m = []
    all_prob_v = []
    all_prob_a = []
    all_categories = []
    all_clip_ids = []

    with torch.no_grad():
        for batch in test_loader:
            srm = batch["srm"].to(device)
            lips = batch["lips"].to(device)
            mfcc = batch["mfcc"].to(device)
            y_m = batch["y_m"].cpu().numpy()
            y_v = batch["y_v"].cpu().numpy()
            y_a = batch["y_a"].cpu().numpy()

            outputs = model(srm, lips, mfcc)

            prob_m = torch.sigmoid(outputs["logit_m"]).squeeze(-1).cpu().numpy()
            prob_v = torch.sigmoid(outputs["logit_v"]).squeeze(-1).cpu().numpy()
            prob_a = torch.sigmoid(outputs["logit_a"]).squeeze(-1).cpu().numpy()

            all_y_m.extend(y_m.tolist())
            all_y_v.extend(y_v.tolist())
            all_y_a.extend(y_a.tolist())

            all_prob_m.extend(prob_m.tolist() if prob_m.ndim > 0 else [float(prob_m)])
            all_prob_v.extend(prob_v.tolist() if prob_v.ndim > 0 else [float(prob_v)])
            all_prob_a.extend(prob_a.tolist() if prob_a.ndim > 0 else [float(prob_a)])

            all_categories.extend(batch["category"])
            all_clip_ids.extend(batch["clip_id"])

    y_true = np.array(all_y_m)
    y_prob = np.array(all_prob_m)
    # Strictly use frozen validation threshold for binary decision
    y_pred = (y_prob >= operating_threshold).astype(int)

    # 4. Binary Multimodal Metrics (using frozen threshold_m)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    real_precision = round(tn / (tn + fn), 4) if (tn + fn) > 0 else None
    real_recall = round(tn / (tn + fp), 4) if (tn + fp) > 0 else None
    fake_precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    fake_recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None

    acc = round(float(accuracy_score(y_true, y_pred)), 4)
    macro_f1 = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)

    n_classes = len(np.unique(y_true))
    if n_classes > 1:
        roc_auc = round(float(roc_auc_score(y_true, y_prob)), 4)
        diagnostic_test_eer, diagnostic_sweep_th = compute_eer(y_true, y_prob)
        diagnostic_test_eer = round(diagnostic_test_eer, 4)
        diagnostic_sweep_th = round(diagnostic_sweep_th, 4)
    else:
        roc_auc = None
        diagnostic_test_eer = None
        diagnostic_sweep_th = None
        logger.warning("Single-class test set detected: ROC-AUC and EER are mathematically undefined.")

    # 5. Visual Head Evaluation (at frozen threshold_v)
    valid_v = [(yp, yt, cat) for yp, yt, cat in zip(all_prob_v, all_y_v, all_categories) if yt >= 0]
    if valid_v:
        y_v_pred = np.array([1 if p >= frozen_th_v else 0 for p, _, _ in valid_v])
        y_v_true = np.array([yt for _, yt, _ in valid_v])
        vis_acc = round(float(accuracy_score(y_v_true, y_v_pred)), 4)
        vis_f1 = round(float(f1_score(y_v_true, y_v_pred, zero_division=0)), 4)
        vis_prec = round(float(precision_score(y_v_true, y_v_pred, zero_division=0)), 4)
        vis_rec = round(float(recall_score(y_v_true, y_v_pred, zero_division=0)), 4)

        # Performance on specific categories:
        v_fake_samples = [yp >= frozen_th_v for yp, _, cat in valid_v if cat in ("RAFV", "FAFV")]
        vis_fake_rate = round(float(np.mean(v_fake_samples)), 4) if v_fake_samples else None
        v_real_samples = [yp < frozen_th_v for yp, _, cat in valid_v if cat in ("RARV", "FARV")]
        vis_real_rate = round(float(np.mean(v_real_samples)), 4) if v_real_samples else None
    else:
        vis_acc = vis_f1 = vis_prec = vis_rec = vis_fake_rate = vis_real_rate = None

    # 6. Audio Head Evaluation (at frozen threshold_a)
    valid_a = [(yp, yt, cat) for yp, yt, cat in zip(all_prob_a, all_y_a, all_categories) if yt >= 0]
    if valid_a:
        y_a_pred = np.array([1 if p >= frozen_th_a else 0 for p, _, _ in valid_a])
        y_a_true = np.array([yt for _, yt, _ in valid_a])
        aud_acc = round(float(accuracy_score(y_a_true, y_a_pred)), 4)
        aud_f1 = round(float(f1_score(y_a_true, y_a_pred, zero_division=0)), 4)
        aud_prec = round(float(precision_score(y_a_true, y_a_pred, zero_division=0)), 4)
        aud_rec = round(float(recall_score(y_a_true, y_a_pred, zero_division=0)), 4)

        # Performance on specific categories:
        a_fake_samples = [yp >= frozen_th_a for yp, _, cat in valid_a if cat in ("FARV", "FAFV")]
        aud_fake_rate = round(float(np.mean(a_fake_samples)), 4) if a_fake_samples else None
        a_real_samples = [yp < frozen_th_a for yp, _, cat in valid_a if cat in ("RARV", "RAFV")]
        aud_real_rate = round(float(np.mean(a_real_samples)), 4) if a_real_samples else None
    else:
        aud_acc = aud_f1 = aud_prec = aud_rec = aud_fake_rate = aud_real_rate = None

    # 7. Four-Class Forensic Evaluation (RARV, RAFV, FARV, FAFV)
    CATEGORIES = ["RARV", "RAFV", "FARV", "FAFV"]
    all_pred_categories = []
    for p_v, p_a in zip(all_prob_v, all_prob_a):
        v_fake = p_v >= frozen_th_v
        a_fake = p_a >= frozen_th_a
        if a_fake and v_fake:
            all_pred_categories.append("FAFV")
        elif a_fake and not v_fake:
            all_pred_categories.append("FARV")
        elif not a_fake and v_fake:
            all_pred_categories.append("RAFV")
        else:
            all_pred_categories.append("RARV")

    # 4x4 Confusion Matrix: cm[true_cat][pred_cat]
    cm_4class = {tc: {pc: 0 for pc in CATEGORIES} for tc in CATEGORIES}
    for tc, pc in zip(all_categories, all_pred_categories):
        if tc in cm_4class and pc in cm_4class[tc]:
            cm_4class[tc][pc] += 1

    # Per-Class 4-Way Metrics
    four_class_metrics = {}
    valid_f1_list = []
    total_4c_correct = 0
    total_4c_samples = len(all_categories)

    for c in CATEGORIES:
        tp_c = cm_4class[c][c]
        fp_c = sum(cm_4class[other][c] for other in CATEGORIES if other != c)
        fn_c = sum(cm_4class[c][other] for other in CATEGORIES if other != c)
        tn_c = sum(
            cm_4class[row][col]
            for row in CATEGORIES if row != c
            for col in CATEGORIES if col != c
        )
        support_c = tp_c + fn_c
        total_4c_correct += tp_c

        prec_c = round(tp_c / (tp_c + fp_c), 4) if (tp_c + fp_c) > 0 else None
        rec_c = round(tp_c / (tp_c + fn_c), 4) if (tp_c + fn_c) > 0 else None
        if prec_c is not None and rec_c is not None and (prec_c + rec_c) > 0:
            f1_c = round(2.0 * prec_c * rec_c / (prec_c + rec_c), 4)
            valid_f1_list.append(f1_c)
        else:
            f1_c = None

        four_class_metrics[c] = {
            "true_positives": tp_c,
            "false_positives": fp_c,
            "false_negatives": fn_c,
            "true_negatives": tn_c,
            "support": support_c,
            "precision": prec_c,
            "recall": rec_c,
            "f1": f1_c,
        }

    four_class_acc = round(total_4c_correct / max(1, total_4c_samples), 4)
    four_class_macro_f1 = round(float(np.mean(valid_f1_list)), 4) if valid_f1_list else None

    # Modality breakdown (binary expected vs predicted)
    cat_stats: Dict[str, Dict[str, Any]] = {}
    for cat in CATEGORIES:
        indices = [i for i, c in enumerate(all_categories) if c == cat]
        if indices:
            cat_preds = y_pred[indices]
            expected_label = 0 if cat == "RARV" else 1
            correct = int(np.sum(cat_preds == expected_label))
            accuracy = round(correct / len(indices), 4)
            cat_stats[cat] = {
                "total_samples": len(indices),
                "correct_predictions": correct,
                "accuracy": accuracy,
                "expected_label": expected_label,
            }
        else:
            cat_stats[cat] = {
                "total_samples": 0,
                "note": "No test samples available for this category",
            }

    # 8. Construct Comprehensive Evaluation Result Dictionary
    evaluation_result = {
        "status": "success",
        "dataset_info": {
            "test_sample_count": len(test_ds),
            "class_distribution": {
                "real_samples (y_m=0)": int(np.sum(y_true == 0)),
                "fake_samples (y_m=1)": int(np.sum(y_true == 1)),
                "four_class_counts": {c: all_categories.count(c) for c in CATEGORIES},
            },
        },
        "model_info": {
            "checkpoint_path": str(ckpt_path),
            "checkpoint_size_mb": ckpt_size_mb,
            "total_parameters": total_params,
            "parameter_budget_limit": MAX_TOTAL_PARAMS,
            "operating_threshold": operating_threshold,
            "operating_threshold_m": frozen_th_m,
            "operating_threshold_v": frozen_th_v,
            "operating_threshold_a": frozen_th_a,
            "operating_threshold_source": "frozen_validation_checkpoint" if threshold is None else "manual_override",
            "optimal_eer_threshold": diagnostic_sweep_th,
            "diagnostic_eer_sweep_threshold": diagnostic_sweep_th,
            "test_integrity_guarantee": (
                "The operating threshold was calibrated strictly on validation data "
                "prior to test evaluation and never touched test labels. The diagnostic EER "
                "sweep threshold is reported solely as an empirical curve property."
            ),
        },
        "four_class_evaluation": {
            "confusion_matrix_4x4": cm_4class,
            "per_class_metrics": four_class_metrics,
            "macro_f1": four_class_macro_f1,
            "overall_accuracy": four_class_acc,
        },
        "binary_multimodal_evaluation": {
            "confusion_matrix": {
                "true_positives (TP - Fake correctly flagged)": tp,
                "true_negatives (TN - Real correctly passed)": tn,
                "false_positives (FP - Real falsely flagged as Fake)": fp,
                "false_negatives (FN - Fake missed as Real)": fn,
            },
            "overall_accuracy": acc,
            "roc_auc": roc_auc,
            "eer": diagnostic_test_eer,
            "macro_f1": macro_f1,
            "real_class": {
                "precision": real_precision,
                "recall_specificity": real_recall,
            },
            "fake_class": {
                "precision": fake_precision,
                "recall_sensitivity": fake_recall,
            },
        },
        "visual_head_evaluation": {
            "threshold": frozen_th_v,
            "accuracy": vis_acc,
            "precision": vis_prec,
            "recall": vis_rec,
            "f1": vis_f1,
            "visual_fake_detection_rate (RAFV+FAFV)": vis_fake_rate,
            "visual_real_pass_rate (RARV+FARV)": vis_real_rate,
        },
        "audio_head_evaluation": {
            "threshold": frozen_th_a,
            "accuracy": aud_acc,
            "precision": aud_prec,
            "recall": aud_rec,
            "f1": aud_f1,
            "audio_fake_detection_rate (FARV+FAFV)": aud_fake_rate,
            "audio_real_pass_rate (RARV+RAFV)": aud_real_rate,
        },
        "confusion_matrix": {
            "true_positives (TP - Fake correctly flagged)": tp,
            "true_negatives (TN - Real correctly passed)": tn,
            "false_positives (FP - Real falsely flagged as Fake)": fp,
            "false_negatives (FN - Fake missed as Real)": fn,
        },
        "classification_metrics": {
            "overall_accuracy": acc,
            "roc_auc": roc_auc,
            "eer": diagnostic_test_eer,
            "diagnostic_test_eer": diagnostic_test_eer,
            "macro_f1": macro_f1,
            "visual_head_accuracy": vis_acc,
            "audio_head_accuracy": aud_acc,
            "real_class": {
                "precision": real_precision,
                "recall_specificity": real_recall,
            },
            "fake_class": {
                "precision": fake_precision,
                "recall_sensitivity": fake_recall,
            },
        },
        "modality_breakdown": cat_stats,
        "undefined_metrics_explanation": (
            "ROC-AUC and EER require both positive (fake) and negative (real) classes in the test split. "
            "If only one class is present, they evaluate to None/undefined. "
            "4-class precision/recall are undefined if no samples are predicted for that class."
        ),
    }

    # Print Formatted Comprehensive Report
    print("=" * 72)
    print("      INDEPENDENT MODEL EVALUATION REPORT (UNTOUCHED TEST SPLIT)     ")
    print("=" * 72)
    print(f"Checkpoint:           {ckpt_path.name} ({ckpt_size_mb} MB)")
    print(f"Parameters:           {total_params:,} / {MAX_TOTAL_PARAMS:,} limit")
    print(f"Test Samples:         {len(test_ds)} (Real: {np.sum(y_true == 0)}, Fake: {np.sum(y_true == 1)})")
    print(f"Operating Thresholds: Multimodal={frozen_th_m:.4f}, Visual={frozen_th_v:.4f}, Audio={frozen_th_a:.4f}")
    print("-" * 72)
    print("1. FOUR-CLASS FORENSIC DIAGNOSIS (RARV, RAFV, FARV, FAFV):")
    print(f"   Overall 4-Way Accuracy: {four_class_acc * 100:.2f}%")
    if four_class_macro_f1 is not None:
        print(f"   4-Class Macro F1:       {four_class_macro_f1:.4f}")
    print("\n   Four-Class Confusion Matrix (Rows: Ground Truth, Cols: Predicted):")
    print(f"   {'True \\ Pred':<12} {'RARV':<8} {'RAFV':<8} {'FARV':<8} {'FAFV':<8}")
    for tc in CATEGORIES:
        row_str = " ".join(f"{cm_4class[tc][pc]:<8}" for pc in CATEGORIES)
        print(f"   {tc:<12} {row_str}")

    print("\n   Per-Class 4-Way Diagnostic Performance:")
    print(f"   {'Category':<10} {'Support':<8} {'Precision':<12} {'Recall':<12} {'F1-Score':<10}")
    for tc in CATEGORIES:
        m = four_class_metrics[tc]
        p_str = f"{m['precision']:.4f}" if m['precision'] is not None else "N/A"
        r_str = f"{m['recall']:.4f}" if m['recall'] is not None else "N/A"
        f_str = f"{m['f1']:.4f}" if m['f1'] is not None else "N/A"
        print(f"   {tc:<10} {m['support']:<8} {p_str:<12} {r_str:<12} {f_str:<10}")

    print("-" * 72)
    print("2. SEPARATE MODALITY HEAD PERFORMANCE:")
    if vis_acc is not None:
        print(f"   Visual Head  (th={frozen_th_v:.2f}): Acc={vis_acc*100:.1f}%, Fake Sensitivity={vis_fake_rate or 0*100:.1f}%, Real Specificity={vis_real_rate or 0*100:.1f}%")
    if aud_acc is not None:
        print(f"   Audio Head   (th={frozen_th_a:.2f}): Acc={aud_acc*100:.1f}%, Fake Sensitivity={aud_fake_rate or 0*100:.1f}%, Real Specificity={aud_real_rate or 0*100:.1f}%")

    print("-" * 72)
    print("3. BINARY MULTIMODAL DETECTION (REAL vs FAKE):")
    print(f"   Accuracy:             {acc * 100:.2f}%")
    if roc_auc is not None and diagnostic_test_eer is not None:
        print(f"   ROC-AUC:              {roc_auc:.4f}")
        print(f"   Diagnostic Test EER:  {diagnostic_test_eer * 100:.2f}%")
    print(f"   Macro F1 Score:       {macro_f1:.4f}")
    print(f"   TP: {tp:<5} FP: {fp:<5} FN: {fn:<5} TN: {tn:<5}")
    print("=" * 72)

    return evaluation_result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Evaluate deepfake model checkpoint on test split")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Path to checkpoint")
    parser.add_argument("--data-dir", type=str, default="cached_features", help="Path to cached features")
    parser.add_argument("--splits-json", type=str, default="splits.json", help="Path to splits manifest")
    parser.add_argument("--threshold", type=float, default=None, help="Operating threshold override")
    args = parser.parse_args()

    res = evaluate_checkpoint(
        checkpoint_path=Path(args.checkpoint),
        data_dir=Path(args.data_dir),
        splits_path=Path(args.splits_json),
        threshold=args.threshold,
    )
