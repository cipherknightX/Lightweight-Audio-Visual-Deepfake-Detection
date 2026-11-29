"""
train.py
────────
Model Training and Evaluation Engine for Audio-Visual Deepfake Detection.

Features:
- AdamW optimizer (default lr=1e-3, weight_decay=1e-4).
- CosineAnnealingLR scheduler.
- Reproducible random seed setting across torch, numpy, and python random.
- CompositeAVLoss with automatic masking of missing modality labels.
- Evaluation metrics: Accuracy, Precision, Recall, F1, ROC-AUC, Equal Error Rate (EER).
- Ablations:
    --no-reg: Disables LCMR and LWMR regularization (weights = 0.0).
    --audio-only: Freezes visual encoder, zeros visual input, trains/evaluates on audio stream.
- Checkpointing: Saves checkpoints/best_model.pth with exact schema:
    {model_state_dict, embed_dim, threshold, val_auc, total_params}
- Saves full training history log (train_history.json).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Ensure repo root is on sys.path
# ---------------------------------------------------------------------------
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
from track2_audio_train.losses import CompositeAVLoss

logger = logging.getLogger("train")


def set_seed(seed: int = 42) -> None:
    """Sets deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info("Random seed set to %d", seed)


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """
    Computes Equal Error Rate (EER) and the corresponding optimal threshold.
    EER is the point on the ROC curve where False Positive Rate == False Negative Rate.

    Returns:
        (eer, threshold)
    """
    if len(np.unique(y_true)) < 2:
        return 0.0, 0.5

    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr

    # Edge cases
    if len(fpr) < 2:
        return 0.0, 0.5

    try:
        # Root finding for fpr == fnr
        eer = float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))
        thresh = float(interp1d(fpr, thresholds)(eer))
        return eer, thresh
    except Exception:
        # Fallback: discrete minimum difference
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        eer = float((fpr[idx] + fnr[idx]) / 2.0)
        thresh = float(thresholds[idx])
        return eer, thresh


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Computes comprehensive binary classification evaluation metrics.
    Handles single-class or unbalanced edge cases safely without crashing.
    """
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # ROC-AUC calculation
    try:
        if len(np.unique(y_true)) > 1:
            auc = float(roc_auc_score(y_true, y_prob))
        else:
            auc = 0.5
    except Exception as e:
        logger.warning("ROC-AUC computation exception: %s", e)
        auc = 0.5

    # EER calculation
    eer, optimal_th = compute_eer(y_true, y_prob)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "eer": round(eer, 4),
        "optimal_threshold": round(optimal_th, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: CompositeAVLoss,
    device: torch.device,
    clip_grad: float = 1.0,
    audio_only: bool = False,
) -> Dict[str, float]:
    """Executes one training epoch."""
    model.train()
    if audio_only:
        model.visual_encoder.eval()

    total_loss = 0.0
    total_ce = 0.0
    total_lcmr = 0.0
    total_lwmr = 0.0
    steps = 0

    for batch in loader:
        srm = batch["srm"].to(device)
        lips = batch["lips"].to(device)
        mfcc = batch["mfcc"].to(device)
        y_m = batch["y_m"].to(device)
        y_v = batch["y_v"].to(device)
        y_a = batch["y_a"].to(device)

        if audio_only:
            # Zero out visual features so fusion operates solely on audio
            srm = torch.zeros_like(srm)
            lips = torch.zeros_like(lips)

        optimizer.zero_grad()

        outputs = model(srm, lips, mfcc)

        loss, loss_dict = criterion(outputs, y_m, y_v, y_a)

        loss.backward()

        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)

        optimizer.step()

        total_loss += loss_dict["loss_total"]
        total_ce += loss_dict["loss_ce"]
        total_lcmr += loss_dict["loss_lcmr"]
        total_lwmr += loss_dict["loss_lwmr"]
        steps += 1

    return {
        "loss_total": round(total_loss / max(1, steps), 4),
        "loss_ce": round(total_ce / max(1, steps), 4),
        "loss_lcmr": round(total_lcmr / max(1, steps), 4),
        "loss_lwmr": round(total_lwmr / max(1, steps), 4),
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: CompositeAVLoss,
    device: torch.device,
    audio_only: bool = False,
    threshold: float = 0.5,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Evaluates model performance on validation or test split."""
    model.eval()

    total_loss = 0.0
    total_ce = 0.0
    steps = 0

    all_y_m = []
    all_y_v = []
    all_y_a = []
    all_prob_m = []
    all_prob_v = []
    all_prob_a = []

    with torch.no_grad():
        for batch in loader:
            srm = batch["srm"].to(device)
            lips = batch["lips"].to(device)
            mfcc = batch["mfcc"].to(device)
            y_m = batch["y_m"].to(device)
            y_v = batch["y_v"].to(device)
            y_a = batch["y_a"].to(device)

            if audio_only:
                srm = torch.zeros_like(srm)
                lips = torch.zeros_like(lips)

            outputs = model(srm, lips, mfcc)
            loss, loss_dict = criterion(outputs, y_m, y_v, y_a)

            total_loss += loss_dict["loss_total"]
            total_ce += loss_dict["loss_ce"]
            steps += 1

            # Convert raw logits to probabilities
            if audio_only:
                # In audio-only mode, audio logit is the primary prediction
                prob_m = torch.sigmoid(outputs["logit_a"]).squeeze(-1).cpu().numpy()
            else:
                prob_m = torch.sigmoid(outputs["logit_m"]).squeeze(-1).cpu().numpy()

            prob_v = torch.sigmoid(outputs["logit_v"]).squeeze(-1).cpu().numpy()
            prob_a = torch.sigmoid(outputs["logit_a"]).squeeze(-1).cpu().numpy()

            all_y_m.extend(y_m.cpu().numpy().tolist())
            all_y_v.extend(y_v.cpu().numpy().tolist())
            all_y_a.extend(y_a.cpu().numpy().tolist())

            all_prob_m.extend(prob_m.tolist() if prob_m.ndim > 0 else [float(prob_m)])
            all_prob_v.extend(prob_v.tolist() if prob_v.ndim > 0 else [float(prob_v)])
            all_prob_a.extend(prob_a.tolist() if prob_a.ndim > 0 else [float(prob_a)])

    y_true_m = np.array(all_y_m)
    y_prob_m = np.array(all_prob_m)

    # 1. Multimodal head calibration
    metrics = compute_metrics(y_true_m, y_prob_m, threshold=threshold)
    metrics["optimal_threshold_m"] = metrics["optimal_threshold"]

    # 2. Independent visual head calibration (filter unannotated labels < 0)
    y_true_v = np.array(all_y_v)
    y_prob_v = np.array(all_prob_v)
    valid_v = y_true_v >= 0
    if valid_v.sum() > 0 and len(np.unique(y_true_v[valid_v])) > 1:
        eer_v, th_v = compute_eer(y_true_v[valid_v], y_prob_v[valid_v])
        metrics["optimal_threshold_v"] = round(th_v, 4)
        metrics["eer_v"] = round(eer_v, 4)
    else:
        metrics["optimal_threshold_v"] = 0.5
        metrics["eer_v"] = None

    # 3. Independent audio head calibration (filter unannotated labels < 0)
    y_true_a = np.array(all_y_a)
    y_prob_a = np.array(all_prob_a)
    valid_a = y_true_a >= 0
    if valid_a.sum() > 0 and len(np.unique(y_true_a[valid_a])) > 1:
        eer_a, th_a = compute_eer(y_true_a[valid_a], y_prob_a[valid_a])
        metrics["optimal_threshold_a"] = round(th_a, 4)
        metrics["eer_a"] = round(eer_a, 4)
    else:
        metrics["optimal_threshold_a"] = 0.5
        metrics["eer_a"] = None

    loss_stats = {
        "loss_total": round(total_loss / max(1, steps), 4),
        "loss_ce": round(total_ce / max(1, steps), 4),
    }

    return metrics, loss_stats


def train_model(
    data_dir: Path,
    splits_path: Path,
    checkpoint_dir: Path,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    no_reg: bool = False,
    audio_only: bool = False,
    device_str: str = "auto",
    clip_grad: float = 1.0,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """Main training execution function."""
    set_seed(seed)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    logger.info("Using device: %s", device)
    if device.type == "cuda":
        logger.info("CUDA Device: %s", torch.cuda.get_device_name(0))

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 1. Datasets & Loaders
    train_ds = AVDeepfakeDataset(data_dir=data_dir, split="train", splits_path=splits_path)
    val_ds = AVDeepfakeDataset(data_dir=data_dir, split="val", splits_path=splits_path)

    if len(train_ds) == 0:
        raise ValueError(f"Train split is empty in {data_dir} using {splits_path}")

    train_loader = get_dataloader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = get_dataloader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    logger.info("Dataset loaded: %d train samples, %d val samples", len(train_ds), len(val_ds))

    # 2. Model Initialization
    model = FullAVModel().to(device)
    total_params = model.total_params
    logger.info("FullAVModel parameters: %d (Budget: %d)", total_params, MAX_TOTAL_PARAMS)

    # 3. Ablations
    if audio_only:
        logger.info("Ablation: --audio-only enabled. Freezing visual encoder.")
        for p in model.visual_encoder.parameters():
            p.requires_grad = False

    # Loss configuration
    if no_reg:
        logger.info("Ablation: --no-reg enabled. Disabling LCMR and LWMR (weights = 0.0).")
        criterion = CompositeAVLoss(weight_ce=1.0, weight_lcmr=0.0, weight_lwmr=0.0).to(device)
    else:
        criterion = CompositeAVLoss(weight_ce=1.0, weight_lcmr=0.25, weight_lwmr=0.25).to(device)

    # 4. Optimizer & Scheduler
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # 5. Training Loop
    best_val_auc = -1.0
    best_checkpoint_path = checkpoint_dir / "best_model.pth"
    history: List[Dict[str, Any]] = []

    num_epochs = 1 if smoke_test else epochs

    logger.info("Starting training for %d epochs...", num_epochs)

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            clip_grad=clip_grad,
            audio_only=audio_only,
        )

        val_metrics, val_loss = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            audio_only=audio_only,
        )

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        epoch_record = {
            "epoch": epoch,
            "lr": current_lr,
            "train": train_loss,
            "val_loss": val_loss,
            "val_metrics": val_metrics,
        }
        history.append(epoch_record)

        logger.info(
            "Epoch %d/%d | Train Loss: %.4f | Val Loss: %.4f | Val AUC: %.4f | Val Acc: %.4f | Val EER: %.4f",
            epoch, num_epochs, train_loss["loss_total"], val_loss["loss_total"],
            val_metrics["roc_auc"], val_metrics["accuracy"], val_metrics["eer"],
        )

        # Checkpoint saving on best validation ROC-AUC
        val_auc = val_metrics["roc_auc"]
        if val_auc >= best_val_auc or epoch == 1:
            best_val_auc = val_auc
            checkpoint_payload = {
                "model_state_dict": model.state_dict(),
                "embed_dim": EMBED_DIM,
                "threshold": float(val_metrics["optimal_threshold"]),
                "threshold_m": float(val_metrics.get("optimal_threshold_m", val_metrics["optimal_threshold"])),
                "threshold_v": float(val_metrics.get("optimal_threshold_v", 0.5)),
                "threshold_a": float(val_metrics.get("optimal_threshold_a", 0.5)),
                "val_auc": float(best_val_auc),
                "total_params": total_params,
                "epoch": epoch,
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "ablations": {
                    "no_reg": no_reg,
                    "audio_only": audio_only,
                },
            }
            torch.save(checkpoint_payload, str(best_checkpoint_path))
            logger.info("Saved best checkpoint to %s (Val AUC: %.4f)", best_checkpoint_path, best_val_auc)

    # Save training history
    history_path = checkpoint_dir / "train_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    logger.info("Saved training history to %s", history_path)

    return {
        "best_val_auc": best_val_auc,
        "best_checkpoint": str(best_checkpoint_path),
        "history": history,
        "total_params": total_params,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train Audio-Visual Deepfake Detector")
    parser.add_argument("--data-dir", type=str, default="cached_features", help="Path to cached features")
    parser.add_argument("--splits-json", type=str, default="splits.json", help="Path to splits manifest")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (AdamW)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="Execution device (cpu/cuda/auto)")
    parser.add_argument("--no-reg", action="store_true", help="Ablation: Disable LCMR and LWMR loss")
    parser.add_argument("--audio-only", action="store_true", help="Ablation: Train audio-only model")
    parser.add_argument("--clip-grad", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1 quick epoch to verify pipeline")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

    data_dir = Path(args.data_dir)
    splits_path = Path(args.splits_json)
    checkpoint_dir = Path(args.checkpoint_dir)

    train_model(
        data_dir=data_dir,
        splits_path=splits_path,
        checkpoint_dir=checkpoint_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        no_reg=args.no_reg,
        audio_only=args.audio_only,
        device_str=args.device,
        clip_grad=args.clip_grad,
        smoke_test=args.smoke_test,
    )
