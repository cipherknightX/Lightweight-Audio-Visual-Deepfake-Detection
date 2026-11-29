"""
losses.py
─────────
Composite Audio-Visual Loss function for Deepfake Detection.

Formulation:
    L_total = 1.0 * L_CE + 0.25 * L_LCMR + 0.25 * L_LWMR

Components:
1. L_CE (Multimodal Classification):
   Standard Binary Cross-Entropy with logits on fused multimodal logit_m vs ground-truth y_m.

2. L_LCMR (Local Cross-Modality Contrastive Regularization):
   Pulls authentic pairs together (minimizing Euclidean distance D = ||f_v - f_a||_2)
   and pushes manipulated pairs apart beyond margin m = 0.2:
       L_pos = D^2
       L_neg = max(0, m - D)^2
       L_LCMR = (1 - y_pair) * L_pos + y_pair * L_neg

   Authentic vs Manipulated Pair Definition:
   - Authentic Pair (y_pair = 0): Both audio and video are genuine (RARV, y_m = 0, y_v = 0, y_a = 0).
     The audio and visual streams belong to the same original recording and temporal sync.
   - Manipulated Pair (y_pair = 1): At least one stream has been manipulated (RAFV, FARV, FAFV, y_m = 1).
     Cross-modal coherence/identity is broken.

3. L_LWMR (Local Within-Modality Regularization):
   Independent supervision on each modality using auxiliary heads:
       L_LWMR = BCE(logit_v, y_v) + BCE(logit_a, y_a)

Missing Modality Handling:
   If y_v or y_a is marked unavailable/missing (e.g. value < 0), that sample is masked
   out from the corresponding auxiliary loss rather than treating it as a genuine label.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Ensure repo root is on sys.path
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import (
    WEIGHT_CE,
    WEIGHT_LCMR,
    WEIGHT_LWMR,
    CONTRASTIVE_MARGIN,
)

logger = logging.getLogger(__name__)


class CompositeAVLoss(nn.Module):
    """
    Composite Multimodal Loss combining classification, cross-modality contrastive
    regularization, and auxiliary within-modality supervision.
    """

    def __init__(
        self,
        weight_ce: float = WEIGHT_CE,
        weight_lcmr: float = WEIGHT_LCMR,
        weight_lwmr: float = WEIGHT_LWMR,
        margin: float = CONTRASTIVE_MARGIN,
        eps: float = 1e-7,
    ):
        super().__init__()
        self.weight_ce = weight_ce
        self.weight_lcmr = weight_lcmr
        self.weight_lwmr = weight_lwmr
        self.margin = margin
        self.eps = eps

    def forward(
        self,
        model_outputs: Dict[str, torch.Tensor],
        y_m: torch.Tensor,
        y_v: torch.Tensor | None = None,
        y_a: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute composite loss.

        Args:
            model_outputs: Dict containing:
                "logit_m": [B, 1] raw multimodal logit
                "logit_v": [B, 1] raw visual logit
                "logit_a": [B, 1] raw audio logit
                "f_v":     [B, 128] L2-normalized visual embedding
                "f_a":     [B, 128] L2-normalized audio embedding
            y_m: Ground truth multimodal label [B] or [B, 1] (0 = Real, 1 = Fake)
            y_v: Optional ground truth visual label [B] or [B, 1] (0 = Real, 1 = Fake, -1 = Unavailable)
            y_a: Optional ground truth audio label [B] or [B, 1] (0 = Real, 1 = Fake, -1 = Unavailable)

        Returns:
            loss: Total composite scalar loss
            loss_dict: Dictionary with scalar values for logging
        """
        device = y_m.device
        logit_m = model_outputs["logit_m"].view(-1)
        logit_v = model_outputs["logit_v"].view(-1)
        logit_a = model_outputs["logit_a"].view(-1)
        f_v = model_outputs["f_v"]
        f_a = model_outputs["f_a"]

        y_m_flat = y_m.view(-1).float()

        # ------------------------------------------------------------------
        # 1. L_CE: Multimodal Classification Loss
        # ------------------------------------------------------------------
        # Mask out any invalid labels (e.g. < 0)
        valid_m = y_m_flat >= 0
        if valid_m.any():
            l_ce = F.binary_cross_entropy_with_logits(
                logit_m[valid_m], y_m_flat[valid_m]
            )
        else:
            l_ce = torch.tensor(0.0, device=device, requires_grad=True)

        # ------------------------------------------------------------------
        # 2. L_LCMR: Cross-Modality Contrastive Regularization
        # ------------------------------------------------------------------
        if self.weight_lcmr > 0.0 and valid_m.any():
            # Euclidean distance D between L2-normalized embeddings: D in [0, 2]
            diff = f_v - f_a
            # Add eps inside sqrt for numerical stability to prevent NaN gradient at D=0
            dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + self.eps)

            # y_pair: 0 for authentic pair (RARV), 1 for manipulated pair (RAFV/FARV/FAFV)
            y_pair = y_m_flat

            pos_loss = dist * dist  # Pull authentic pairs together
            neg_loss = F.relu(self.margin - dist) ** 2  # Push manipulated pairs apart

            lcmr_per_sample = (1.0 - y_pair) * pos_loss + y_pair * neg_loss
            l_lcmr = lcmr_per_sample[valid_m].mean()
            mean_dist = dist.mean().item()
        else:
            l_lcmr = torch.tensor(0.0, device=device)
            mean_dist = 0.0

        # ------------------------------------------------------------------
        # 3. L_LWMR: Within-Modality Supervision Loss
        # ------------------------------------------------------------------
        l_v = torch.tensor(0.0, device=device)
        l_a = torch.tensor(0.0, device=device)
        n_lwmr_terms = 0

        if self.weight_lwmr > 0.0:
            if y_v is not None:
                y_v_flat = y_v.view(-1).float()
                valid_v = y_v_flat >= 0
                if valid_v.any():
                    l_v = F.binary_cross_entropy_with_logits(logit_v[valid_v], y_v_flat[valid_v])
                    n_lwmr_terms += 1

            if y_a is not None:
                y_a_flat = y_a.view(-1).float()
                valid_a = y_a_flat >= 0
                if valid_a.any():
                    l_a = F.binary_cross_entropy_with_logits(logit_a[valid_a], y_a_flat[valid_a])
                    n_lwmr_terms += 1

            if n_lwmr_terms > 0:
                l_lwmr = l_v + l_a
            else:
                l_lwmr = torch.tensor(0.0, device=device)
        else:
            l_lwmr = torch.tensor(0.0, device=device)

        # ------------------------------------------------------------------
        # Total Weighted Loss
        # ------------------------------------------------------------------
        total_loss = (
            self.weight_ce * l_ce
            + self.weight_lcmr * l_lcmr
            + self.weight_lwmr * l_lwmr
        )

        loss_dict = {
            "loss_total": total_loss.item(),
            "loss_ce": l_ce.item(),
            "loss_lcmr": l_lcmr.item(),
            "loss_lwmr": l_lwmr.item(),
            "loss_v": l_v.item() if isinstance(l_v, torch.Tensor) else l_v,
            "loss_a": l_a.item() if isinstance(l_a, torch.Tensor) else l_a,
            "mean_dist": mean_dist,
        }

        return total_loss, loss_dict


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

    print("Running CompositeAVLoss self-test...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = CompositeAVLoss().to(device)

    # 4 synthetic categories:
    # 0: RARV (y_m=0, y_v=0, y_a=0)
    # 1: RAFV (y_m=1, y_v=1, y_a=0)
    # 2: FARV (y_m=1, y_v=0, y_a=1)
    # 3: FAFV (y_m=1, y_v=1, y_a=1)
    b = 4
    y_m = torch.tensor([0, 1, 1, 1], device=device)
    y_v = torch.tensor([0, 1, 0, 1], device=device)
    y_a = torch.tensor([0, 0, 1, 1], device=device)

    # Mock model outputs
    outputs = {
        "logit_m": torch.randn(b, 1, device=device, requires_grad=True),
        "logit_v": torch.randn(b, 1, device=device, requires_grad=True),
        "logit_a": torch.randn(b, 1, device=device, requires_grad=True),
        "f_v": F.normalize(torch.randn(b, 128, device=device, requires_grad=True), p=2, dim=-1),
        "f_a": F.normalize(torch.randn(b, 128, device=device, requires_grad=True), p=2, dim=-1),
    }

    loss, loss_dict = criterion(outputs, y_m, y_v, y_a)
    print(f"Total loss: {loss.item():.4f}")
    for k, v in loss_dict.items():
        print(f"  {k}: {v:.4f}")

    assert not torch.isnan(loss), "Loss produced NaN!"
    assert loss.item() > 0, "Loss must be positive"

    # Backward pass verification
    loss.backward()
    print("Backward pass: SUCCESS")

    # Test numerical stability with identical embeddings (dist = 0)
    f_ident = F.normalize(torch.randn(2, 128, device=device, requires_grad=True), p=2, dim=-1)
    outputs_ident = {
        "logit_m": torch.randn(2, 1, device=device, requires_grad=True),
        "logit_v": torch.randn(2, 1, device=device, requires_grad=True),
        "logit_a": torch.randn(2, 1, device=device, requires_grad=True),
        "f_v": f_ident,
        "f_a": f_ident.clone(),
    }
    loss_ident, _ = criterion(outputs_ident, torch.tensor([0, 1], device=device))
    loss_ident.backward()
    assert not torch.isnan(loss_ident), "NaN produced for dist=0 embeddings!"
    print("Zero-distance stability test: SUCCESS")

    # Test missing label handling (y_v=-1, y_a=-1)
    outputs_unlabeled = {
        "logit_m": torch.randn(2, 1, device=device, requires_grad=True),
        "logit_v": torch.randn(2, 1, device=device, requires_grad=True),
        "logit_a": torch.randn(2, 1, device=device, requires_grad=True),
        "f_v": F.normalize(torch.randn(2, 128, device=device, requires_grad=True), p=2, dim=-1),
        "f_a": F.normalize(torch.randn(2, 128, device=device, requires_grad=True), p=2, dim=-1),
    }
    y_unlabeled = torch.tensor([-1, -1], device=device)
    loss_unlab, dict_unlab = criterion(outputs_unlabeled, torch.tensor([1, 0], device=device), y_unlabeled, y_unlabeled)
    assert dict_unlab["loss_lwmr"] == 0.0, "Missing labels must produce 0.0 LWMR loss"
    loss_unlab.backward()
    print("Missing label handling: SUCCESS")

    print("\nCompositeAVLoss self-test PASSED.")
