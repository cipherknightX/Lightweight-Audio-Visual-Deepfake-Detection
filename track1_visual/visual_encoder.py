"""
visual_encoder.py
─────────────────
Lightweight visual encoder for Audio-Visual Deepfake Detection.

Architecture:
- MobileNetV3-Small feature extractor backbone (spatial SRM residual processing)
- Temporal average pooling across the 25 frames
- 1D-CNN lip geometry projection branch (MediaPipe geometric metrics)
- Fused projection head with L2-normalized 128-D embedding

Parameter budget: STRICTLY < 2,500,000 parameters.
Input shapes:
  srm:  [B, 25, 3, 112, 112] (float32)
  lips: [B, 25, 3]           (float32)
Output shape:
  f_v:  [B, 128]             (float32, L2-normalized)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# ---------------------------------------------------------------------------
# Ensure repo root is on sys.path
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import EMBED_DIM, NUM_FRAMES, FACE_SIZE, NUM_SRM_CHANNELS, NUM_LIP_FEATURES

logger = logging.getLogger(__name__)

# Budget constant
MAX_VISUAL_PARAMS = 2_500_000


class LipGeometryEncoder(nn.Module):
    """
    Lightweight 1D-CNN encoder for temporal lip geometry features.
    Processes [B, 25, 3] -> [B, 32].
    """

    def __init__(self, in_features: int = NUM_LIP_FEATURES, out_features: int = 32):
        super().__init__()
        self.conv1 = nn.Conv1d(in_features, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(16, out_features, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_features)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, lips: torch.Tensor) -> torch.Tensor:
        # lips: [B, 25, 3] -> transpose to [B, 3, 25] for Conv1d
        x = lips.transpose(1, 2)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).flatten(1)  # [B, out_features]
        return x


class VisualEncoder(nn.Module):
    """
    Lightweight visual encoder combining MobileNetV3-Small features and
    temporal lip geometry.

    Parameter budget: < 2,500,000 parameters.
    """

    def __init__(self, embed_dim: int = EMBED_DIM, pretrained: bool = False):
        super().__init__()
        self.embed_dim = embed_dim

        # Backbone: MobileNetV3-Small feature extractor only (~927K params)
        # Note: We do NOT use the 1000-class classifier which adds ~1.6M params.
        if pretrained:
            try:
                mobilenet = models.mobilenet_v3_small(
                    weights=models.MobileNet_V3_Small_Weights.DEFAULT
                )
                logger.info("Loaded pretrained MobileNetV3-Small weights.")
            except Exception as e:
                logger.warning("Could not download pretrained weights (%s), initializing randomly.", e)
                mobilenet = models.mobilenet_v3_small(weights=None)
        else:
            mobilenet = models.mobilenet_v3_small(weights=None)

        self.backbone = mobilenet.features
        self.spatial_pool = nn.AdaptiveAvgPool2d((1, 1))

        # MobileNetV3-Small features output 576 channels
        backbone_dim = 576
        lip_dim = 32

        # Lip geometry branch
        self.lip_encoder = LipGeometryEncoder(in_features=NUM_LIP_FEATURES, out_features=lip_dim)

        # Fusion projection head
        fused_dim = backbone_dim + lip_dim  # 576 + 32 = 608
        self.projection = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, embed_dim),
        )

        # Validate budget on init
        self._param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert self._param_count < MAX_VISUAL_PARAMS, (
            f"VisualEncoder exceeded parameter budget! Got {self._param_count:,}, "
            f"maximum allowed is {MAX_VISUAL_PARAMS:,}"
        )
        logger.info("VisualEncoder initialized with %d trainable parameters (budget: %d)",
                    self._param_count, MAX_VISUAL_PARAMS)

    @property
    def param_count(self) -> int:
        return self._param_count

    def forward(self, srm: torch.Tensor, lips: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for visual feature extraction.

        Args:
            srm:  Tensor of shape [B, 25, 3, 112, 112], dtype float32
            lips: Tensor of shape [B, 25, 3], dtype float32

        Returns:
            f_v:  L2-normalized Tensor of shape [B, 128], dtype float32
        """
        b, t, c, h, w = srm.shape

        # 1. Reshape frames to batch dimension for 2D CNN backbone: [B*T, 3, 112, 112]
        srm_flat = srm.view(b * t, c, h, w)

        # 2. Extract spatial features
        feat = self.backbone(srm_flat)  # [B*T, 576, 4, 4]
        feat = self.spatial_pool(feat).flatten(1)  # [B*T, 576]

        # 3. Reshape back to [B, T, 576] and temporally average pool
        feat = feat.view(b, t, -1)
        spatial_emb = feat.mean(dim=1)  # [B, 576]

        # 4. Extract lip geometry features: [B, 32]
        lip_emb = self.lip_encoder(lips)

        # 5. Concatenate multimodal visual features: [B, 608]
        fused = torch.cat([spatial_emb, lip_emb], dim=-1)

        # 6. Project to embedding dimension: [B, 128]
        # Safety for BatchNorm1d with batch size 1 in training mode:
        if b == 1 and self.training:
            # Temporarily set eval for projection BN to avoid crash
            self.projection[1].eval()
            f_v = self.projection(fused)
            self.projection[1].train()
        else:
            f_v = self.projection(fused)

        # 7. L2-normalize
        f_v = F.normalize(f_v, p=2, dim=-1)

        return f_v


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

    print("Running VisualEncoder self-test...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = VisualEncoder(embed_dim=128, pretrained=False).to(device)
    total_params = model.param_count
    print(f"Total trainable parameters: {total_params:,} (Budget: {MAX_VISUAL_PARAMS:,})")
    assert total_params < MAX_VISUAL_PARAMS, f"Budget exceeded: {total_params}"

    # Test batch size 2
    b = 2
    srm_dummy = torch.randn(b, NUM_FRAMES, NUM_SRM_CHANNELS, FACE_SIZE, FACE_SIZE, device=device)
    lips_dummy = torch.randn(b, NUM_FRAMES, NUM_LIP_FEATURES, device=device)

    f_v = model(srm_dummy, lips_dummy)
    print(f"Output shape (B={b}): {f_v.shape}, dtype: {f_v.dtype}")

    assert f_v.shape == (b, 128), f"Expected shape ({b}, 128), got {f_v.shape}"
    assert f_v.dtype == torch.float32, f"Expected float32, got {f_v.dtype}"

    # Check L2 normalization
    norms = torch.norm(f_v, p=2, dim=-1)
    print(f"L2 norms: {norms.detach().cpu().numpy()}")
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), "Embeddings are not L2-normalized!"

    # Test backward pass
    loss = f_v.sum()
    loss.backward()
    print("Backward pass: SUCCESS")

    # Test batch size 1 (train mode safety)
    model.train()
    srm_1 = torch.randn(1, NUM_FRAMES, NUM_SRM_CHANNELS, FACE_SIZE, FACE_SIZE, device=device)
    lips_1 = torch.randn(1, NUM_FRAMES, NUM_LIP_FEATURES, device=device)
    f_v_1 = model(srm_1, lips_1)
    assert f_v_1.shape == (1, 128), f"Batch 1 shape mismatch: {f_v_1.shape}"
    print("Batch size 1 training pass: SUCCESS")

    # Test eval mode
    model.eval()
    with torch.no_grad():
        f_v_eval = model(srm_dummy, lips_dummy)
    assert f_v_eval.shape == (b, 128)
    print("Eval mode pass: SUCCESS")

    print("\nVisualEncoder self-test PASSED.")
