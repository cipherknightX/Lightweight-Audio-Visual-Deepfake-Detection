"""
audio_fusion.py
───────────────
Audio encoder and multimodal fusion network for Audio-Visual Deepfake Detection.

Components:
- AudioEncoder: 3-layer 1D CNN + Global Average Pooling -> L2-normalized 128-D embedding (Budget < 600K)
- MultimodalFusionHead: Concatenates f_v and f_a, MLP with BatchNorm1d -> logit_m [B, 1]
- AuxiliaryModalityHeads: Independent visual logit_v [B, 1] and audio logit_a [B, 1]
- FullAVModel: End-to-end multimodal architecture (Total budget < 4,000,000)

All logits returned are raw logits (un-sigmoid).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Ensure repo root is on sys.path
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import EMBED_DIM, N_MFCC, MFCC_TIME_STEPS, MAX_TOTAL_PARAMS

logger = logging.getLogger(__name__)

# Budget constants
MAX_AUDIO_PARAMS = 600_000


class AudioEncoder(nn.Module):
    """
    Compact 3-layer 1D CNN audio encoder.
    Processes MFCC features [B, 13, 50] -> L2-normalized [B, 128].

    Parameter budget: STRICTLY < 600,000 parameters.
    """

    def __init__(self, in_channels: int = N_MFCC, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.embed_dim = embed_dim

        # Layer 1: [B, 13, 50] -> [B, 64, 25]
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        # Layer 2: [B, 64, 25] -> [B, 128, 12]
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        # Layer 3: [B, 128, 12] -> [B, 256, 12]
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(256)

        # Global average pooling -> [B, 256]
        self.gap = nn.AdaptiveAvgPool1d(1)

        # Linear projection to embed_dim -> [B, 128]
        self.projection = nn.Linear(256, embed_dim)

        self.relu = nn.ReLU(inplace=True)

        # Parameter budget verification
        self._param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert self._param_count < MAX_AUDIO_PARAMS, (
            f"AudioEncoder exceeded parameter budget! Got {self._param_count:,}, "
            f"maximum allowed is {MAX_AUDIO_PARAMS:,}"
        )
        logger.info("AudioEncoder initialized with %d trainable parameters (budget: %d)",
                    self._param_count, MAX_AUDIO_PARAMS)

    @property
    def param_count(self) -> int:
        return self._param_count

    def forward(self, mfcc: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for audio feature extraction.

        Args:
            mfcc: Tensor of shape [B, 13, 50], dtype float32

        Returns:
            f_a:  L2-normalized Tensor of shape [B, 128], dtype float32
        """
        b = mfcc.shape[0]

        # 3-layer 1D CNN with BatchNorm and ReLU
        # Batch size 1 training safety for BatchNorm1d:
        if b == 1 and self.training:
            self.bn1.eval()
            self.bn2.eval()
            self.bn3.eval()
            x = self.pool1(self.relu(self.bn1(self.conv1(mfcc))))
            x = self.pool2(self.relu(self.bn2(self.conv2(x))))
            x = self.relu(self.bn3(self.conv3(x)))
            self.bn1.train()
            self.bn2.train()
            self.bn3.train()
        else:
            x = self.pool1(self.relu(self.bn1(self.conv1(mfcc))))
            x = self.pool2(self.relu(self.bn2(self.conv2(x))))
            x = self.relu(self.bn3(self.conv3(x)))

        # Global average pooling
        x = self.gap(x).flatten(1)  # [B, 256]

        # Projection to 128-D
        f_a = self.projection(x)  # [B, 128]

        # L2-normalize
        f_a = F.normalize(f_a, p=2, dim=-1)

        return f_a


class MultimodalFusionHead(nn.Module):
    """
    Multimodal fusion classification head.
    Concatenates visual and audio embeddings [f_v, f_a] (256-D) and classifies:
    Linear(256, 128) -> BatchNorm1d(128) -> ReLU -> Dropout(0.3) -> Linear(128, 1).

    Outputs raw logit [B, 1].
    """

    def __init__(self, embed_dim: int = EMBED_DIM, dropout: float = 0.3):
        super().__init__()
        in_dim = embed_dim * 2  # 128 + 128 = 256
        self.fc1 = nn.Linear(in_dim, embed_dim)
        self.bn = nn.BatchNorm1d(embed_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(embed_dim, 1)

    def forward(self, f_v: torch.Tensor, f_a: torch.Tensor) -> torch.Tensor:
        """
        Args:
            f_v: [B, 128]
            f_a: [B, 128]
        Returns:
            logit_m: [B, 1] raw logit
        """
        b = f_v.shape[0]
        fused = torch.cat([f_v, f_a], dim=-1)  # [B, 256]

        if b == 1 and self.training:
            self.bn.eval()
            x = self.dropout(self.relu(self.bn(self.fc1(fused))))
            self.bn.train()
        else:
            x = self.dropout(self.relu(self.bn(self.fc1(fused))))

        logit_m = self.fc2(x)  # [B, 1]
        return logit_m


class AuxiliaryModalityHeads(nn.Module):
    """
    Auxiliary modality heads for within-modality regularization (LWMR).
    Independently classifies visual manipulation from f_v and audio manipulation from f_a.

    Outputs raw logits [B, 1] each.
    """

    def __init__(self, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.visual_head = nn.Linear(embed_dim, 1)
        self.audio_head = nn.Linear(embed_dim, 1)

    def forward(self, f_v: torch.Tensor, f_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            logit_v: [B, 1]
            logit_a: [B, 1]
        """
        logit_v = self.visual_head(f_v)
        logit_a = self.audio_head(f_a)
        return logit_v, logit_a


class FullAVModel(nn.Module):
    """
    Complete Audio-Visual Deepfake Detection Network.
    Integrates VisualEncoder, AudioEncoder, MultimodalFusionHead, and AuxiliaryModalityHeads.

    Total trainable parameters MUST BE < 4,000,000.
    """

    def __init__(
        self,
        visual_encoder: nn.Module | None = None,
        embed_dim: int = EMBED_DIM,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # 1. Visual stream
        if visual_encoder is not None:
            self.visual_encoder = visual_encoder
        else:
            from track1_visual.visual_encoder import VisualEncoder
            self.visual_encoder = VisualEncoder(embed_dim=embed_dim)

        # 2. Audio stream
        self.audio_encoder = AudioEncoder(in_channels=N_MFCC, embed_dim=embed_dim)

        # 3. Multimodal fusion head
        self.fusion_head = MultimodalFusionHead(embed_dim=embed_dim, dropout=0.3)

        # 4. Auxiliary heads
        self.aux_heads = AuxiliaryModalityHeads(embed_dim=embed_dim)

        # 5. Parameter budget verification
        self._total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert self._total_params < MAX_TOTAL_PARAMS, (
            f"FullAVModel exceeded total parameter budget! Got {self._total_params:,}, "
            f"maximum allowed is {MAX_TOTAL_PARAMS:,}"
        )
        logger.info("FullAVModel successfully constructed with %d trainable parameters (budget: %d)",
                    self._total_params, MAX_TOTAL_PARAMS)

    @property
    def total_params(self) -> int:
        return self._total_params

    def forward(
        self, srm: torch.Tensor, lips: torch.Tensor, mfcc: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Full multimodal forward pass.

        Args:
            srm:  [B, 25, 3, 112, 112] float32
            lips: [B, 25, 3]           float32
            mfcc: [B, 13, 50]          float32

        Returns:
            Dictionary with exact required keys:
                "logit_m": Tensor [B, 1]  (fused multimodal raw logit)
                "logit_v": Tensor [B, 1]  (auxiliary visual-only raw logit)
                "logit_a": Tensor [B, 1]  (auxiliary audio-only raw logit)
                "f_v":     Tensor [B, 128] (L2-normalized visual embedding)
                "f_a":     Tensor [B, 128] (L2-normalized audio embedding)
        """
        # Encode modalities
        f_v = self.visual_encoder(srm, lips)  # [B, 128]
        f_a = self.audio_encoder(mfcc)        # [B, 128]

        # Multimodal fusion
        logit_m = self.fusion_head(f_v, f_a)  # [B, 1]

        # Auxiliary heads
        logit_v, logit_a = self.aux_heads(f_v, f_a)  # [B, 1], [B, 1]

        return {
            "logit_m": logit_m,
            "logit_v": logit_v,
            "logit_a": logit_a,
            "f_v": f_v,
            "f_a": f_a,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

    print("Running audio_fusion & FullAVModel self-test...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Test AudioEncoder standalone
    audio_enc = AudioEncoder(in_channels=N_MFCC, embed_dim=128).to(device)
    print(f"AudioEncoder parameters: {audio_enc.param_count:,} (Budget: {MAX_AUDIO_PARAMS:,})")
    assert audio_enc.param_count < MAX_AUDIO_PARAMS, "AudioEncoder exceeded budget!"

    mfcc_test = torch.randn(2, N_MFCC, MFCC_TIME_STEPS, device=device)
    f_a = audio_enc(mfcc_test)
    assert f_a.shape == (2, 128), f"Audio embedding shape mismatch: {f_a.shape}"
    assert torch.allclose(torch.norm(f_a, p=2, dim=-1), torch.ones(2, device=device), atol=1e-5), "f_a not L2-norm!"
    print("AudioEncoder pass: SUCCESS")

    # 2. Test FullAVModel
    full_model = FullAVModel().to(device)
    total_p = full_model.total_params
    print(f"FullAVModel total parameters: {total_p:,} (Budget: {MAX_TOTAL_PARAMS:,})")
    assert total_p < MAX_TOTAL_PARAMS, f"FullAVModel exceeded budget: {total_p}"

    # Forward pass batch size 2
    b = 2
    srm_in = torch.randn(b, 25, 3, 112, 112, device=device)
    lips_in = torch.randn(b, 25, 3, device=device)
    mfcc_in = torch.randn(b, N_MFCC, MFCC_TIME_STEPS, device=device)

    outputs = full_model(srm_in, lips_in, mfcc_in)

    # Check keys
    expected_keys = {"logit_m", "logit_v", "logit_a", "f_v", "f_a"}
    assert set(outputs.keys()) == expected_keys, f"Key mismatch: {set(outputs.keys())}"

    # Check shapes
    assert outputs["logit_m"].shape == (b, 1)
    assert outputs["logit_v"].shape == (b, 1)
    assert outputs["logit_a"].shape == (b, 1)
    assert outputs["f_v"].shape == (b, 128)
    assert outputs["f_a"].shape == (b, 128)

    # Check normalization
    assert torch.allclose(torch.norm(outputs["f_v"], p=2, dim=-1), torch.ones(b, device=device), atol=1e-5)
    assert torch.allclose(torch.norm(outputs["f_a"], p=2, dim=-1), torch.ones(b, device=device), atol=1e-5)

    # Check backward pass
    loss = (outputs["logit_m"].sum() + outputs["logit_v"].sum() + outputs["logit_a"].sum())
    loss.backward()
    print("FullAVModel backward pass: SUCCESS")

    # Check batch size 1 training safety
    full_model.train()
    srm_1 = torch.randn(1, 25, 3, 112, 112, device=device)
    lips_1 = torch.randn(1, 25, 3, device=device)
    mfcc_1 = torch.randn(1, N_MFCC, MFCC_TIME_STEPS, device=device)
    out_1 = full_model(srm_1, lips_1, mfcc_1)
    assert out_1["logit_m"].shape == (1, 1)
    print("Batch size 1 training pass: SUCCESS")

    print("\naudio_fusion self-tests PASSED.")
