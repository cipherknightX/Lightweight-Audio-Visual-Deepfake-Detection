"""
tests/test_models.py
────────────────────
Comprehensive unit and integration tests for Model Architecture and Loss (Phase 2):
- VisualEncoder parameter count & forward/backward passes
- AudioEncoder parameter count & forward/backward passes
- MultimodalFusionHead and AuxiliaryModalityHeads
- FullAVModel combined architecture & contract keys
- CompositeAVLoss behavior on RARV, RAFV, FARV, FAFV categories
- Batch size variation (B=1, B=2, B=4)
- Embedding L2 normalization
- Numerical stability and gradient flow

Uses synthetic tensors only.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

# Ensure repo root is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import (
    MAX_TOTAL_PARAMS,
    EMBED_DIM,
    VIDEO_FPS,
    NUM_FRAMES,
    FACE_SIZE,
    NUM_SRM_CHANNELS,
    NUM_LIP_FEATURES,
    N_MFCC,
    MFCC_TIME_STEPS,
    assert_model_param_budget,
)
from track1_visual.visual_encoder import VisualEncoder, MAX_VISUAL_PARAMS
from track2_audio_train.audio_fusion import (
    AudioEncoder,
    MultimodalFusionHead,
    AuxiliaryModalityHeads,
    FullAVModel,
    MAX_AUDIO_PARAMS,
)
from track2_audio_train.losses import CompositeAVLoss


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture
def cpu_device():
    return torch.device("cpu")


def make_dummy_inputs(batch_size: int, device: torch.device):
    """Generate correctly shaped synthetic input tensors."""
    srm = torch.randn(batch_size, NUM_FRAMES, NUM_SRM_CHANNELS, FACE_SIZE, FACE_SIZE, device=device)
    lips = torch.randn(batch_size, NUM_FRAMES, NUM_LIP_FEATURES, device=device)
    mfcc = torch.randn(batch_size, N_MFCC, MFCC_TIME_STEPS, device=device)
    return srm, lips, mfcc


# ===========================================================================
# 1. Parameter Budget Tests
# ===========================================================================

class TestParameterBudgets:
    """Verifies that each individual component and the full model respect budgets."""

    def test_visual_encoder_budget(self):
        model = VisualEncoder(embed_dim=EMBED_DIM)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert params < MAX_VISUAL_PARAMS, (
            f"VisualEncoder exceeded budget! {params:,} >= {MAX_VISUAL_PARAMS:,}"
        )
        assert params < 2_500_000

    def test_audio_encoder_budget(self):
        model = AudioEncoder(in_channels=N_MFCC, embed_dim=EMBED_DIM)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert params < MAX_AUDIO_PARAMS, (
            f"AudioEncoder exceeded budget! {params:,} >= {MAX_AUDIO_PARAMS:,}"
        )
        assert params < 600_000

    def test_full_model_budget(self):
        model = FullAVModel(embed_dim=EMBED_DIM)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert params < MAX_TOTAL_PARAMS, (
            f"FullAVModel exceeded budget! {params:,} >= {MAX_TOTAL_PARAMS:,}"
        )
        # Also test the official contract assertion function
        total = assert_model_param_budget(model)
        assert total < 4_000_000


# ===========================================================================
# 2. VisualEncoder Tests
# ===========================================================================

class TestVisualEncoder:
    """Tests for VisualEncoder component."""

    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    def test_forward_batch_sizes(self, batch_size, cpu_device):
        model = VisualEncoder().to(cpu_device)
        model.eval()
        srm, lips, _ = make_dummy_inputs(batch_size, cpu_device)
        with torch.no_grad():
            f_v = model(srm, lips)

        assert f_v.shape == (batch_size, EMBED_DIM)
        assert f_v.dtype == torch.float32

    def test_l2_normalization(self, cpu_device):
        model = VisualEncoder().to(cpu_device)
        model.eval()
        srm, lips, _ = make_dummy_inputs(3, cpu_device)
        with torch.no_grad():
            f_v = model(srm, lips)

        norms = torch.norm(f_v, p=2, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_backward_gradient_flow(self, cpu_device):
        model = VisualEncoder().to(cpu_device)
        model.train()
        srm, lips, _ = make_dummy_inputs(2, cpu_device)
        f_v = model(srm, lips)
        loss = f_v.sum()
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"

    def test_batch_size_1_train_mode(self, cpu_device):
        """Verify BatchNorm doesn't crash on B=1 in train mode."""
        model = VisualEncoder().to(cpu_device)
        model.train()
        srm, lips, _ = make_dummy_inputs(1, cpu_device)
        f_v = model(srm, lips)
        assert f_v.shape == (1, EMBED_DIM)
        loss = f_v.sum()
        loss.backward()


# ===========================================================================
# 3. AudioEncoder Tests
# ===========================================================================

class TestAudioEncoder:
    """Tests for AudioEncoder component."""

    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    def test_forward_batch_sizes(self, batch_size, cpu_device):
        model = AudioEncoder().to(cpu_device)
        model.eval()
        _, _, mfcc = make_dummy_inputs(batch_size, cpu_device)
        with torch.no_grad():
            f_a = model(mfcc)

        assert f_a.shape == (batch_size, EMBED_DIM)
        assert f_a.dtype == torch.float32

    def test_l2_normalization(self, cpu_device):
        model = AudioEncoder().to(cpu_device)
        model.eval()
        _, _, mfcc = make_dummy_inputs(3, cpu_device)
        with torch.no_grad():
            f_a = model(mfcc)

        norms = torch.norm(f_a, p=2, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_backward_gradient_flow(self, cpu_device):
        model = AudioEncoder().to(cpu_device)
        model.train()
        _, _, mfcc = make_dummy_inputs(2, cpu_device)
        f_a = model(mfcc)
        loss = f_a.sum()
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"

    def test_batch_size_1_train_mode(self, cpu_device):
        model = AudioEncoder().to(cpu_device)
        model.train()
        _, _, mfcc = make_dummy_inputs(1, cpu_device)
        f_a = model(mfcc)
        assert f_a.shape == (1, EMBED_DIM)
        loss = f_a.sum()
        loss.backward()


# ===========================================================================
# 4. Multimodal Fusion & FullAVModel Tests
# ===========================================================================

class TestFullAVModel:
    """Tests for full multimodal architecture."""

    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    def test_contract_keys_and_shapes(self, batch_size, cpu_device):
        model = FullAVModel().to(cpu_device)
        model.eval()
        srm, lips, mfcc = make_dummy_inputs(batch_size, cpu_device)
        with torch.no_grad():
            outputs = model(srm, lips, mfcc)

        expected_keys = {"logit_m", "logit_v", "logit_a", "f_v", "f_a"}
        assert set(outputs.keys()) == expected_keys

        assert outputs["logit_m"].shape == (batch_size, 1)
        assert outputs["logit_v"].shape == (batch_size, 1)
        assert outputs["logit_a"].shape == (batch_size, 1)
        assert outputs["f_v"].shape == (batch_size, EMBED_DIM)
        assert outputs["f_a"].shape == (batch_size, EMBED_DIM)

    def test_raw_logits_property(self, cpu_device):
        """Verify logits are raw (last layer is Linear, no Sigmoid activation)."""
        model = FullAVModel().to(cpu_device)
        # Verify the classification layers are Linear without Sigmoid
        assert isinstance(model.fusion_head.fc2, torch.nn.Linear)
        assert isinstance(model.aux_heads.visual_head, torch.nn.Linear)
        assert isinstance(model.aux_heads.audio_head, torch.nn.Linear)

        # Test with varied input that produces unbounded output
        with torch.no_grad():
            f_v_large = torch.ones(2, EMBED_DIM, device=cpu_device) * 10.0
            f_a_large = torch.ones(2, EMBED_DIM, device=cpu_device) * -10.0
            logit = model.fusion_head(f_v_large, f_a_large)
            # Logit should be unconstrained
            assert logit.shape == (2, 1)

    def test_end_to_end_backward(self, cpu_device):
        model = FullAVModel().to(cpu_device)
        model.train()
        srm, lips, mfcc = make_dummy_inputs(2, cpu_device)
        outputs = model(srm, lips, mfcc)

        loss = outputs["logit_m"].sum() + outputs["logit_v"].sum() + outputs["logit_a"].sum()
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in gradient for {name}"


# ===========================================================================
# 5. CompositeAVLoss Tests
# ===========================================================================

class TestCompositeAVLoss:
    """Tests for CompositeAVLoss calculation and category behaviors."""

    def test_loss_on_four_categories(self, cpu_device):
        """Verify loss computation for RARV, RAFV, FARV, FAFV."""
        criterion = CompositeAVLoss().to(cpu_device)

        # Batch of 4 matching the 4 categories
        b = 4
        y_m = torch.tensor([0, 1, 1, 1], device=cpu_device)  # RARV, RAFV, FARV, FAFV
        y_v = torch.tensor([0, 1, 0, 1], device=cpu_device)
        y_a = torch.tensor([0, 0, 1, 1], device=cpu_device)

        # Create mock outputs
        outputs = {
            "logit_m": torch.tensor([[-2.0], [2.0], [2.0], [2.0]], device=cpu_device, requires_grad=True),
            "logit_v": torch.tensor([[-2.0], [2.0], [-2.0], [2.0]], device=cpu_device, requires_grad=True),
            "logit_a": torch.tensor([[-2.0], [-2.0], [2.0], [2.0]], device=cpu_device, requires_grad=True),
            "f_v": F.normalize(torch.randn(b, 128, device=cpu_device, requires_grad=True), p=2, dim=-1),
            "f_a": F.normalize(torch.randn(b, 128, device=cpu_device, requires_grad=True), p=2, dim=-1),
        }

        total_loss, loss_dict = criterion(outputs, y_m, y_v, y_a)

        assert not torch.isnan(total_loss)
        assert total_loss.item() > 0
        assert "loss_total" in loss_dict
        assert "loss_ce" in loss_dict
        assert "loss_lcmr" in loss_dict
        assert "loss_lwmr" in loss_dict

        total_loss.backward()

    def test_contrastive_loss_properties(self, cpu_device):
        """
        Verify contrastive loss:
        - When pair is authentic (y_m=0), loss is 0 when distance is 0.
        - When pair is manipulated (y_m=1), loss is 0 when distance > margin (0.2).
        """
        criterion = CompositeAVLoss(weight_ce=0.0, weight_lcmr=1.0, weight_lwmr=0.0, margin=0.2)

        # Identical embeddings (dist = 0)
        f_same = F.normalize(torch.ones(1, 128, device=cpu_device), p=2, dim=-1)
        outputs_auth = {
            "logit_m": torch.zeros(1, 1, device=cpu_device),
            "logit_v": torch.zeros(1, 1, device=cpu_device),
            "logit_a": torch.zeros(1, 1, device=cpu_device),
            "f_v": f_same,
            "f_a": f_same.clone(),
        }

        # Authentic pair (y_m=0) with 0 distance should have ~0 LCMR loss
        loss_auth, dict_auth = criterion(outputs_auth, torch.tensor([0], device=cpu_device))
        assert dict_auth["loss_lcmr"] < 1e-5, f"Authentic zero-distance loss should be 0, got {dict_auth['loss_lcmr']}"

        # Manipulated pair (y_m=1) with 0 distance should have margin^2 loss = 0.2^2 = 0.04
        loss_manip_zero, dict_manip_zero = criterion(outputs_auth, torch.tensor([1], device=cpu_device))
        expected_neg = 0.2 ** 2  # 0.04
        assert abs(dict_manip_zero["loss_lcmr"] - expected_neg) < 5e-4

        # Manipulated pair with distance > 0.2 (e.g. orthogonal vectors: dist = sqrt(2) ≈ 1.414)
        f_orth1 = torch.zeros(1, 128, device=cpu_device)
        f_orth1[0, 0] = 1.0
        f_orth2 = torch.zeros(1, 128, device=cpu_device)
        f_orth2[0, 1] = 1.0
        outputs_orth = {
            "logit_m": torch.zeros(1, 1, device=cpu_device),
            "logit_v": torch.zeros(1, 1, device=cpu_device),
            "logit_a": torch.zeros(1, 1, device=cpu_device),
            "f_v": f_orth1,
            "f_a": f_orth2,
        }
        loss_orth, dict_orth = criterion(outputs_orth, torch.tensor([1], device=cpu_device))
        assert dict_orth["loss_lcmr"] == 0.0, "Manipulated pair with distance > margin should have 0 loss"

    def test_missing_modality_labels_handling(self, cpu_device):
        """Verify unavailable labels (marked -1) are ignored and not treated as genuine labels."""
        criterion = CompositeAVLoss().to(cpu_device)
        b = 2
        outputs = {
            "logit_m": torch.randn(b, 1, device=cpu_device, requires_grad=True),
            "logit_v": torch.randn(b, 1, device=cpu_device, requires_grad=True),
            "logit_a": torch.randn(b, 1, device=cpu_device, requires_grad=True),
            "f_v": F.normalize(torch.randn(b, 128, device=cpu_device), p=2, dim=-1),
            "f_a": F.normalize(torch.randn(b, 128, device=cpu_device), p=2, dim=-1),
        }
        # Only multimodal labels are available; auxiliary labels are -1
        y_m = torch.tensor([1, 0], device=cpu_device)
        y_v = torch.tensor([-1, -1], device=cpu_device)
        y_a = torch.tensor([-1, -1], device=cpu_device)

        loss, loss_dict = criterion(outputs, y_m, y_v, y_a)
        assert loss_dict["loss_lwmr"] == 0.0, "Missing labels should result in 0.0 auxiliary loss"
        loss.backward()
        assert not torch.isnan(loss)
