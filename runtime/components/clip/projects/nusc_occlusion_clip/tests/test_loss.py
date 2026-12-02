from __future__ import annotations

import torch

from projects.nusc_occlusion_clip.training.losses import MaskedAsymmetricLoss, MaskedBCEWithLogitsLoss


def test_masked_bce_ignores_masked_positions():
    logits = torch.tensor([[0.0, 0.0]])
    targets = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[1.0, 0.0]])
    loss = MaskedBCEWithLogitsLoss()(logits, targets, mask)
    assert torch.isclose(loss, torch.tensor(0.6931472), atol=1e-5)


def test_asymmetric_loss_respects_mask():
    logits = torch.tensor([[0.5, -0.5]])
    targets = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[1.0, 0.0]])
    loss = MaskedAsymmetricLoss()(logits, targets, mask)
    assert loss.item() > 0
    masked_all = MaskedAsymmetricLoss()(logits, targets, torch.zeros_like(mask))
    assert torch.isclose(masked_all, torch.tensor(0.0))

