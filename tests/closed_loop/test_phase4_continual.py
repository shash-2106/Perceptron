"""Focused tests for Phase 4 continual learning (Teacher-Student KD loss and gradients)."""
from __future__ import annotations

import torch

from src.closed_loop.continual import compute_kd_loss


def test_kd_loss_skips_hard_cases_and_low_confidence_and_backprops_to_student():
    # Batch size 3: item 0 = replay with GT, item 1 = hard case (must be skipped), item 2 = replay empty GT
    s_scores = torch.zeros((3, 7, 10), requires_grad=True)
    s_boxes = torch.zeros((3, 64, 10), requires_grad=True)

    # Teacher confident (logit=2.0 -> sigmoid~0.88) on anchor 0..2 for item 0, low conf (-2.0) elsewhere
    t_scores = torch.full((3, 7, 10), -2.0)
    t_scores[0, 0, :3] = 2.0
    t_scores[1, 0, :3] = 3.0  # hard case item 1 (even if high conf, must be ignored)
    t_scores[2, 0, :3] = 3.0  # empty GT item 2 (must be ignored)
    t_boxes = torch.ones((3, 64, 10))

    batch_idx = torch.tensor([0, 0, 1], dtype=torch.long)  # item 2 has no GT

    # Only item 0 & 2 are replay indices
    loss, stats = compute_kd_loss(
        {"scores": s_scores, "boxes": s_boxes},
        {"scores": t_scores, "boxes": t_boxes},
        replay_indices=[0, 2],
        batch_idx=batch_idx,
        kd_conf_thresh=0.35,
    )
    assert stats["kd_anchors"] == 3  # only item 0's 3 confident anchors
    assert float(loss.item()) > 0.0

    loss.backward()
    assert s_scores.grad is not None and s_boxes.grad is not None
    # Item 1 (hard case) and item 2 (empty GT) must have zero KD gradient
    assert torch.all(s_scores.grad[1] == 0)
    assert torch.all(s_scores.grad[2] == 0)
    assert torch.any(s_scores.grad[0] != 0)


def test_kd_loss_returns_zero_when_all_teacher_anchors_low_confidence():
    s_scores = torch.zeros((1, 7, 5), requires_grad=True)
    s_boxes = torch.zeros((1, 64, 5), requires_grad=True)
    t_scores = torch.full((1, 7, 5), -3.0)  # sigmoid < 0.05
    t_boxes = torch.zeros((1, 64, 5))
    loss, stats = compute_kd_loss(
        {"scores": s_scores, "boxes": s_boxes},
        {"scores": t_scores, "boxes": t_boxes},
        replay_indices=[0],
        batch_idx=torch.tensor([0]),
        kd_conf_thresh=0.35,
    )
    assert stats["kd_anchors"] == 0
    assert float(loss.item()) == 0.0
