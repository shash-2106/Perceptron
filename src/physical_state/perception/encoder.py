"""Per-frame visual encoder (a small CNN, shared across frames).

A pretrained ImageNet backbone is unnecessary for 64×64 synthetic frames and
would make laptop-CPU training impractical. This encoder has ~0.1 M parameters.
"""
from __future__ import annotations

import torch
from torch import nn


class FrameEncoder(nn.Module):
    def __init__(self, in_channels: int, channels: list[int], embedding_dim: int, dropout: float, mask_size: int):
        super().__init__()
        blocks = []
        previous = in_channels
        for width in channels:
            blocks.append(nn.Sequential(
                nn.Conv2d(previous, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
            previous = width
        self.blocks = nn.ModuleList(blocks)
        self.mask_size = mask_size
        # coarse localisation from the third block's feature map (8×8 for 64-px input)
        tap_channels = channels[min(2, len(channels) - 1)]
        self.localization = nn.Conv2d(tap_channels, 1, 1)
        self.project = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(previous, embedding_dim),
                                     nn.ReLU(inplace=True))
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [N, C, H, W] → (embedding [N, E], localisation logits [N, m, m])."""
        tap = None
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index == min(2, len(self.blocks) - 1):
                tap = x
        mask_logits = nn.functional.adaptive_avg_pool2d(self.localization(tap), self.mask_size).squeeze(1)
        return self.project(self.pool(x)), mask_logits
