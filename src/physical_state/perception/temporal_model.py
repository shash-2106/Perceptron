"""Temporal state representation.

* ``GRUTemporal``: a recurrent summary of the sequence. Physical damage persists;
  most observation effects (glints flickering, rain streaks, a passing shadow) do
  not, and the recurrence lets the model use that difference.
* ``FrameOnly``: no temporal memory; each frame is judged on its own. Used for
  the frame-level anomaly-detection baseline required by the PDF.
"""
from __future__ import annotations

import torch
from torch import nn


class GRUTemporal(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.output_dim = hidden_dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features [B, T, D] → per-frame states [B, T, H] (state t has seen frames 0..t)."""
        states, _ = self.gru(features)
        return states


class FrameOnly(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True))
        self.output_dim = hidden_dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.mlp(features)
