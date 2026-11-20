"""Physical-state estimator: encoder + temporal model + heads.

Outputs per sequence:
  change_logit   has the physical state changed (relative to the healthy reference)?
  type_logits    unified defect taxonomy (none, linear, area, material_loss, deformation)
  severity       final defect severity in [0, 1]
  frame_logits   per frame: "the state has changed by frame t" → time-to-detection
  mask_logits    per frame coarse defect localisation
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.physical_state.core.config import ModelConfig
from src.physical_state.core.schemas import DEFECT_TYPES
from src.physical_state.perception.encoder import FrameEncoder
from src.physical_state.perception.temporal_model import FrameOnly, GRUTemporal

CONTEXT_EMBEDDING = 16

# Named model variants used by the experiments. Each is a patch on configs/physical_state/model.yaml.
VARIANTS: dict[str, dict[str, Any]] = {
    "temporal": {},
    "frame_only": {"temporal": {"type": "none"}, "use_reference_frame": False, "use_context": False},
    "no_context": {"use_context": False},
    "no_reference": {"use_reference_frame": False},
}


def variant_config(base: ModelConfig, variant: str) -> ModelConfig:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown model variant {variant!r}; choose from {sorted(VARIANTS)}")
    data = base.model_dump()
    for key, value in VARIANTS[variant].items():
        if isinstance(value, dict):
            data[key] = {**data[key], **value}
        else:
            data[key] = value
    return ModelConfig.model_validate(data)


class StateEstimator(nn.Module):
    def __init__(self, config: ModelConfig, context_dim: int):
        super().__init__()
        self.config = config
        self.context_dim = context_dim
        in_channels = 6 if config.use_reference_frame else 3
        self.encoder = FrameEncoder(in_channels, config.encoder.channels, config.encoder.embedding_dim,
                                    config.dropout, config.heads.mask_size)
        feature_dim = config.encoder.embedding_dim
        if config.use_context:
            self.context = nn.Sequential(nn.Linear(context_dim, CONTEXT_EMBEDDING), nn.ReLU(inplace=True))
            feature_dim += CONTEXT_EMBEDDING
        if config.temporal.type == "gru":
            self.temporal = GRUTemporal(feature_dim, config.temporal.hidden_dim, config.temporal.num_layers)
        else:
            self.temporal = FrameOnly(feature_dim, config.temporal.hidden_dim)
        hidden = self.temporal.output_dim
        self.dropout = nn.Dropout(config.dropout)
        self.change_head = nn.Linear(hidden, 1)
        self.type_head = nn.Linear(hidden, len(DEFECT_TYPES))
        self.severity_head = nn.Linear(hidden, 1)
        self.frame_head = nn.Linear(hidden, 1)

    def forward(self, frames: torch.Tensor, reference: torch.Tensor, context: torch.Tensor) -> dict[str, torch.Tensor]:
        """frames [B,T,3,H,W] in [0,1]; reference [B,3,H,W]; context [B,T,C]."""
        batch, length = frames.shape[:2]
        x = frames
        if self.config.use_reference_frame:
            ref = reference.unsqueeze(1).expand_as(frames)
            x = torch.cat([frames, frames - ref], dim=2)
        embedding, mask_logits = self.encoder(x.flatten(0, 1))
        features = embedding.view(batch, length, -1)
        if self.config.use_context:
            features = torch.cat([features, self.context(context)], dim=-1)
        states = self.dropout(self.temporal(features))
        final = states[:, -1]
        return {
            "change_logit": self.change_head(final).squeeze(-1),
            "type_logits": self.type_head(final),
            "severity": torch.sigmoid(self.severity_head(final).squeeze(-1)),
            "frame_logits": self.frame_head(states).squeeze(-1),
            "mask_logits": mask_logits.view(batch, length, *mask_logits.shape[-2:]),
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def to_tensors(frames, reference, context, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """uint8 numpy arrays → float tensors in model layout."""
    f = torch.from_numpy(frames).to(device).permute(0, 1, 4, 2, 3).float().div_(255.0)
    r = torch.from_numpy(reference).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    c = torch.from_numpy(context).to(device).float()
    return f, r, c
