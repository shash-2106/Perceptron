"""Inference: model + MC dropout + calibration + uncertainty gate → decisions.

The decision is one of ``normal``, ``changed`` or ``ambiguous``. Ambiguous means the
system declines to make a physical-state claim and routes the case for review.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.physical_state.core.config import InferenceConfig
from src.physical_state.core.schemas import DEFECT_TYPES
from src.physical_state.perception.checkpoints import load_checkpoint
from src.physical_state.perception.state_estimator import StateEstimator, to_tensors
from src.physical_state.perception.uncertainty import binary_entropy, decide, mc_forward, sigmoid


@dataclass
class PredictionBatch:
    change_probability: np.ndarray   # [N] calibrated, MC-averaged
    change_std: np.ndarray           # [N] spread across MC samples
    entropy: np.ndarray              # [N] normalised predictive entropy (total uncertainty)
    mutual_information: np.ndarray   # [N] epistemic uncertainty
    type_probabilities: np.ndarray   # [N, 5]
    severity: np.ndarray             # [N]
    frame_probabilities: np.ndarray  # [N, T]
    mask_probabilities: np.ndarray   # [N, m, m] final frame
    decisions: np.ndarray            # [N] str
    change_logit: np.ndarray         # [N] mean uncalibrated logit (for temperature fitting)

    def __len__(self) -> int:
        return len(self.change_probability)

    @property
    def predicted_type(self) -> np.ndarray:
        """Most likely defect type given a change (``none`` when the decision is not 'changed')."""
        defect_only = self.type_probabilities[:, 1:].argmax(axis=1) + 1
        names = np.array([d.value for d in DEFECT_TYPES])[defect_only]
        return np.where(self.decisions == "changed", names, "none")

    def row(self, index: int) -> dict[str, Any]:
        return {
            "decision": str(self.decisions[index]),
            "change_probability": round(float(self.change_probability[index]), 5),
            "change_std": round(float(self.change_std[index]), 5),
            "entropy": round(float(self.entropy[index]), 5),
            "mutual_information": round(float(self.mutual_information[index]), 5),
            "predicted_type": str(self.predicted_type[index]),
            "type_probabilities": {d.value: round(float(p), 4)
                                   for d, p in zip(DEFECT_TYPES, self.type_probabilities[index])},
            "predicted_severity": round(float(self.severity[index]), 4),
            "frame_probabilities": [round(float(p), 4) for p in self.frame_probabilities[index]],
        }


class Predictor:
    def __init__(self, model: StateEstimator, metadata: dict[str, Any], *, mc_samples: int,
                 change_threshold: float | None = None, batch_size: int = 64, device: str = "cpu") -> None:
        self.model = model.to(device)
        self.metadata = metadata
        calibration = metadata.get("calibration", {})
        self.temperature = float(calibration.get("temperature", 1.0))
        self.uncertainty_threshold = float(calibration.get("uncertainty_threshold", 1.0))
        self.change_threshold = float(change_threshold if change_threshold is not None
                                      else calibration.get("change_threshold", 0.5))
        self.mc_samples = mc_samples
        self.batch_size = batch_size
        self.device = device

    @classmethod
    def from_checkpoint(cls, path: str | Path, inference: InferenceConfig, *, expected_sha256: str | None = None,
                        mc_samples: int | None = None) -> "Predictor":
        model, metadata = load_checkpoint(path, expected_sha256=expected_sha256)
        device = "cuda" if inference.device == "cuda" or (inference.device == "auto" and torch.cuda.is_available()) \
            else "cpu"
        return cls(model, metadata, mc_samples=mc_samples or inference.mc_dropout_samples,
                   change_threshold=inference.change_threshold, batch_size=inference.batch_size, device=device)

    def predict(self, frames: np.ndarray, reference: np.ndarray, context: np.ndarray) -> PredictionBatch:
        parts: dict[str, list[np.ndarray]] = {k: [] for k in (
            "p", "std", "ent", "mi", "type", "sev", "frame", "mask", "logit")}
        for start in range(0, len(frames), self.batch_size):
            stop = start + self.batch_size
            f, r, c = to_tensors(frames[start:stop], reference[start:stop], context[start:stop], self.device)
            out = mc_forward(self.model, f, r, c, self.mc_samples)
            logits = out["change_logit"].cpu().numpy()                      # [S, B]
            p_samples = sigmoid(logits / self.temperature)
            p_mean = p_samples.mean(axis=0)
            entropy = binary_entropy(p_mean)
            expected_entropy = binary_entropy(p_samples).mean(axis=0)
            parts["p"].append(p_mean)
            parts["std"].append(p_samples.std(axis=0))
            parts["ent"].append(entropy)
            parts["mi"].append(np.clip(entropy - expected_entropy, 0, None))
            parts["type"].append(torch.softmax(out["type_logits"], -1).mean(0).cpu().numpy())
            parts["sev"].append(out["severity"].mean(0).cpu().numpy())
            parts["frame"].append(torch.sigmoid(out["frame_logits"]).mean(0).cpu().numpy())
            parts["mask"].append(torch.sigmoid(out["mask_logits"][:, :, -1]).mean(0).cpu().numpy())
            parts["logit"].append(logits.mean(axis=0))
        joined = {k: np.concatenate(v) for k, v in parts.items()}
        decisions = decide(joined["p"], joined["ent"], change_threshold=self.change_threshold,
                           uncertainty_threshold=self.uncertainty_threshold)
        return PredictionBatch(
            change_probability=joined["p"], change_std=joined["std"], entropy=joined["ent"],
            mutual_information=joined["mi"], type_probabilities=joined["type"], severity=joined["sev"],
            frame_probabilities=joined["frame"], mask_probabilities=joined["mask"], decisions=decisions,
            change_logit=joined["logit"],
        )

    def predict_arrays(self, arrays) -> PredictionBatch:
        return self.predict(arrays.frames, arrays.reference, arrays.context)
