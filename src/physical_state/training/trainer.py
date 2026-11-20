"""Training loop for the physical-state estimator (multi-task, early stopping, calibration)."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from src.physical_state.core.config import InferenceConfig, TrainingConfig
from src.physical_state.core.exceptions import PerceptronError
from src.physical_state.core.seeding import seed_everything
from src.physical_state.perception.inference import Predictor
from src.physical_state.perception.state_estimator import StateEstimator, to_tensors
from src.physical_state.perception.uncertainty import fit_temperature, tune_uncertainty_threshold
from src.physical_state.training.dataset import SequenceArrays

EpochCallback = Callable[[dict[str, Any]], None]
StopCheck = Callable[[], bool]


@dataclass
class TrainResult:
    model: StateEstimator
    history: list[dict[str, Any]] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    seconds: float = 0.0
    stopped_early: bool = False


def _targets(arrays: SequenceArrays, index: np.ndarray, device: str) -> dict[str, torch.Tensor]:
    return {
        "changed": torch.from_numpy(arrays.changed[index]).to(device),
        "defect": torch.from_numpy(arrays.defect[index]).to(device),
        "severity": torch.from_numpy(arrays.severity[index]).to(device),
        "frame_present": torch.from_numpy(arrays.frame_present[index]).to(device),
        "masks": torch.from_numpy((arrays.masks[index] > 0.1).astype(np.float32)).to(device),
    }


def multitask_loss(outputs: dict[str, torch.Tensor], targets: dict[str, torch.Tensor],
                   weights: dict[str, float], heads) -> tuple[torch.Tensor, dict[str, float]]:
    parts = {
        "change": nn.functional.binary_cross_entropy_with_logits(outputs["change_logit"], targets["changed"]),
        "defect_type": nn.functional.cross_entropy(outputs["type_logits"], targets["defect"]),
    }
    changed = targets["changed"] > 0.5
    if heads.severity:
        parts["severity"] = (nn.functional.mse_loss(outputs["severity"][changed], targets["severity"][changed])
                             if changed.any() else outputs["severity"].sum() * 0)
    if heads.onset:
        parts["onset"] = nn.functional.binary_cross_entropy_with_logits(
            outputs["frame_logits"], targets["frame_present"])
    if heads.localization:
        parts["localization"] = nn.functional.binary_cross_entropy_with_logits(
            outputs["mask_logits"], targets["masks"], pos_weight=torch.tensor(4.0, device=targets["masks"].device))
    total = sum(weights.get(name, 1.0) * value for name, value in parts.items())
    return total, {name: float(value.detach()) for name, value in parts.items()}


@torch.no_grad()
def evaluate_loss(model: StateEstimator, arrays: SequenceArrays, config: TrainingConfig, device: str
                  ) -> tuple[float, float]:
    """Mean validation loss and balanced accuracy of the change head (deterministic pass)."""
    model.eval()
    losses, weights_sum = 0.0, 0
    predictions = []
    for start in range(0, len(arrays), config.batch_size):
        index = np.arange(start, min(start + config.batch_size, len(arrays)))
        f, r, c = to_tensors(arrays.frames[index], arrays.reference[index], arrays.context[index], device)
        outputs = model(f, r, c)
        loss, _ = multitask_loss(outputs, _targets(arrays, index, device), config.loss_weights, model.config.heads)
        losses += float(loss) * len(index)
        weights_sum += len(index)
        predictions.append((outputs["change_logit"] > 0).cpu().numpy())
    predicted = np.concatenate(predictions)
    changed = arrays.changed > 0.5
    tpr = (predicted & changed).sum() / max(changed.sum(), 1)
    tnr = (~predicted & ~changed).sum() / max((~changed).sum(), 1)
    return losses / max(weights_sum, 1), float((tpr + tnr) / 2)


def train_model(model: StateEstimator, train: SequenceArrays, val: SequenceArrays, config: TrainingConfig, *,
                seed: int, epochs: int | None = None, learning_rate: float | None = None,
                on_epoch: EpochCallback | None = None, should_stop: StopCheck | None = None) -> TrainResult:
    if len(train) == 0 or len(val) == 0:
        raise PerceptronError("Training and validation sets must be non-empty")
    seed_everything(seed)
    device = "cuda" if config.device == "cuda" or (config.device == "auto" and torch.cuda.is_available()) else "cpu"
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate or config.learning_rate,
                                  weight_decay=config.weight_decay)
    rng = np.random.default_rng(seed)
    result = TrainResult(model=model)
    best_state = copy.deepcopy(model.state_dict())
    patience = 0
    started = time.perf_counter()
    for epoch in range(1, (epochs or config.epochs) + 1):
        model.train()
        order = rng.permutation(len(train))
        totals: dict[str, float] = {}
        batches = 0
        for start in range(0, len(order), config.batch_size):
            index = np.sort(order[start:start + config.batch_size])
            if len(index) < 2:
                continue
            f, r, c = to_tensors(train.frames[index], train.reference[index], train.context[index], device)
            loss, parts = multitask_loss(model(f, r, c), _targets(train, index, device), config.loss_weights,
                                         model.config.heads)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            for name, value in {"total": loss.item(), **parts}.items():
                totals[name] = totals.get(name, 0.0) + value
            batches += 1
        val_loss, val_balanced = evaluate_loss(model, val, config, device)
        entry = {"epoch": epoch, "train_loss": totals.get("total", 0) / max(batches, 1),
                 "train_parts": {k: v / max(batches, 1) for k, v in totals.items() if k != "total"},
                 "val_loss": val_loss, "val_balanced_accuracy": val_balanced,
                 "seconds": round(time.perf_counter() - started, 1)}
        result.history.append(entry)
        if val_loss < result.best_val_loss - 1e-4:
            result.best_val_loss, result.best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if on_epoch:
            on_epoch(entry)
        if patience >= config.early_stopping_patience:
            result.stopped_early = True
            break
        if should_stop and should_stop():
            result.stopped_early = True
            break
    model.load_state_dict(best_state)
    model.eval()
    result.seconds = round(time.perf_counter() - started, 1)
    return result


def calibrate(model: StateEstimator, calibration_set: SequenceArrays, inference: InferenceConfig) -> dict[str, float]:
    """Fit temperature (on observable sequences) and the escalation threshold (on all sequences)."""
    deterministic = Predictor(model, {"calibration": {}}, mc_samples=1, change_threshold=inference.change_threshold,
                              batch_size=inference.batch_size)
    raw = deterministic.predict_arrays(calibration_set)
    observable = calibration_set.observable
    temperature = fit_temperature(raw.change_logit[observable], calibration_set.changed[observable])
    calibrated = Predictor(model, {"calibration": {"temperature": temperature, "uncertainty_threshold": 1.0}},
                           mc_samples=inference.mc_dropout_samples, change_threshold=inference.change_threshold,
                           batch_size=inference.batch_size).predict_arrays(calibration_set)
    threshold, accuracy = tune_uncertainty_threshold(
        calibrated.change_probability, calibrated.entropy, calibration_set.expected_decision,
        change_threshold=inference.change_threshold, abstention_cost=inference.abstention_cost)
    return {"temperature": temperature, "uncertainty_threshold": threshold,
            "abstention_cost": inference.abstention_cost,
            "change_threshold": inference.change_threshold, "calibration_decision_accuracy": round(accuracy, 4),
            "calibration_set_size": len(calibration_set)}
