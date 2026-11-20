"""Uncertainty estimation and calibration.

* Monte-Carlo dropout: S stochastic forward passes. The mean probability is the
  prediction. The **predictive entropy** H(p̄) is total uncertainty, and the
  **mutual information** H(p̄) − mean H(p_s) is the epistemic part (model
  disagreement, high on unfamiliar inputs).
* Temperature scaling fits one scalar T on validation logits so probabilities
  are calibrated. A softmax/sigmoid score is *not* a calibrated probability by
  default; calibration is measured separately (ECE, Brier, reliability diagram).
* The escalation threshold on normalised entropy is tuned on validation data to
  maximise agreement with the simulator's expected decision (normal / changed /
  ambiguous), so "ambiguous" is learned from observability ground truth rather
  than set by hand.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

LN2 = math.log(2.0)


def enable_mc_dropout(model: nn.Module) -> None:
    """Eval mode everywhere (BatchNorm frozen) except Dropout layers."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Normalised to [0, 1] (bits)."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)) / LN2


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Grid-search the temperature minimising binary NLL (robust, no optimiser state)."""
    if len(logits) < 10 or len(np.unique(labels)) < 2:
        return 1.0
    best_t, best_nll = 1.0, float("inf")
    for t in np.concatenate([np.linspace(0.4, 1.0, 13), np.linspace(1.05, 5.0, 80)]):
        p = np.clip(sigmoid(logits / t), 1e-7, 1 - 1e-7)
        nll = float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return round(best_t, 4)


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    if len(probabilities) == 0:
        return float("nan")
    confidence = np.maximum(probabilities, 1 - probabilities)
    predicted = (probabilities >= 0.5).astype(float)
    correct = (predicted == labels).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence >= low) & ((confidence < high) if high < 1.0 else (confidence <= high))
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def reliability_bins(probabilities: np.ndarray, labels: np.ndarray, bins: int = 10) -> list[dict]:
    """Observed frequency of 'changed' per predicted-probability bin (for the reliability diagram)."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (probabilities >= low) & ((probabilities < high) if high < 1.0 else (probabilities <= high))
        if in_bin.any():
            rows.append({"bin_low": float(low), "bin_high": float(high), "count": int(in_bin.sum()),
                         "mean_predicted": float(probabilities[in_bin].mean()),
                         "observed_frequency": float(labels[in_bin].mean())})
    return rows


def decide(change_probability: np.ndarray, entropy: np.ndarray, *, change_threshold: float,
           uncertainty_threshold: float) -> np.ndarray:
    decisions = np.where(change_probability >= change_threshold, "changed", "normal").astype(object)
    decisions[entropy > uncertainty_threshold] = "ambiguous"
    return decisions.astype(str)


def decision_cost(decisions: np.ndarray, expected: np.ndarray, abstention_cost: float) -> float:
    """Selective-prediction cost: wrong claim = 1, escalating an observable case = abstention_cost, else 0."""
    abstained = decisions == "ambiguous"
    cost = np.where(decisions == expected, 0.0, 1.0)
    cost = np.where(abstained & (expected != "ambiguous"), abstention_cost, cost)
    return float(cost.mean())


def tune_uncertainty_threshold(change_probability: np.ndarray, entropy: np.ndarray, expected: np.ndarray, *,
                               change_threshold: float, abstention_cost: float = 0.3) -> tuple[float, float]:
    """Return (threshold, decision accuracy) of the threshold that minimises the selective-prediction cost.

    Abstaining is worth it exactly when the probability of a wrong claim exceeds
    ``abstention_cost`` (the price of a human review relative to a wrong claim).
    """
    best_threshold, best_cost = 1.0, float("inf")
    for threshold in np.round(np.linspace(0.2, 1.0, 33), 4):
        decisions = decide(change_probability, entropy, change_threshold=change_threshold,
                           uncertainty_threshold=float(threshold))
        cost = decision_cost(decisions, expected, abstention_cost)
        if cost < best_cost - 1e-9:
            best_threshold, best_cost = float(threshold), cost
    decisions = decide(change_probability, entropy, change_threshold=change_threshold,
                       uncertainty_threshold=best_threshold)
    return best_threshold, float((decisions == expected).mean())


def risk_coverage(uncertainty: np.ndarray, correct: np.ndarray, points: int = 20) -> tuple[list[dict], float]:
    """Error rate when only the most-certain fraction of predictions is kept; plus its area (AURC)."""
    if len(uncertainty) == 0:
        return [], float("nan")
    order = np.argsort(uncertainty, kind="stable")
    errors = 1.0 - correct[order].astype(float)
    cumulative = np.cumsum(errors) / np.arange(1, len(errors) + 1)
    curve = []
    for coverage in np.linspace(0.05, 1.0, points):
        k = max(1, int(round(coverage * len(errors))))
        curve.append({"coverage": float(coverage), "risk": float(cumulative[k - 1])})
    return curve, float(cumulative.mean())


@torch.no_grad()
def mc_forward(model: nn.Module, frames: torch.Tensor, reference: torch.Tensor, context: torch.Tensor,
               samples: int) -> dict[str, torch.Tensor]:
    """Stack ``samples`` stochastic passes (or one deterministic pass when samples == 1)."""
    if samples <= 1:
        model.eval()
        outputs = [model(frames, reference, context)]
    else:
        enable_mc_dropout(model)
        outputs = [model(frames, reference, context) for _ in range(samples)]
        model.eval()
    return {key: torch.stack([o[key] for o in outputs]) for key in outputs[0]}
