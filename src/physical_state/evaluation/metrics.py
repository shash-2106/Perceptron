"""Evaluation metrics for physical-state estimation.

Definitions (all computed from simulator ground truth, never from predictions alone):

* Detection metrics use the **forced** decision (p ≥ change_threshold) on
  *observable* sequences. A sequence whose state cannot be judged from the
  pixels is excluded from accuracy and handled by the escalation metrics.
* ``false_alarm_rate``: unchanged observable sequences predicted as changed.
* ``false_alarm_rate_under_shift``: the same, restricted to sequences whose
  observation conditions are not nominal. This is the PDF's headline metric.
* ``miss_rate``: changed observable sequences predicted as unchanged.
* ``balanced_accuracy``: (TPR + TNR) / 2. The gate's primary score, because it
  penalises false alarms and misses equally regardless of class balance.
* ``decision_accuracy``: three-way agreement (normal / changed / ambiguous)
  with the simulator's expected decision, which includes abstention.
* ``time_to_detection``: frames from defect onset until the per-frame
  probability first reaches the threshold.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.physical_state.core.schemas import DEFECT_TYPES
from src.physical_state.perception.uncertainty import (
    expected_calibration_error,
    reliability_bins,
    risk_coverage,
)


def _rate(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else float(numerator / denominator)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Rank-based (Mann–Whitney) AUROC with tie handling."""
    positives, negatives = labels == 1, labels == 0
    if positives.sum() == 0 or negatives.sum() == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = positives.sum(), negatives.sum()
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def detection_counts(changed: np.ndarray, predicted: np.ndarray) -> dict[str, int]:
    return {
        "tp": int(((changed == 1) & predicted).sum()), "fn": int(((changed == 1) & ~predicted).sum()),
        "fp": int(((changed == 0) & predicted).sum()), "tn": int(((changed == 0) & ~predicted).sum()),
    }


def detection_summary(changed: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    c = detection_counts(changed, predicted)
    tpr = _rate(c["tp"], c["tp"] + c["fn"])
    tnr = _rate(c["tn"], c["tn"] + c["fp"])
    precision = _rate(c["tp"], c["tp"] + c["fp"])
    f1 = _rate(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"])
    balanced = None if tpr is None or tnr is None else (tpr + tnr) / 2
    return {
        "n": int(len(changed)), **c,
        "accuracy": _rate(c["tp"] + c["tn"], len(changed)),
        "precision": precision, "recall": tpr, "f1": f1, "balanced_accuracy": balanced,
        "false_alarm_rate": _rate(c["fp"], c["fp"] + c["tn"]),
        "miss_rate": _rate(c["fn"], c["fn"] + c["tp"]),
    }


def _time_to_detection(frame_probabilities: np.ndarray, onset: np.ndarray, changed: np.ndarray,
                       threshold: float) -> dict[str, Any]:
    delays, detected, premature = [], 0, 0
    changed_index = np.flatnonzero(changed == 1)
    for index in changed_index:
        start = int(onset[index])
        above = np.flatnonzero(frame_probabilities[index, start:] >= threshold)
        if above.size:
            detected += 1
            delays.append(int(above[0]))
        if start > 0 and (frame_probabilities[index, :start] >= threshold).any():
            premature += 1
    unchanged = np.flatnonzero(changed == 0)
    temporal_false = int(sum((frame_probabilities[i] >= threshold).any() for i in unchanged))
    return {
        "detected_within_sequence_rate": _rate(detected, len(changed_index)),
        "mean_frames_to_detection": float(np.mean(delays)) if delays else None,
        "median_frames_to_detection": float(np.median(delays)) if delays else None,
        "premature_trigger_rate": _rate(premature, len(changed_index)),
        "any_frame_false_alarm_rate": _rate(temporal_false, len(unchanged)),
    }


def _localization_iou(mask_probabilities: np.ndarray, gt_masks: np.ndarray, select: np.ndarray) -> float | None:
    ious = []
    for index in np.flatnonzero(select):
        truth = gt_masks[index, -1] > 0.1
        if not truth.any():
            continue
        predicted = mask_probabilities[index] > 0.5
        union = (truth | predicted).sum()
        ious.append((truth & predicted).sum() / union if union else 0.0)
    return float(np.mean(ious)) if ious else None


def _group_rows(keys: list[list[str]], changed, predicted, observable, decisions, expected) -> list[dict[str, Any]]:
    groups: dict[str, list[int]] = {}
    for index, labels in enumerate(keys):
        for label in labels:
            groups.setdefault(label, []).append(index)
    rows = []
    for label, indices in sorted(groups.items()):
        index = np.array(indices)
        obs = index[observable[index]]
        summary = detection_summary(changed[obs], predicted[obs]) if len(obs) else {}
        rows.append({
            "group": label, "n": int(len(index)), "n_observable": int(len(obs)),
            "balanced_accuracy": summary.get("balanced_accuracy"), "accuracy": summary.get("accuracy"),
            "false_alarm_rate": summary.get("false_alarm_rate"), "miss_rate": summary.get("miss_rate"),
            "decision_accuracy": float((decisions[index] == expected[index]).mean()),
            "escalation_rate": float((decisions[index] == "ambiguous").mean()),
        })
    return rows


def compute_metrics(arrays, predictions, *, change_threshold: float = 0.5, severity_bin_edges: list[float] | None = None,
                    include_curves: bool = True) -> dict[str, Any]:
    """Full metric report for one model on one dataset (``arrays``: SequenceArrays)."""
    edges = severity_bin_edges or [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    changed = arrays.changed.astype(int)
    observable = arrays.observable.astype(bool)
    p = predictions.change_probability
    forced = p >= change_threshold
    decisions = predictions.decisions
    expected = arrays.expected_decision
    shifted = arrays.observation_severity > 0

    obs = observable
    detection = detection_summary(changed[obs], forced[obs])
    shift_mask = obs & shifted & (changed == 0)
    nominal_mask = obs & ~shifted & (changed == 0)
    type_mask = obs & (changed == 1) & forced
    predicted_type = predictions.type_probabilities[:, 1:].argmax(axis=1) + 1
    report: dict[str, Any] = {
        "n": int(len(changed)),
        "n_observable": int(obs.sum()),
        "n_unobservable": int((~obs).sum()),
        "change_threshold": change_threshold,
        "detection": detection,
        "auroc": auroc(p[obs], changed[obs]),
        "false_alarm_rate_under_shift": _rate(int(forced[shift_mask].sum()), int(shift_mask.sum())),
        "false_alarm_rate_nominal": _rate(int(forced[nominal_mask].sum()), int(nominal_mask.sum())),
        "false_alarm_count_under_shift": int(forced[shift_mask].sum()),
        "missed_change_count": int(((changed == 1) & ~forced & obs).sum()),
        "defect_type_accuracy": _rate(int((predicted_type[type_mask] == arrays.defect[type_mask]).sum()),
                                      int(type_mask.sum())),
        "severity_mae": (float(np.abs(predictions.severity - arrays.severity)[obs & (changed == 1)].mean())
                         if (obs & (changed == 1)).any() else None),
        "calibration": {
            "ece": expected_calibration_error(p[obs], changed[obs]) if obs.any() else None,
            "brier": float(np.mean((p[obs] - changed[obs]) ** 2)) if obs.any() else None,
            "nll": float(-np.mean(changed[obs] * np.log(np.clip(p[obs], 1e-7, 1)) +
                                  (1 - changed[obs]) * np.log(np.clip(1 - p[obs], 1e-7, 1)))) if obs.any() else None,
        },
        "uncertainty": {
            "decision_accuracy": float((decisions == expected).mean()),
            "coverage": float((decisions != "ambiguous").mean()),
            "selective_accuracy": _rate(int(((decisions == expected) & (decisions != "ambiguous")).sum()),
                                        int((decisions != "ambiguous").sum())),
            "escalation_rate_observable": _rate(int((decisions[obs] == "ambiguous").sum()), int(obs.sum())),
            "escalation_rate_unobservable": _rate(int((decisions[~obs] == "ambiguous").sum()), int((~obs).sum())),
            "mean_entropy_observable": float(predictions.entropy[obs].mean()) if obs.any() else None,
            "mean_entropy_unobservable": float(predictions.entropy[~obs].mean()) if (~obs).any() else None,
            "mean_mutual_information": float(predictions.mutual_information.mean()),
        },
        "time_to_detection": _time_to_detection(predictions.frame_probabilities[obs], arrays.onset[obs],
                                                changed[obs], change_threshold),
        "localization_iou": _localization_iou(predictions.mask_probabilities, arrays.masks, obs & (changed == 1)),
    }
    severity_labels = []
    for value in arrays.observation_severity:
        bin_index = min(int(np.searchsorted(edges, value, side="right")) - 1, len(edges) - 2)
        severity_labels.append(["nominal" if value == 0 else f"{edges[bin_index]:.1f}-{edges[bin_index + 1]:.1f}"])
    report["by_environment"] = _group_rows([[e] for e in arrays.environments.tolist()], changed, forced,
                                           observable, decisions, expected)
    report["by_condition"] = _group_rows([c.split(",") for c in arrays.conditions.tolist()], changed, forced,
                                         observable, decisions, expected)
    report["by_observation_severity"] = _group_rows(severity_labels, changed, forced, observable, decisions, expected)
    report["by_defect_type"] = _group_rows([[DEFECT_TYPES[d].value] for d in arrays.defect.tolist()], changed,
                                           forced, observable, decisions, expected)
    if include_curves:
        correct = (forced == (changed == 1))
        curve, aurc = risk_coverage(predictions.entropy[obs], correct[obs])
        report["risk_coverage"] = curve
        report["aurc"] = aurc
        report["reliability"] = reliability_bins(p[obs], changed[obs])
    return report


def headline(report: dict[str, Any]) -> dict[str, Any]:
    """The small set of numbers shown in tables and used by the regression gate."""
    detection = report["detection"]
    return {
        "balanced_accuracy": detection["balanced_accuracy"],
        "f1": detection["f1"],
        "precision": detection["precision"],
        "recall": detection["recall"],
        "false_alarm_rate": detection["false_alarm_rate"],
        "false_alarm_rate_under_shift": report["false_alarm_rate_under_shift"],
        "miss_rate": detection["miss_rate"],
        "auroc": report["auroc"],
        "defect_type_accuracy": report["defect_type_accuracy"],
        "severity_mae": report["severity_mae"],
        "ece": report["calibration"]["ece"],
        "decision_accuracy": report["uncertainty"]["decision_accuracy"],
        "coverage": report["uncertainty"]["coverage"],
        "mean_frames_to_detection": report["time_to_detection"]["mean_frames_to_detection"],
        "localization_iou": report["localization_iou"],
    }
