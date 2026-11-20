"""Failure analysis: compare each prediction with simulator ground truth and name what went wrong.

Categories (a sample can have several; ``primary`` is the most serious):

  overconfident_unobservable  the evidence was not observable, yet the model made a confident *wrong* claim
  false_state_change          state unchanged (only observation changed) but the model said "changed"
  missed_state_change         an observable physical change was not detected
  wrong_defect_type           change detected but classified as the wrong defect type
  severity_error              |predicted − true severity| above the configured tolerance
  temporal_inconsistency      per-frame estimate flips back after detecting a persistent change, or
                              fires on an unchanged sequence before settling
  late_detection              detected, but more than ``late_frames`` frames after onset
  uncertain                   escalated as ambiguous although the evidence was observable
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.physical_state.core.schemas import DEFECT_TYPES, FailureCategory

PRIORITY = [
    FailureCategory.OVERCONFIDENT_UNOBSERVABLE, FailureCategory.FALSE_STATE_CHANGE,
    FailureCategory.MISSED_STATE_CHANGE, FailureCategory.WRONG_DEFECT_TYPE, FailureCategory.SEVERITY_ERROR,
    FailureCategory.TEMPORAL_INCONSISTENCY, FailureCategory.LATE_DETECTION, FailureCategory.UNCERTAIN,
]
# Failures that count as evidence for the adaptive policy (the state-vs-observation confusions).
POLICY_FAILURES = frozenset({
    FailureCategory.FALSE_STATE_CHANGE, FailureCategory.MISSED_STATE_CHANGE,
    FailureCategory.OVERCONFIDENT_UNOBSERVABLE, FailureCategory.WRONG_DEFECT_TYPE,
})


@dataclass(frozen=True)
class FailureThresholds:
    severity_error: float = 0.25
    late_frames: int = 2


def analyze_sample(*, changed: bool, observable: bool, defect: int, severity: float, onset: int,
                   decision: str, change_probability: float, predicted_type: int, predicted_severity: float,
                   frame_probabilities: np.ndarray, change_threshold: float,
                   thresholds: FailureThresholds = FailureThresholds()) -> list[FailureCategory]:
    forced = change_probability >= change_threshold
    categories: list[FailureCategory] = []
    if not observable:
        if decision != "ambiguous" and forced != changed:
            categories.append(FailureCategory.OVERCONFIDENT_UNOBSERVABLE)
        return categories
    if decision == "ambiguous":
        categories.append(FailureCategory.UNCERTAIN)
    if not changed and forced:
        categories.append(FailureCategory.FALSE_STATE_CHANGE)
    if changed and not forced:
        categories.append(FailureCategory.MISSED_STATE_CHANGE)
    above = frame_probabilities >= change_threshold
    if changed and forced:
        if predicted_type != defect:
            categories.append(FailureCategory.WRONG_DEFECT_TYPE)
        if abs(predicted_severity - severity) > thresholds.severity_error:
            categories.append(FailureCategory.SEVERITY_ERROR)
        after = above[onset:]
        if after.any():
            first = int(np.argmax(after))
            if first > thresholds.late_frames:
                categories.append(FailureCategory.LATE_DETECTION)
            if not after[first:].all():
                categories.append(FailureCategory.TEMPORAL_INCONSISTENCY)
    if not changed and not forced and above.any():
        categories.append(FailureCategory.TEMPORAL_INCONSISTENCY)
    return sorted(set(categories), key=PRIORITY.index)


def analyze_batch(arrays, predictions, *, change_threshold: float,
                  thresholds: FailureThresholds = FailureThresholds()) -> list[dict[str, Any]]:
    predicted_type = predictions.type_probabilities[:, 1:].argmax(axis=1) + 1
    results = []
    for i in range(len(arrays)):
        categories = analyze_sample(
            changed=bool(arrays.changed[i]), observable=bool(arrays.observable[i]), defect=int(arrays.defect[i]),
            severity=float(arrays.severity[i]), onset=max(int(arrays.onset[i]), 0),
            decision=str(predictions.decisions[i]), change_probability=float(predictions.change_probability[i]),
            predicted_type=int(predicted_type[i]), predicted_severity=float(predictions.severity[i]),
            frame_probabilities=predictions.frame_probabilities[i], change_threshold=change_threshold,
            thresholds=thresholds)
        results.append({
            "sample_id": str(arrays.sample_ids[i]),
            "environment": str(arrays.environments[i]),
            "conditions": str(arrays.conditions[i]),
            "categories": [c.value for c in categories],
            "primary": categories[0].value if categories else None,
            "policy_failure": any(c in POLICY_FAILURES for c in categories),
            "ground_truth": {
                "state_changed": bool(arrays.changed[i]), "defect_type": DEFECT_TYPES[int(arrays.defect[i])].value,
                "severity": round(float(arrays.severity[i]), 4), "observable": bool(arrays.observable[i]),
                "onset_frame": int(arrays.onset[i]) if arrays.onset[i] >= 0 else None,
                "observation_severity": round(float(arrays.observation_severity[i]), 4),
                "expected_decision": str(arrays.expected_decision[i]),
            },
            "prediction": predictions.row(i),
        })
    return results


def category_counts(analyses: list[dict[str, Any]]) -> dict[str, int]:
    counts = {c.value: 0 for c in PRIORITY}
    for analysis in analyses:
        for category in analysis["categories"]:
            counts[category] += 1
    return counts
