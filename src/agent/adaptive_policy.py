"""Transparent, deterministic policy for selecting the next driving stress condition."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


_DEGRADATION_WEIGHTS = {
    "recall": 0.35,
    "precision": 0.20,
    "f1": 0.35,
    "false_positives_per_ground_truth": 0.10,
}


class AdaptiveDecision(BaseModel):
    """Persistable next-condition selection and the evidence used to make it."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    campaign_id: str
    iteration: int = Field(ge=1)
    objective: Literal["improve_robustness", "discover_failures"]
    previous_metrics: dict[str, Any]
    previous_failure_patterns: list[str]
    candidate_transformations: list[str]
    candidate_evidence: dict[str, dict[str, Any]]
    selected_transformations: list[str] = Field(min_length=1, max_length=1)
    severity: float = Field(ge=0.1, le=1.0)
    reason: str
    evidence: list[str]
    evidence_sufficiency: Literal["insufficient", "limited", "sufficient"]
    confidence: float = Field(ge=0.0, le=1.0)
    strategy: Literal["exploration", "exploitation"]
    seed: int = Field(ge=0)
    tie_break_key: str
    created_at: str

    @model_validator(mode="after")
    def selected_condition_is_candidate(self) -> "AdaptiveDecision":
        if self.selected_transformations[0] not in self.candidate_transformations:
            raise ValueError("Selected transformation must be one of the supported candidates")
        return self


def _counts_for(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    match_result: dict[str, Any],
) -> tuple[dict[str, int], dict[int, dict[str, int]]]:
    counts = {"tp": 0, "fp": 0, "fn": 0, "predictions": len(predictions), "ground_truth": len(ground_truth)}
    per_class: dict[int, dict[str, int]] = {}
    for prediction in predictions:
        class_id = int(prediction["class_id"])
        per_class.setdefault(class_id, {"tp": 0, "fp": 0, "fn": 0})
    for annotation in ground_truth:
        class_id = int(annotation["class_id"])
        per_class.setdefault(class_id, {"tp": 0, "fp": 0, "fn": 0})

    for match in match_result.get("matches", []):
        if not match.get("correct_class"):
            continue
        class_id = int(match["ground_truth_class_id"])
        counts["tp"] += 1
        per_class[class_id]["tp"] += 1

    predicted_by_class: dict[int, int] = {}
    ground_truth_by_class: dict[int, int] = {}
    for prediction in predictions:
        class_id = int(prediction["class_id"])
        predicted_by_class[class_id] = predicted_by_class.get(class_id, 0) + 1
    for annotation in ground_truth:
        class_id = int(annotation["class_id"])
        ground_truth_by_class[class_id] = ground_truth_by_class.get(class_id, 0) + 1

    counts["fp"] = counts["predictions"] - counts["tp"]
    counts["fn"] = counts["ground_truth"] - counts["tp"]
    for class_id, class_counts in per_class.items():
        class_counts["fp"] = predicted_by_class.get(class_id, 0) - class_counts["tp"]
        class_counts["fn"] = ground_truth_by_class.get(class_id, 0) - class_counts["tp"]
    return counts, per_class


def _metrics(counts: dict[str, int]) -> dict[str, float | None]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * tp) / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    fp_per_ground_truth = fp / counts["ground_truth"] if counts["ground_truth"] else None
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positives_per_ground_truth": fp_per_ground_truth,
    }


def _failure_patterns(
    analysis: dict[str, Any],
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, int]:
    result: dict[str, int] = {}
    match_result = analysis.get("transformed_analysis") or {}
    for failure in match_result.get("failures", []):
        error_type = str(failure.get("error_type", "unknown"))
        gt_classes = {
            int(ground_truth[index]["class_id"])
            for index in failure.get("ground_truth_indices", [])
            if 0 <= index < len(ground_truth)
        }
        pred_classes = {
            int(predictions[index]["class_id"])
            for index in failure.get("prediction_indices", [])
            if 0 <= index < len(predictions)
        }
        classes = gt_classes or pred_classes
        labels = [f"class:{class_id}" for class_id in sorted(classes)] or ["class:unknown"]
        for label in labels:
            pattern = f"{error_type}:{label}"
            result[pattern] = result.get(pattern, 0) + 1
    return result


def aggregate_paired_evidence(analyses: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate only labeled source/transformed pairs; mAP is intentionally absent."""
    totals = {
        "source": {"tp": 0, "fp": 0, "fn": 0, "predictions": 0, "ground_truth": 0},
        "transformed": {"tp": 0, "fp": 0, "fn": 0, "predictions": 0, "ground_truth": 0},
    }
    per_class_counts = {
        "source": {},
        "transformed": {},
    }
    valid_pairs = 0
    patterns: dict[str, int] = {}
    for analysis in analyses:
        if analysis.get("status") != "candidate_analysis":
            continue
        ground_truth = analysis.get("ground_truth")
        source_detections = analysis.get("source_detections")
        transformed_detections = analysis.get("transformed_detections")
        source_match = analysis.get("source_analysis")
        transformed_match = analysis.get("transformed_analysis")
        if (
            not isinstance(ground_truth, list)
            or not isinstance(source_detections, list)
            or not isinstance(transformed_detections, list)
            or not isinstance(source_match, dict)
            or not isinstance(transformed_match, dict)
        ):
            continue
        valid_pairs += 1
        for key, predictions, match_result in (
            ("source", source_detections, source_match),
            ("transformed", transformed_detections, transformed_match),
        ):
            counts, class_counts = _counts_for(predictions, ground_truth, match_result)
            for metric, value in counts.items():
                totals[key][metric] += value
            for class_id, values in class_counts.items():
                aggregate = per_class_counts[key].setdefault(
                    class_id, {"tp": 0, "fp": 0, "fn": 0}
                )
                for metric, value in values.items():
                    aggregate[metric] += value
        for pattern, count in _failure_patterns(
            analysis, ground_truth, transformed_detections
        ).items():
            patterns[pattern] = patterns.get(pattern, 0) + count

    source_metrics = _metrics(totals["source"])
    transformed_metrics = _metrics(totals["transformed"])
    components: dict[str, float | None] = {}
    for metric in ("precision", "recall", "f1"):
        source_value, transformed_value = source_metrics[metric], transformed_metrics[metric]
        components[metric] = (
            max(0.0, min(1.0, source_value - transformed_value))
            if source_value is not None and transformed_value is not None
            else None
        )
    source_fp_rate = source_metrics["false_positives_per_ground_truth"]
    transformed_fp_rate = transformed_metrics["false_positives_per_ground_truth"]
    components["false_positives_per_ground_truth"] = (
        max(0.0, min(1.0, transformed_fp_rate - source_fp_rate))
        if source_fp_rate is not None and transformed_fp_rate is not None
        else None
    )
    available_weights = {
        metric: weight for metric, weight in _DEGRADATION_WEIGHTS.items()
        if components[metric] is not None
    }
    degradation = (
        sum(components[metric] * weight for metric, weight in available_weights.items())
        / sum(available_weights.values())
        if available_weights else None
    )
    per_class: dict[str, Any] = {}
    for class_id in sorted(set(per_class_counts["source"]) | set(per_class_counts["transformed"])):
        per_class[str(class_id)] = {
            side: _metrics({
                **per_class_counts[side].get(class_id, {"tp": 0, "fp": 0, "fn": 0}),
                "ground_truth": (
                    per_class_counts[side].get(class_id, {}).get("tp", 0)
                    + per_class_counts[side].get(class_id, {}).get("fn", 0)
                ),
            })
            for side in ("source", "transformed")
        }
    missing_metrics = [
        metric for metric in (
            "precision", "recall", "f1", "false_positives_per_ground_truth"
        )
        if components[metric] is None
    ]
    if not valid_pairs:
        missing_metrics.extend(("mAP50", "mAP50_95"))
    else:
        missing_metrics.extend(("mAP50", "mAP50_95"))
    available_metrics = [
        metric for metric in components if components[metric] is not None
    ]
    return {
        "valid_pairs": valid_pairs,
        "source": {"counts": totals["source"], "metrics": source_metrics},
        "transformed": {"counts": totals["transformed"], "metrics": transformed_metrics},
        "degradation_components": components,
        "robustness_degradation_score": (
            round(float(degradation), 6) if degradation is not None else None
        ),
        "available_metrics": available_metrics,
        "missing_metrics": missing_metrics,
        "per_class": per_class,
        "failure_patterns": patterns,
    }


def _condition_evidence(
    record: dict[str, Any],
    transformation: str,
) -> dict[str, Any]:
    analyses = [
        analysis for analysis in record.get("failure_analysis", [])
        if analysis.get("scenario", {}).get("transformation") == transformation
    ]
    return aggregate_paired_evidence(analyses)


def decide_next_condition(
    *,
    campaign_id: str,
    objective: Literal["improve_robustness", "discover_failures"],
    next_iteration: int,
    seed: int,
    current_severity: float,
    supported_transformations: list[str],
    history: list[dict[str, Any]],
    current_iteration_record: dict[str, Any],
) -> AdaptiveDecision:
    """Choose one supported stressor using prior paired evidence and condition coverage."""
    if not supported_transformations:
        raise ValueError("At least one supported transformation is required")
    if not 0.1 <= current_severity <= 1.0:
        raise ValueError("severity must be in [0.1, 1.0]")
    all_records = [*history, current_iteration_record]
    current_metrics = aggregate_paired_evidence(
        current_iteration_record.get("failure_analysis", [])
    )
    previous_patterns = sorted(current_metrics["failure_patterns"])
    previously_seen_patterns = {
        pattern
        for record in history
        for pattern in _condition_evidence_all_patterns(record)
    }
    new_patterns = set(previous_patterns) - previously_seen_patterns
    per_candidate: dict[str, dict[str, Any]] = {}
    for candidate in supported_transformations:
        evidence_by_iteration = [
            _condition_evidence(record, candidate)
            for record in all_records
            if any(
                item.get("transformation") == candidate
                for item in record.get("scenarios", [])
            )
        ]
        usable = [
            item for item in evidence_by_iteration
            if item["robustness_degradation_score"] is not None
        ]
        pattern_counts: dict[str, int] = {}
        for item in evidence_by_iteration:
            for pattern, count in item["failure_patterns"].items():
                pattern_counts[pattern] = pattern_counts.get(pattern, 0) + count
        prior_pattern_counts: dict[str, int] = {}
        for record in history:
            for item in _condition_evidence(record, candidate)["failure_patterns"].items():
                pattern, count = item
                prior_pattern_counts[pattern] = prior_pattern_counts.get(pattern, 0) + count
        current_pattern_counts = (
            _condition_evidence(current_iteration_record, candidate)["failure_patterns"]
            if any(
                scenario.get("transformation") == candidate
                for scenario in current_iteration_record.get("scenarios", [])
            )
            else {}
        )
        new_pattern_count = sum(
            count for pattern, count in current_pattern_counts.items()
            if pattern not in previously_seen_patterns
        )
        per_candidate[candidate] = {
            "iterations_tested": len(evidence_by_iteration),
            "valid_labeled_pairs": sum(item["valid_pairs"] for item in evidence_by_iteration),
            "mean_degradation_score": (
                round(sum(item["robustness_degradation_score"] for item in usable) / len(usable), 6)
                if usable else None
            ),
            "failure_patterns": pattern_counts,
            "new_failure_pattern_count": new_pattern_count,
            "current_iteration_metrics": _condition_evidence(
                current_iteration_record, candidate
            ),
            "prior_pattern_counts": prior_pattern_counts,
        }

    tie_key = f"{seed}:{next_iteration}"

    def tie_break(candidate: str) -> str:
        return hashlib.sha256(f"{tie_key}:{candidate}".encode("utf-8")).hexdigest()

    untested = [
        name for name in supported_transformations
        if per_candidate[name]["iterations_tested"] == 0
    ]
    valid_pairs = current_metrics["valid_pairs"]
    if objective == "improve_robustness":
        ranked = sorted(
            supported_transformations,
            key=lambda name: (
                -(per_candidate[name]["mean_degradation_score"] or 0.0),
                per_candidate[name]["iterations_tested"],
                tie_break(name),
            ),
        )
        best_score = per_candidate[ranked[0]]["mean_degradation_score"] or 0.0
        explore = valid_pairs == 0 or best_score < 0.05
        if explore and untested:
            selected = min(untested, key=tie_break)
        else:
            selected = ranked[0]
        evidence_sufficiency = (
            "insufficient" if valid_pairs == 0
            else "limited" if valid_pairs < 3
            else "sufficient"
        )
        current_score = current_metrics["robustness_degradation_score"]
        if current_score is not None and current_score >= 0.25:
            selected_severity = min(1.0, round(current_severity + 0.1, 1))
        elif current_score is not None and current_score <= 0.02:
            selected_severity = max(0.1, round(current_severity - 0.1, 1))
        else:
            selected_severity = current_severity
        reason = (
            "Explore an untested supported condition because paired evidence is unavailable or "
            "does not show material degradation."
            if explore and untested
            else "Retest the condition with the strongest measured paired degradation."
            if not explore
            else "All supported conditions have been tested; select the least-tested condition."
        )
        score_metric = current_score
    else:
        ranked = sorted(
            supported_transformations,
            key=lambda name: (
                -per_candidate[name]["new_failure_pattern_count"],
                -sum(per_candidate[name]["failure_patterns"].values()),
                per_candidate[name]["iterations_tested"],
                tie_break(name),
            ),
        )
        best_novel_count = per_candidate[ranked[0]]["new_failure_pattern_count"]
        explore = valid_pairs == 0 or best_novel_count == 0
        if explore and untested:
            selected = min(untested, key=tie_break)
        else:
            selected = ranked[0]
        evidence_sufficiency = (
            "insufficient" if valid_pairs == 0
            else "limited" if valid_pairs < 3
            else "sufficient"
        )
        current_score = current_metrics["robustness_degradation_score"]
        selected_severity = (
            min(1.0, round(current_severity + 0.1, 1))
            if current_score is not None and current_score >= 0.25
            else current_severity
        )
        reason = (
            "Explore an untested supported condition to discover new failure patterns."
            if explore and untested
            else "Prioritize the condition with the most newly observed failure patterns."
            if not explore
            else "All conditions are covered; revisit the condition with the strongest failure evidence."
        )
        score_metric = current_score

    selected_record = per_candidate[selected]
    supporting = [
        f"{metric} degradation={value:.4f}"
        for metric, value in current_metrics["degradation_components"].items()
        if value is not None
    ]
    if selected_record["new_failure_pattern_count"]:
        supporting.append(
            f"{selected_record['new_failure_pattern_count']} newly observed failure pattern(s)"
        )
    if not supporting:
        supporting.append("No labeled paired metrics or novel failure patterns were available.")
    confidence = (
        0.30 if evidence_sufficiency == "insufficient"
        else 0.50 if evidence_sufficiency == "limited"
        else 0.75
    )
    return AdaptiveDecision(
        campaign_id=campaign_id,
        iteration=next_iteration,
        objective=objective,
        previous_metrics={
            **current_metrics,
            "objective_score": score_metric,
        },
        previous_failure_patterns=previous_patterns,
        candidate_transformations=list(supported_transformations),
        candidate_evidence=per_candidate,
        selected_transformations=[selected],
        severity=selected_severity,
        reason=reason,
        evidence=supporting,
        evidence_sufficiency=evidence_sufficiency,
        confidence=confidence,
        strategy="exploration" if explore else "exploitation",
        seed=seed,
        tie_break_key=tie_key,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def _condition_evidence_all_patterns(record: dict[str, Any]) -> set[str]:
    return set(aggregate_paired_evidence(record.get("failure_analysis", []))["failure_patterns"])
