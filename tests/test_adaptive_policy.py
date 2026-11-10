from __future__ import annotations

from copy import deepcopy

from src.agent.adaptive_policy import (
    aggregate_paired_evidence,
    decide_next_condition,
)
from src.perception.matching import match_detections


def _detection(class_id: int = 0, *, x1: float = 0, confidence: float = 0.9):
    return {
        "class_id": class_id,
        "class_name": "car",
        "confidence": confidence,
        "bbox_xyxy": [x1, 0, x1 + 20, 20],
        "bbox_normalized": [0.5, 0.5, 0.5, 0.5],
    }


def _analysis(transformation: str, transformed_predictions: list[dict]):
    ground_truth = [{"class_id": 0, "class_name": "car", "bbox_xyxy": [0, 0, 20, 20]}]
    source_predictions = [_detection()]
    source_match = match_detections(source_predictions, ground_truth)
    transformed_match = match_detections(transformed_predictions, ground_truth)
    scenario = {"transformation": transformation, "source_image": "source.png"}
    return {
        "status": "candidate_analysis",
        "scenario": scenario,
        "ground_truth": ground_truth,
        "source_detections": source_predictions,
        "transformed_detections": transformed_predictions,
        "source_analysis": source_match,
        "transformed_analysis": transformed_match,
    }


def _record(iteration: int, transformation: str, predictions: list[dict]):
    analysis = _analysis(transformation, predictions)
    return {
        "iteration": iteration,
        "scenarios": [{"transformation": transformation}],
        "failure_analysis": [analysis],
    }


def test_paired_evidence_scores_only_valid_metrics_and_reports_missing_map():
    evidence = aggregate_paired_evidence([
        _analysis("fog", [_detection(x1=40)])
    ])

    assert evidence["valid_pairs"] == 1
    assert evidence["robustness_degradation_score"] == 1.0
    assert evidence["degradation_components"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "false_positives_per_ground_truth": 1.0,
    }
    assert "mAP50" in evidence["missing_metrics"]
    assert "mAP50_95" in evidence["missing_metrics"]
    assert evidence["per_class"]["0"]["source"]["recall"] == 1.0


def test_missing_annotations_do_not_become_zero_performance():
    evidence = aggregate_paired_evidence([{
        "status": "unavailable_missing_ground_truth",
        "scenario": {"transformation": "fog"},
        "ground_truth": None,
    }])

    assert evidence["valid_pairs"] == 0
    assert evidence["robustness_degradation_score"] is None
    assert evidence["missing_metrics"] == [
        "precision", "recall", "f1", "false_positives_per_ground_truth",
        "mAP50", "mAP50_95"
    ]


def test_improve_robustness_exploits_measured_condition_degradation():
    current = _record(1, "fog", [_detection(x1=40)])
    decision = decide_next_condition(
        campaign_id="adaptive-test",
        objective="improve_robustness",
        next_iteration=2,
        seed=42,
        current_severity=0.5,
        supported_transformations=["fog", "rain", "glare"],
        history=[],
        current_iteration_record=current,
    )

    assert decision.selected_transformations == ["fog"]
    assert decision.strategy == "exploitation"
    assert decision.severity == 0.6
    assert decision.previous_metrics["robustness_degradation_score"] == 1.0
    assert decision.evidence_sufficiency == "limited"


def test_discover_failures_explores_unseen_conditions_when_evidence_is_missing():
    current = {
        "iteration": 1,
        "scenarios": [{"transformation": "fog"}],
        "failure_analysis": [{
            "status": "unavailable_missing_ground_truth",
            "scenario": {"transformation": "fog"},
            "ground_truth": None,
        }],
    }
    decision = decide_next_condition(
        campaign_id="adaptive-test",
        objective="discover_failures",
        next_iteration=2,
        seed=42,
        current_severity=0.5,
        supported_transformations=["fog", "rain", "glare"],
        history=[],
        current_iteration_record=current,
    )

    assert decision.strategy == "exploration"
    assert decision.selected_transformations[0] in {"rain", "glare"}
    assert decision.evidence_sufficiency == "insufficient"
    assert decision.previous_metrics["robustness_degradation_score"] is None


def test_different_iteration_histories_can_change_the_next_condition():
    current = _record(2, "glare", [_detection()])
    prior_fog_failure = _record(1, "fog", [_detection(x1=40)])
    prior_rain_failure = _record(1, "rain", [_detection(x1=40)])
    common = {
        "campaign_id": "adaptive-test",
        "objective": "improve_robustness",
        "next_iteration": 3,
        "seed": 42,
        "current_severity": 0.5,
        "supported_transformations": ["fog", "rain", "glare"],
        "current_iteration_record": current,
    }

    fog_history = decide_next_condition(**common, history=[prior_fog_failure])
    rain_history = decide_next_condition(**common, history=[prior_rain_failure])

    assert fog_history.selected_transformations != rain_history.selected_transformations


def test_policy_is_reproducible_for_identical_evidence():
    current = _record(1, "fog", [_detection()])
    kwargs = {
        "campaign_id": "adaptive-test",
        "objective": "discover_failures",
        "next_iteration": 2,
        "seed": 42,
        "current_severity": 0.5,
        "supported_transformations": ["fog", "rain", "glare"],
        "history": [],
        "current_iteration_record": current,
    }

    first = decide_next_condition(**kwargs).model_dump(mode="json")
    second = decide_next_condition(**deepcopy(kwargs)).model_dump(mode="json")

    first.pop("created_at")
    second.pop("created_at")
    assert first == second
