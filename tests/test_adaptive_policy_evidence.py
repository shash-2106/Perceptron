
"""Tests for evidence-driven adaptive stress-condition selection."""

import pytest

from src.agent.adaptive_policy import decide_next_condition


TRANSFORMATIONS = ["brightness", "blur", "noise"]


def make_paired_analysis(
    transformation: str,
    *,
    degraded: bool = False,
) -> dict:
    """Create a valid synthetic source/transformed detection pair."""

    ground_truth = [{"class_id": 0, "bbox": [10, 10, 30, 30]}]

    source_detections = [
        {"class_id": 0, "bbox": [10, 10, 30, 30]}
    ]

    if degraded:
        transformed_detections = []
        transformed_matches = []
        transformed_failures = [
            {
                "error_type": "missed_detection",
                "ground_truth_indices": [0],
                "prediction_indices": [],
            }
        ]
    else:
        transformed_detections = [
            {"class_id": 0, "bbox": [10, 10, 30, 30]}
        ]
        transformed_matches = [
            {
                "correct_class": True,
                "ground_truth_class_id": 0,
            }
        ]
        transformed_failures = []

    source_matches = [
        {
            "correct_class": True,
            "ground_truth_class_id": 0,
        }
    ]

    return {
        "status": "candidate_analysis",
        "scenario": {
            "transformation": transformation,
        },
        "ground_truth": ground_truth,
        "source_detections": source_detections,
        "transformed_detections": transformed_detections,
        "source_analysis": {
            "matches": source_matches,
            "failures": [],
        },
        "transformed_analysis": {
            "matches": transformed_matches,
            "failures": transformed_failures,
        },
    }


def make_iteration_record(
    iteration: int,
    transformation: str,
    *,
    degraded: bool = False,
) -> dict:
    """Create a completed synthetic iteration record."""

    return {
        "iteration": iteration,
        "scenarios": [
            {
                "transformation": transformation,
                "severity": 0.5,
            }
        ],
        "failure_analysis": [
            make_paired_analysis(
                transformation,
                degraded=degraded,
            )
        ],
    }


def test_adaptive_explores_when_no_paired_evidence_exists():
    decision = decide_next_condition(
        campaign_id="adaptive-test",
        objective="discover_failures",
        next_iteration=1,
        seed=42,
        current_severity=0.5,
        supported_transformations=TRANSFORMATIONS,
        history=[],
        current_iteration_record={
            "iteration": 0,
            "scenarios": [],
            "failure_analysis": [],
        },
    )

    assert decision.strategy == "exploration"
    assert decision.evidence_sufficiency == "insufficient"
    assert decision.confidence == 0.30
    assert len(decision.selected_transformations) == 1
    assert decision.selected_transformations[0] in TRANSFORMATIONS


@pytest.mark.parametrize(
    "objective",
    ["discover_failures", "improve_robustness"],
)
def test_adaptive_prioritizes_transformation_with_degradation(objective):
    history = [
        make_iteration_record(1, "brightness"),
        make_iteration_record(2, "noise"),
    ]

    current_record = make_iteration_record(
        3,
        "blur",
        degraded=True,
    )

    decision = decide_next_condition(
        campaign_id="adaptive-evidence-test",
        objective=objective,
        next_iteration=4,
        seed=42,
        current_severity=0.5,
        supported_transformations=TRANSFORMATIONS,
        history=history,
        current_iteration_record=current_record,
    )

    assert decision.selected_transformations == ["blur"]
    assert decision.strategy == "exploitation"
    assert decision.evidence_sufficiency == "limited"
    assert decision.candidate_evidence["blur"]["valid_labeled_pairs"] == 1
    assert decision.candidate_evidence["blur"]["mean_degradation_score"] > 0
    assert decision.previous_metrics["valid_pairs"] == 1


def test_discover_failures_prioritizes_a_new_failure_pattern():
    history = [
        make_iteration_record(1, "brightness"),
        make_iteration_record(2, "noise"),
    ]

    current_record = make_iteration_record(
        3,
        "blur",
        degraded=True,
    )

    decision = decide_next_condition(
        campaign_id="adaptive-novelty-test",
        objective="discover_failures",
        next_iteration=4,
        seed=42,
        current_severity=0.5,
        supported_transformations=TRANSFORMATIONS,
        history=history,
        current_iteration_record=current_record,
    )

    assert decision.selected_transformations == ["blur"]
    assert decision.strategy == "exploitation"
    assert (
        decision.candidate_evidence["blur"]["new_failure_pattern_count"]
        == 1
    )
    assert "missed_detection:class:0" in decision.previous_failure_patterns


def test_adaptive_evidence_decision_is_reproducible():
    history = [
        make_iteration_record(1, "brightness"),
        make_iteration_record(2, "noise"),
    ]

    current_record = make_iteration_record(
        3,
        "blur",
        degraded=True,
    )

    arguments = {
        "campaign_id": "adaptive-reproducibility-test",
        "objective": "discover_failures",
        "next_iteration": 4,
        "seed": 42,
        "current_severity": 0.5,
        "supported_transformations": TRANSFORMATIONS,
        "history": history,
        "current_iteration_record": current_record,
    }

    first = decide_next_condition(**arguments)
    second = decide_next_condition(**arguments)

    assert first.selected_transformations == second.selected_transformations
    assert first.severity == second.severity
    assert first.reason == second.reason
    assert first.strategy == second.strategy
    assert first.candidate_evidence == second.candidate_evidence
    assert first.evidence == second.evidence
