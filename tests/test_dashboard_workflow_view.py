from __future__ import annotations

from src.dashboard.workflow_view import reduce_workflow_events, stage_status_for_iteration


def test_workflow_highlighting_tracks_actual_stage_events_and_iterations():
    events = [
        {"sequence": 1, "iteration": 1, "event_type": "stage_started", "stage_id": "generate_scenarios"},
        {"sequence": 2, "iteration": 1, "event_type": "stage_completed", "stage_id": "generate_scenarios", "status": "completed"},
        {"sequence": 3, "iteration": 1, "event_type": "stage_started", "stage_id": "run_inference"},
    ]

    workflow = reduce_workflow_events(
        events,
        current_iteration=1,
        iterations_requested=2,
    )

    assert workflow["active_stage"]["stage_id"] == "run_inference"
    assert workflow["iterations"][1]["generate_scenarios"]["status"] == "completed"
    assert workflow["iterations"][1]["run_inference"]["status"] == "running"
    assert stage_status_for_iteration(workflow, 1, "evaluate_results")["status"] == "pending"


def test_workflow_keeps_failure_and_skips_and_marks_final_branch_not_applicable():
    events = [
        {"sequence": 1, "iteration": 2, "event_type": "stage_started", "stage_id": "run_inference"},
        {"sequence": 2, "iteration": 2, "event_type": "stage_completed", "stage_id": "run_inference", "status": "failed", "payload": {"message": "detector error"}},
        {"sequence": 3, "iteration": 2, "event_type": "stage_started", "stage_id": "vlm_adjudication"},
        {"sequence": 4, "iteration": 2, "event_type": "stage_completed", "stage_id": "vlm_adjudication", "status": "skipped"},
    ]

    workflow = reduce_workflow_events(
        events,
        current_iteration=2,
        iterations_requested=2,
    )

    assert workflow["current_stages"]["run_inference"]["status"] == "failed"
    assert workflow["current_stages"]["vlm_adjudication"]["status"] == "skipped"
    assert workflow["current_stages"]["adaptive_decision"]["status"] == "not_applicable"
    assert workflow["current_stages"]["next_iteration"]["status"] == "not_applicable"
    assert workflow["active_stage"] is None


def test_fast_stage_is_completed_when_both_actual_events_arrive_in_one_poll():
    events = [
        {"sequence": 1, "iteration": 1, "event_type": "stage_started", "stage_id": "validate_configuration"},
        {"sequence": 2, "iteration": 1, "event_type": "stage_completed", "stage_id": "validate_configuration", "status": "completed", "duration_ms": 3},
    ]

    workflow = reduce_workflow_events(
        events,
        current_iteration=1,
        iterations_requested=1,
    )

    assert workflow["active_stage"] is None
    assert workflow["current_stages"]["validate_configuration"]["status"] == "completed"
    assert workflow["current_stages"]["validate_configuration"]["duration_ms"] == 3
