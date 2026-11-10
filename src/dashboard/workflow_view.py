"""Pure helpers for rendering actual LangGraph execution events."""
from __future__ import annotations

from typing import Any


WORKFLOW_STAGES = (
    ("initialize_campaign", "Campaign initialization"),
    ("select_domain_adapter", "Driving adapter selection"),
    ("validate_configuration", "Dataset and configuration validation"),
    ("load_detector", "IDD-AW model loading"),
    ("generate_scenarios", "Scenario generation and adverse condition"),
    ("run_inference", "YOLO source and transformed inference"),
    ("analyze_failures", "Detection matching and failure analysis"),
    ("vlm_adjudication", "Optional VLM judgement"),
    ("persist_hard_cases", "Optional hard-case storage"),
    ("evaluate_results", "Paired evaluation"),
    ("regression_gate", "Optional benchmark regression gate"),
    ("adaptive_decision", "Adaptive condition selection"),
    ("validate_adaptive_decision", "Adaptive decision validation"),
    ("summarize_iteration", "Iteration history persistence"),
    ("next_iteration", "Conditional loop to next iteration"),
    ("record_failed_iteration", "Failed-iteration persistence"),
    ("finalize_campaign", "Final report and campaign completion"),
)

_STAGE_LABELS = dict(WORKFLOW_STAGES)


def reduce_workflow_events(
    events: list[dict[str, Any]],
    *,
    current_iteration: int,
    iterations_requested: int,
) -> dict[str, Any]:
    """Reduce ordered event history into per-iteration node statuses."""
    by_iteration: dict[int, dict[str, dict[str, Any]]] = {}
    active_stage: dict[str, Any] | None = None

    for event in events:
        stage_id = event.get("stage_id")
        if not stage_id:
            continue
        iteration = int(event.get("iteration", 0))
        stages = by_iteration.setdefault(iteration, {})
        event_type = event.get("event_type")
        if event_type == "stage_started":
            stages[stage_id] = {
                "status": "running",
                "started_at": event.get("timestamp"),
                "stage_name": event.get("stage_name") or _STAGE_LABELS.get(stage_id, stage_id),
                "payload": event.get("payload", {}),
            }
            active_stage = {
                "iteration": iteration,
                "stage_id": stage_id,
                "stage_name": event.get("stage_name") or _STAGE_LABELS.get(stage_id, stage_id),
            }
        elif event_type == "stage_completed":
            stages[stage_id] = {
                "status": event.get("status", "completed"),
                "started_at": stages.get(stage_id, {}).get("started_at"),
                "completed_at": event.get("timestamp"),
                "duration_ms": event.get("duration_ms"),
                "stage_name": event.get("stage_name") or _STAGE_LABELS.get(stage_id, stage_id),
                "payload": event.get("payload", {}),
            }
            if active_stage and (
                active_stage["iteration"] == iteration
                and active_stage["stage_id"] == stage_id
            ):
                active_stage = None

    if active_stage and active_stage["iteration"] != current_iteration:
        active_stage = None

    current_stages = by_iteration.get(current_iteration, {})
    if current_iteration >= iterations_requested:
        for stage_id in ("adaptive_decision", "validate_adaptive_decision", "next_iteration"):
            current_stages.setdefault(stage_id, {
                "status": "not_applicable",
                "stage_name": _STAGE_LABELS[stage_id],
                "reason": "Not executed after the final requested iteration.",
            })

    return {
        "active_stage": active_stage,
        "iterations": by_iteration,
        "current_stages": current_stages,
        "current_iteration": current_iteration,
        "iterations_requested": iterations_requested,
    }


def stage_status_for_iteration(
    workflow: dict[str, Any],
    iteration: int,
    stage_id: str,
) -> dict[str, Any]:
    return workflow.get("iterations", {}).get(iteration, {}).get(
        stage_id,
        {"status": "pending", "stage_name": _STAGE_LABELS.get(stage_id, stage_id)},
    )
