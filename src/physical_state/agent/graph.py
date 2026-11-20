"""LangGraph state machine of the closed-loop campaign.

    initialize → validate → select adapters → load model
        ┌──────────────────────────────────────────────────────────────────────────┐
        ▼                                                                          │ continue
    select next stress conditions → generate scenarios → generate observations     │
    → inference → uncertainty → evaluate → analyse failures → mine → persist       │
    → evaluate campaign → check iteration limit ───────────────────────────────────┘
                                   │ retrain                         │ finish / stop
                                   ▼                                 ▼
    prepare retraining dataset → HUMAN APPROVAL (interrupt) → retrain   final report
    → regression gate → register model ──(next round)──► select next stress conditions

Any node error routes to the final report with status "failed".
"""
from __future__ import annotations

import traceback
from typing import Any, Callable, TypedDict

from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph

from src.physical_state.agent.nodes import build_nodes
from src.physical_state.runtime import AppContext

# (node, label, description): shown on the dashboard's Campaign Runner page.
STAGES: list[tuple[str, str, str]] = [
    ("initialize_campaign", "Initialize campaign", "Create campaign directory and state"),
    ("validate_configuration", "Validate configuration", "Check environments, conditions, datasets"),
    ("select_scenario_adapters", "Select scenario adapters", "Instantiate one simulator per environment"),
    ("load_current_model", "Load current model", "Load and hash-verify the model under test"),
    ("select_next_stress_conditions", "Select next stress conditions", "Thompson-sampling policy picks cells"),
    ("generate_test_scenarios", "Generate test scenarios", "Turn chosen cells into seeded scenario specs"),
    ("generate_observations", "Generate observations", "Render sequences in the simulator (world model)"),
    ("run_perception_inference", "Run perception inference", "MC-dropout predictions for every sequence"),
    ("estimate_uncertainty", "Estimate uncertainty", "Entropy, mutual information, escalations"),
    ("evaluate_predictions", "Evaluate predictions", "Metrics against simulator ground truth"),
    ("analyze_failures", "Analyze failures", "Categorise false/missed state changes etc."),
    ("mine_hard_cases", "Mine hard cases", "Select failures; re-render to verify determinism"),
    ("persist_hard_cases", "Persist hard cases", "Store in SQLite with SHA-256 de-duplication"),
    ("evaluate_campaign", "Evaluate campaign", "Update policy evidence and iteration summary"),
    ("check_iteration_limit", "Check iteration limit", "Continue, pause, stop or start retraining"),
    ("prepare_retraining_dataset", "Prepare retraining dataset", "Leakage check, family split, manifest"),
    ("human_approval_gate", "Human approval gate", "Waits for a reviewer to approve the batch"),
    ("retrain_model", "Retrain model", "Fine-tune on approved hard cases + replay"),
    ("run_regression_evaluation", "Regression evaluation", "PASS / FAIL / INVALID on fixed val sets"),
    ("register_updated_model", "Register updated model", "Promote on PASS, keep old model otherwise"),
    ("generate_final_report", "Generate final report", "Write JSON + Markdown report"),
]
FINAL = "generate_final_report"


class CampaignState(TypedDict, total=False):
    campaign_id: str
    config: dict[str, Any]
    status: str
    error: str
    failed_stage: str
    started_at: str
    round: int
    iteration: int
    round_iteration: int
    model_version: str
    base_model_version: str
    cell_count: int
    adapters: list[dict[str, Any]]
    policy_stats: dict[str, list[float]]
    decision: dict[str, Any]
    scenario_count: int
    observations: dict[str, Any]
    inference: dict[str, Any]
    uncertainty_summary: dict[str, Any]
    iteration_metrics: dict[str, Any]
    failure_counts: dict[str, int]
    policy_failure_rate: float
    mined: dict[str, Any]
    persisted: dict[str, Any]
    hard_case_ids: list[str]
    iteration_summaries: list[dict[str, Any]]
    next_action: str
    stop_reason: str
    round_end_reason: str
    training_run_id: str
    manifest_counts: dict[str, Any]
    approval: dict[str, Any]
    candidate_version: str
    regression: dict[str, Any]
    used_case_ids: list[str]
    rounds: list[dict[str, Any]]
    final_report_path: str


def _guard(ctx: AppContext, name: str, function: Callable[[dict], dict]) -> Callable[[dict], dict]:
    def run(state: dict) -> dict:
        campaign_id = state.get("campaign_id")
        ctx.database.record_event("stage_started", {"stage": name}, campaign_id=campaign_id,
                                  iteration=state.get("iteration"))
        try:
            update = function(state)
        except GraphBubbleUp:  # interrupts (pause / approval) must propagate to LangGraph
            raise
        except Exception as exc:
            ctx.database.record_event("stage_failed", {"stage": name, "error": f"{type(exc).__name__}: {exc}",
                                                       "traceback": traceback.format_exc()[-4000:]},
                                      campaign_id=campaign_id, iteration=state.get("iteration"))
            return {"error": f"{type(exc).__name__}: {exc}", "failed_stage": name, "status": "failed"}
        summary = {k: v for k, v in update.items()
                   if k not in ("policy_stats", "iteration_summaries", "hard_case_ids", "used_case_ids", "decision")}
        ctx.database.record_event("stage_completed", {"stage": name, "update": summary}, campaign_id=campaign_id,
                                  iteration=update.get("iteration", state.get("iteration")))
        return update
    return run


def build_graph(ctx: AppContext) -> StateGraph:
    nodes = build_nodes(ctx)
    graph = StateGraph(CampaignState)
    for name, _, _ in STAGES:
        graph.add_node(name, _guard(ctx, name, nodes[name]))
    graph.add_edge(START, "initialize_campaign")

    def then(next_node: str):
        return lambda state: FINAL if state.get("error") else next_node

    linear = ["initialize_campaign", "validate_configuration", "select_scenario_adapters", "load_current_model",
              "select_next_stress_conditions", "generate_test_scenarios", "generate_observations",
              "run_perception_inference", "estimate_uncertainty", "evaluate_predictions", "analyze_failures",
              "mine_hard_cases", "persist_hard_cases", "evaluate_campaign", "check_iteration_limit"]
    for current, following in zip(linear, linear[1:]):
        graph.add_conditional_edges(current, then(following), [following, FINAL])

    def after_check(state: dict) -> str:
        if state.get("error"):
            return FINAL
        return {"continue": "select_next_stress_conditions", "retrain": "prepare_retraining_dataset"}.get(
            state.get("next_action"), FINAL)

    graph.add_conditional_edges("check_iteration_limit", after_check,
                                ["select_next_stress_conditions", "prepare_retraining_dataset", FINAL])
    graph.add_conditional_edges("prepare_retraining_dataset",
                                lambda s: "human_approval_gate" if not s.get("error") and s.get("next_action") == "approve"
                                else FINAL, ["human_approval_gate", FINAL])
    graph.add_conditional_edges("human_approval_gate",
                                lambda s: "retrain_model" if not s.get("error") and s.get("next_action") == "retrain"
                                else FINAL, ["retrain_model", FINAL])
    graph.add_conditional_edges("retrain_model", then("run_regression_evaluation"), ["run_regression_evaluation", FINAL])
    graph.add_conditional_edges("run_regression_evaluation", then("register_updated_model"),
                                ["register_updated_model", FINAL])
    graph.add_conditional_edges("register_updated_model",
                                lambda s: "select_next_stress_conditions"
                                if not s.get("error") and s.get("next_action") == "continue" else FINAL,
                                ["select_next_stress_conditions", FINAL])
    graph.add_edge(FINAL, END)
    return graph
