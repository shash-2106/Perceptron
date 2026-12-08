"""One fixed-policy LangGraph workflow shared by all Perceptron domains."""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping

from langgraph.graph import END, START, StateGraph

from src.agent.adapters import DomainAdapter
from src.agent.adaptive_policy import AdaptiveDecision, aggregate_paired_evidence
from src.agent.dashboard_contract import append_campaign_event, write_campaign_dashboard_snapshot
from src.agent.orchestration_state import AgentCampaignConfig, AgentCampaignState
from src.agent.policy_factory import create_policy
from src.agent.policy_interface import PolicyContext, PolicyDecision
from src.evaluation.regression_gate import evaluate_regression


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=f".{path.name}.", dir=path.parent, delete=False
        ) as file:
            temporary_path = file.name
            json.dump(payload, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _read_history(path: Path, campaign_id: str) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read campaign history {path}: {exc}") from exc
    if not isinstance(value, dict) or value.get("campaign_id") != campaign_id:
        raise ValueError(f"Campaign history does not match campaign {campaign_id!r}: {path}")
    iterations = value.get("iterations")
    if not isinstance(iterations, list):
        raise ValueError(f"Campaign history has no valid iterations list: {path}")
    return iterations


def build_perception_campaign_graph(
    adapters: Mapping[str, DomainAdapter],
    *,
    checkpointer: Any | None = None,
):
    """Compile the shared graph; domain behavior is resolved only through adapters."""
    detector_cache: dict[str, Any] = {}

    def adapter_for(state: AgentCampaignState) -> DomainAdapter:
        name = state.get("adapter_name", "")
        try:
            return adapters[name]
        except KeyError as exc:
            raise ValueError(f"No domain adapter registered for {name!r}") from exc

    def guarded(
        stage_name: str,
        operation: Callable[[AgentCampaignState], dict[str, Any]],
    ) -> Callable[[AgentCampaignState], dict[str, Any]]:
        def node(state: AgentCampaignState) -> dict[str, Any]:
            started_at = datetime.now(timezone.utc).isoformat()
            started_clock = perf_counter()
            event_dir = state.get("campaign_dir")
            event_campaign_id = state.get("campaign_id")
            if not event_dir and isinstance(state.get("config"), dict):
                try:
                    event_config = AgentCampaignConfig.model_validate(state["config"])
                except Exception:
                    event_config = None
                if event_config is not None:
                    event_dir = str(
                        Path(event_config.output_dir).expanduser().resolve()
                        / event_config.campaign_id
                    )
                    event_campaign_id = event_config.campaign_id
            iteration = state.get("iteration", 0)
            if event_dir and event_campaign_id:
                append_campaign_event(
                    event_dir,
                    campaign_id=event_campaign_id,
                    iteration=iteration,
                    event_type="stage_started",
                    status="running",
                    stage_id=stage_name,
                    stage_name=stage_name.replace("_", " ").title(),
                    timestamp=started_at,
                )
            try:
                updates = dict(operation(state))
                stage_result = updates.pop("_stage_status", "completed")
            except Exception as exc:
                errors = list(state.get("errors", []))
                errors.append({
                    "stage": stage_name,
                    "iteration": state.get("iteration", 0),
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                result = {
                    "status": "failed",
                    "errors": errors,
                    "stage_status": {**state.get("stage_status", {}), stage_name: "failed"},
                }
                stage_result = "failed"
                payload = {"error_type": type(exc).__name__, "message": str(exc)}
            else:
                result = {
                    **updates,
                    "stage_status": {
                        **state.get("stage_status", {}),
                        stage_name: stage_result,
                    },
                }
                payload = _event_payload(stage_name, updates)
            campaign_dir = state.get("campaign_dir")
            if campaign_dir:
                append_campaign_event(
                    campaign_dir,
                    campaign_id=state.get("campaign_id", ""),
                    iteration=state.get("iteration", 0),
                    event_type=_stage_event_type(stage_name),
                    status=stage_result,
                    payload=payload,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            if event_dir and event_campaign_id:
                append_campaign_event(
                    event_dir,
                    campaign_id=event_campaign_id,
                    iteration=iteration,
                    event_type="stage_completed",
                    status=stage_result,
                    stage_id=stage_name,
                    stage_name=stage_name.replace("_", " ").title(),
                    duration_ms=max(0, round((perf_counter() - started_clock) * 1000)),
                    payload=payload,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            return result

        node.__name__ = stage_name
        return node

    def _event_payload(stage_name: str, updates: dict[str, Any]) -> dict[str, Any]:
        if stage_name == "adaptive_decision":
            return {
                "decision": updates.get(
                    "policy_decision",
                    updates.get("adaptive_decision", {}),
                )
            }
        if stage_name == "generate_scenarios":
            scenarios = updates.get("scenarios", [])
            return {
                "scenario_count": len(scenarios),
                "transformations": sorted({
                    item.get("transformation", "") for item in scenarios
                }),
                "generation_failure_count": len(updates.get("generation_failures", [])),
            }
        if stage_name == "run_inference":
            return {"scenario_count": len(updates.get("detections", []))}
        if stage_name == "evaluate_results":
            return {"evaluation": updates.get("evaluation_result", {})}
        if stage_name == "regression_gate":
            return {"regression": updates.get("regression_result", {})}
        if stage_name in {"vlm_adjudication", "persist_hard_cases"}:
            key = "adjudications" if stage_name == "vlm_adjudication" else "hard_case_results"
            return {"records": updates.get(key, [])}
        return {}

    def _stage_event_type(stage_name: str) -> str:
        return {
            "select_domain_adapter": "adapter_selected",
            "validate_configuration": "configuration_validated",
            "load_detector": "detector_loaded",
            "generate_scenarios": "scenario_generation",
            "run_inference": "inference",
            "analyze_failures": "failure_analysis",
            "vlm_adjudication": "vlm_adjudication",
            "persist_hard_cases": "hard_case_storage",
            "evaluate_results": "evaluation",
            "regression_gate": "regression",
            "adaptive_decision": "adaptive_decision_generated",
            "validate_adaptive_decision": "adaptive_decision_validated",
        }.get(stage_name, stage_name)

    def _iteration_summary(state: AgentCampaignState) -> dict[str, Any]:
        policy_decision = state.get("policy_decision")
        adaptive_decision = state.get("adaptive_decision")

        return {
            "iteration": state["iteration"],
            "domain": state["domain"],
            "objective": state["objective"],
            "scenarios": state.get("scenarios", []),
            "generation_failures": state.get("generation_failures", []),
            "detection_count": sum(
                len(item.get("transformed_detections", []))
                for item in state.get("detections", [])
            ),
            "failure_analysis": state.get("failure_analysis", []),
            "adjudications": state.get("adjudications", []),
            "hard_case_results": state.get("hard_case_results", []),
            "evaluation": state.get("evaluation_result", {}),
            "adaptive_evidence": aggregate_paired_evidence(state.get("failure_analysis", [])),
            "regression": state.get("regression_result", {}),
            "policy_decision": (
                policy_decision
                if isinstance(policy_decision, dict)
                and policy_decision.get("iteration") == state["iteration"] + 1
                else None
            ),
            "adaptive_decision": (
                adaptive_decision
                if isinstance(adaptive_decision, dict)
                and adaptive_decision.get("iteration") == state["iteration"] + 1
                else None
            ),
            "stage_status": state.get("stage_status", {}),
            "errors": [
                error for error in state.get("errors", [])
                if error.get("iteration") == state["iteration"]
            ],
            "warnings": [
                warning for warning in state.get("warnings", [])
                if warning.get("iteration") == state["iteration"]
            ],
            "status": (
                "completed_with_errors"
                if any(error.get("iteration") == state["iteration"] for error in state.get("errors", []))
                else (
                    "completed_with_errors"
                    if any(warning.get("iteration") == state["iteration"] for warning in state.get("warnings", []))
                    else "completed"
                )
            ),
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

    def initialize(state: AgentCampaignState) -> dict[str, Any]:
        try:
            config = AgentCampaignConfig.model_validate(state["config"])
            campaign_dir = (Path(config.output_dir).expanduser().resolve() / config.campaign_id).resolve()
            if not campaign_dir.is_dir() and not campaign_dir.parent.is_dir():
                campaign_dir.parent.mkdir(parents=True, exist_ok=True)
            history_path = campaign_dir / "metadata" / "campaign_history.json"
            history = _read_history(history_path, config.campaign_id)
            serialized_config = config.model_dump(mode="json")
            config_path = campaign_dir / "metadata" / "orchestration_config.json"
            if config_path.is_file():
                try:
                    prior_config = json.loads(config_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Could not read campaign config {config_path}: {exc}") from exc
                normalized_prior_config = AgentCampaignConfig.model_validate(
                    prior_config
                ).model_dump(mode="json")

                if normalized_prior_config != serialized_config:
                    raise ValueError(
                        f"Campaign {config.campaign_id!r} already exists with a different configuration"
                    )
            else:
                _atomic_json(config_path, serialized_config)
            completed = {
                int(item["iteration"]) for item in history if "iteration" in item
            }
            prior_errors = [
                error
                for item in history
                for error in item.get("errors", [])
            ]
            prior_warnings = [
                warning
                for item in history
                for warning in item.get("warnings", [])
            ]
            iteration = next(
                (number for number in range(1, config.max_iterations + 1) if number not in completed),
                config.max_iterations + 1,
            )
            adaptive_decisions = [
                item["adaptive_decision"]
                for item in history
                if isinstance(item.get("adaptive_decision"), dict)
            ]

            policy_decisions = [
                item["policy_decision"]
                for item in history
                if isinstance(item.get("policy_decision"), dict)
            ]

            active_transformations = list(config.transformations)
            active_severity = config.severity

            if 1 < iteration <= config.max_iterations:
                prior_policy_decision = next(
                    (
                        item["policy_decision"]
                        for item in reversed(history)
                        if isinstance(item.get("policy_decision"), dict)
                        and item["policy_decision"].get("iteration") == iteration
                    ),
                    None,
                )

                # Prefer the generic policy decision for newly executed iterations.
                if prior_policy_decision:
                    validated_policy = PolicyDecision(**prior_policy_decision)
                    active_transformations = [
                        validated_policy.selected_transformation
                    ]
                    active_severity = validated_policy.severity

                else:
                    # Fall back to the legacy adaptive decision format.
                    prior_adaptive_decision = next(
                        (
                            item["adaptive_decision"]
                            for item in reversed(history)
                            if isinstance(item.get("adaptive_decision"), dict)
                            and item["adaptive_decision"].get("iteration") == iteration
                        ),
                        None,
                    )

                    if prior_adaptive_decision:
                        validated_adaptive = AdaptiveDecision.model_validate(
                            prior_adaptive_decision
                        )
                        active_transformations = list(
                            validated_adaptive.selected_transformations
                        )
                        active_severity = validated_adaptive.severity
                    else:
                        prior_warnings.append({
                            "stage": "policy_decision",
                            "iteration": iteration,
                            "reason": (
                                "No persisted policy decision for the next iteration; "
                                "using configured initial conditions."
                            ),
                        })
            updates = {
                "config": serialized_config,
                "campaign_id": config.campaign_id,
                "domain": config.domain,
                "objective": config.objective,
                "max_iterations": config.max_iterations,
                "iteration": iteration,
                "status": "completed" if iteration > config.max_iterations else "running",
                "campaign_dir": str(campaign_dir),
                "history": history,
                "errors": prior_errors,
                "warnings": prior_warnings,
                "stage_status": {"initialize": "completed"},
                "started_at": datetime.now(timezone.utc).isoformat(),
                "active_transformations": active_transformations,
                "active_severity": active_severity,
                "adaptive_decisions": adaptive_decisions,
                "policy_decisions": policy_decisions,
                "selection_policy": config.selection_policy,
            }
            append_campaign_event(
                campaign_dir,
                campaign_id=config.campaign_id,
                iteration=max(0, iteration),
                event_type="campaign_initialized",
                status="resumed" if history else "started",
                payload={
                    "objective": config.objective,
                    "domain": config.domain,
                    "selection_policy": config.selection_policy,
                    "max_iterations": config.max_iterations,
                    "initial_transformations": config.transformations,
                    "dataset_config": str(config.dataset_config),
                    "checkpoint": config.checkpoint_path,
                },
                timestamp=updates["started_at"],
            )
            return updates
        except Exception as exc:
            errors = list(state.get("errors", []))
            errors.append({
                "stage": "initialize",
                "iteration": 0,
                "error_type": type(exc).__name__,
                "message": str(exc),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            return {
                "status": "failed",
                "errors": errors,
                "stage_status": {"initialize": "failed"},
            }

    def select_adapter(state: AgentCampaignState) -> dict[str, Any]:
        domain = state["domain"]
        if domain not in adapters:
            raise ValueError(f"Unsupported domain {domain!r}; available: {', '.join(sorted(adapters))}")
        return {"adapter_name": domain}

    def validate(state: AgentCampaignState) -> dict[str, Any]:
        config = AgentCampaignConfig.model_validate(state["config"])
        return {"dataset_info": adapter_for(state).validate_config(config)}

    def load_detector(state: AgentCampaignState) -> dict[str, Any]:
        config = AgentCampaignConfig.model_validate(state["config"])
        detector_cache[state["campaign_id"]] = adapter_for(state).load_detector(
            config, state["dataset_info"]
        )
        return {"detector_status": "loaded"}

    def generate(state: AgentCampaignState) -> dict[str, Any]:
        config = AgentCampaignConfig.model_validate(state["config"])
        iteration_config = config.model_copy(update={
            "transformations": state.get("active_transformations", config.transformations),
            "severity": state.get("active_severity", config.severity),
        })
        output = adapter_for(state).generate_scenarios(
            iteration_config, state["iteration"], Path(state["campaign_dir"])
        )
        warnings = list(state.get("warnings", []))
        warnings.extend({
            "stage": "generate_scenarios",
            "iteration": state["iteration"],
            **item,
        } for item in output.get("generation_failures", []))
        return {
            "scenarios": output["scenarios"],
            "generation_failures": output.get("generation_failures", []),
            "warnings": warnings,
        }

    def inference(state: AgentCampaignState) -> dict[str, Any]:
        detector = detector_cache[state["campaign_id"]]
        detections = adapter_for(state).run_inference(detector, state.get("scenarios", []))
        return {"detections": detections}

    def analyze(state: AgentCampaignState) -> dict[str, Any]:
        analyses = adapter_for(state).analyze_failures(
            state.get("scenarios", []),
            state.get("detections", []),
            state["dataset_info"],
        )
        return {"failure_analysis": analyses}

    def adjudicate(state: AgentCampaignState) -> dict[str, Any]:
        adjudications = adapter_for(state).adjudicate_failures(state.get("failure_analysis", []))
        statuses = {item.get("adjudication_status", item.get("status")) for item in adjudications}
        skipped_statuses = {"skipped", "not_configured", "no_failure_detected"}
        return {
            "adjudications": adjudications,
            "_stage_status": "skipped" if not adjudications or statuses.issubset(skipped_statuses) else "completed",
        }

    def persist(state: AgentCampaignState) -> dict[str, Any]:
        config = AgentCampaignConfig.model_validate(state["config"])
        records = adapter_for(state).persist_hard_cases(
            config, state.get("adjudications", [])
        )
        skipped = not records or all(item.get("status") == "skipped" for item in records)
        return {"hard_case_results": records, "_stage_status": "skipped" if skipped else "completed"}

    def evaluate(state: AgentCampaignState) -> dict[str, Any]:
        return {
            "evaluation_result": adapter_for(state).evaluate_results(
                state.get("failure_analysis", [])
            )
        }

    def regression(state: AgentCampaignState) -> dict[str, Any]:
        config = AgentCampaignConfig.model_validate(state["config"])
        baseline_path, candidate_path = config.baseline_benchmark, config.candidate_benchmark
        if not baseline_path and not candidate_path:
            return {"regression_result": {
                "status": "unavailable",
                "reason": "No candidate and compatible baseline benchmark pair was supplied.",
            }, "_stage_status": "skipped"}
        if not baseline_path or not candidate_path:
            return {"regression_result": {
                "status": "unavailable",
                "reason": "Both baseline_benchmark and candidate_benchmark are required.",
            }, "_stage_status": "skipped"}
        baseline = json.loads(Path(baseline_path).expanduser().read_text(encoding="utf-8"))
        candidate = json.loads(Path(candidate_path).expanduser().read_text(encoding="utf-8"))
        return {"regression_result": evaluate_regression(baseline, candidate)}

    def summarize_iteration(state: AgentCampaignState) -> dict[str, Any]:
        summary = _iteration_summary(state)
        history = [*state.get("history", []), summary]
        history_path = Path(state["campaign_dir"]) / "metadata" / "campaign_history.json"
        _atomic_json(history_path, {"campaign_id": state["campaign_id"], "iterations": history})
        append_campaign_event(
            state["campaign_dir"],
            campaign_id=state["campaign_id"],
            iteration=state["iteration"],
            event_type="iteration_completed",
            status=summary["status"],
            payload={
                "transformations": sorted({
                    item.get("transformation", "") for item in summary["scenarios"]
                }),
                "valid_pairs": summary["adaptive_evidence"]["valid_pairs"],
                "degradation_score": summary["adaptive_evidence"]["robustness_degradation_score"],
            },
            timestamp=summary["completed_at"],
        )
        return {
            "iteration_summary": summary,
            "history": history,
            "status": "completed" if state["iteration"] >= state["max_iterations"] else "running",
        }

    def record_failed_iteration(state: AgentCampaignState) -> dict[str, Any]:
        iteration = state.get("iteration", 0)
        if iteration < 1:
            return {}
        if any(item.get("iteration") == iteration for item in state.get("history", [])):
            return {}
        summary = {
            "iteration": iteration,
            "domain": state.get("domain"),
            "objective": state.get("objective"),
            "stage_status": state.get("stage_status", {}),
            "errors": [
                error for error in state.get("errors", [])
                if error.get("iteration") in (iteration, 0)
            ],
            "warnings": [],
            "status": "failed",
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        history = [*state.get("history", []), summary]
        campaign_dir = state.get("campaign_dir")
        if campaign_dir:
            _atomic_json(
                Path(campaign_dir) / "metadata" / "campaign_history.json",
                {"campaign_id": state.get("campaign_id"), "iterations": history},
            )
            append_campaign_event(
                campaign_dir,
                campaign_id=state.get("campaign_id", ""),
                iteration=iteration,
                event_type="iteration_failed",
                status="failed",
                payload={"errors": summary["errors"], "stage_status": summary["stage_status"]},
                timestamp=summary["completed_at"],
            )
        return {"history": history, "iteration_summary": summary}

    def adaptive_decision(state: AgentCampaignState) -> dict[str, Any]:
        config = AgentCampaignConfig.model_validate(state["config"])

        policy = create_policy(config.selection_policy)

        context = PolicyContext(
            campaign_id=state["campaign_id"],
            iteration=state["iteration"] + 1,
            seed=config.seed,
            supported_transformations=tuple(
                adapter_for(state).get_available_transformations()
            ),
            objective=config.objective,
            current_severity=state.get(
                "active_severity",
                config.severity,
            ),
            history=tuple(state.get("history", [])),
            current_iteration_record=_iteration_summary(state),
        )

        decision = policy.select(context)
        context.validate_decision(decision)

        return {
            "policy_decision": decision.to_dict(),
        }

    def validate_adaptive_decision(state: AgentCampaignState) -> dict[str, Any]:
        decision = PolicyDecision(**state["policy_decision"])
        config = AgentCampaignConfig.model_validate(state["config"])

        supported = set(adapter_for(state).get_available_transformations())

        if decision.policy_name != config.selection_policy:
            raise ValueError(
                "Policy decision does not match the configured selection policy"
            )

        if decision.iteration != state["iteration"] + 1:
            raise ValueError(
                "Policy decision does not target the next campaign iteration"
            )

        if decision.seed != config.seed:
            raise ValueError(
                "Policy decision seed does not match the campaign seed"
            )

        if decision.selected_transformation not in supported:
            raise ValueError(
                "Policy decision selected an unsupported transformation"
            )

        decisions = [
            *state.get("policy_decisions", []),
            decision.to_dict(),
        ]

        return {
            "policy_decision": decision.to_dict(),
            "active_transformations": [
                decision.selected_transformation
            ],
            "active_severity": decision.severity,
            "policy_decisions": decisions,
        }

    def finalize(state: AgentCampaignState) -> dict[str, Any]:
        errors = list(state.get("errors", []))
        warnings = list(state.get("warnings", []))
        regression_status = state.get("regression_result", {}).get("status")
        if errors:
            status = "failed"
        elif regression_status == "FAIL":
            status = "completed_with_regression_failure"
        elif regression_status == "INVALID":
            status = "completed_with_invalid_regression"
        elif warnings:
            status = "completed_with_errors"
        elif state.get("status") == "completed":
            status = "completed"
        else:
            status = state.get("status", "completed")
        report = {
            "campaign_id": state.get("campaign_id"),
            "domain": state.get("domain"),
            "objective": state.get("objective"),
            "status": status,
            "iterations_requested": state.get("max_iterations"),
            "iterations_completed": len(state.get("history", [])),
            "history": state.get("history", []),
            "errors": errors,
            "warnings": warnings,
            "dataset_info": state.get("dataset_info", {}),
            "checkpoint_path": state.get("dataset_info", {}).get("checkpoint_path"),
            "initial_transformations": AgentCampaignConfig.model_validate(
                state["config"]
            ).transformations,
            "selection_policy": state.get(
                "selection_policy",
                AgentCampaignConfig.model_validate(state["config"]).selection_policy,
            ),
            "policy_decisions": state.get("policy_decisions", []),
            "adaptive_decisions": state.get("adaptive_decisions", []),
            "final_regression": state.get("regression_result", {
                "status": "unavailable",
                "reason": "No iteration evaluation was completed.",
            }),
            "artifact_dir": campaign_dir if (campaign_dir := state.get("campaign_dir")) else None,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        if campaign_dir:
            _atomic_json(Path(campaign_dir) / "final_report.json", report)
            append_campaign_event(
                campaign_dir,
                campaign_id=state.get("campaign_id", ""),
                iteration=state.get("iteration", 0),
                event_type=(
                    "campaign_completed"
                    if status == "completed"
                    else "campaign_failed"
                    if status == "failed"
                    else "campaign_finished"
                ),
                status=status,
                payload={
                    "iterations_completed": report["iterations_completed"],
                    "iterations_requested": report["iterations_requested"],
                    "final_report": str(Path(campaign_dir) / "final_report.json"),
                },
                timestamp=report["completed_at"],
            )
            write_campaign_dashboard_snapshot(
                Path(campaign_dir).parent, state["campaign_id"]
            )
        return {"status": status, "final_report": report}

    workflow = StateGraph(AgentCampaignState)
    workflow.add_node("initialize_campaign", guarded("initialize_campaign", initialize))
    workflow.add_node("select_domain_adapter", guarded("select_domain_adapter", select_adapter))
    workflow.add_node("validate_configuration", guarded("validate_configuration", validate))
    workflow.add_node("load_detector", guarded("load_detector", load_detector))
    workflow.add_node("generate_scenarios", guarded("generate_scenarios", generate))
    workflow.add_node("run_inference", guarded("run_inference", inference))
    workflow.add_node("analyze_failures", guarded("analyze_failures", analyze))
    workflow.add_node("vlm_adjudication", guarded("vlm_adjudication", adjudicate))
    workflow.add_node("persist_hard_cases", guarded("persist_hard_cases", persist))
    workflow.add_node("evaluate_results", guarded("evaluate_results", evaluate))
    workflow.add_node("regression_gate", guarded("regression_gate", regression))
    workflow.add_node("summarize_iteration", guarded("summarize_iteration", summarize_iteration))
    workflow.add_node("adaptive_decision", guarded("adaptive_decision", adaptive_decision))
    workflow.add_node(
        "validate_adaptive_decision",
        guarded("validate_adaptive_decision", validate_adaptive_decision),
    )
    workflow.add_node(
        "record_failed_iteration",
        guarded("record_failed_iteration", record_failed_iteration),
    )
    workflow.add_node("finalize_campaign", guarded("finalize_campaign", finalize))

    workflow.add_edge(START, "initialize_campaign")

    def after_initialize(state: AgentCampaignState) -> str:
        if state.get("status") == "failed":
            return "finalize_campaign"
        if state.get("status") == "completed":
            return "finalize_campaign"
        return "select_domain_adapter"

    workflow.add_conditional_edges("initialize_campaign", after_initialize)
    stages = [
        ("select_domain_adapter", "validate_configuration"),
        ("validate_configuration", "load_detector"),
        ("load_detector", "generate_scenarios"),
        ("generate_scenarios", "run_inference"),
        ("run_inference", "analyze_failures"),
        ("analyze_failures", "vlm_adjudication"),
        ("vlm_adjudication", "persist_hard_cases"),
        ("persist_hard_cases", "evaluate_results"),
        ("evaluate_results", "regression_gate"),
        ("regression_gate", "summarize_iteration"),
    ]

    def stage_route(stage_name: str, next_stage: str) -> Callable[[AgentCampaignState], str]:
        def route(state: AgentCampaignState) -> str:
            if state.get("status") == "failed":
                return "record_failed_iteration"
            return next_stage
        return route

    for current, following in stages[:-1]:
        workflow.add_conditional_edges(current, stage_route(current, following))

    def after_regression(state: AgentCampaignState) -> str:
        if state.get("status") == "failed":
            return "record_failed_iteration"
        if state["iteration"] < state["max_iterations"]:
            return "adaptive_decision"
        return "summarize_iteration"

    workflow.add_conditional_edges("regression_gate", after_regression)
    workflow.add_conditional_edges(
        "adaptive_decision",
        stage_route("adaptive_decision", "validate_adaptive_decision"),
    )
    workflow.add_conditional_edges(
        "validate_adaptive_decision",
        stage_route("validate_adaptive_decision", "summarize_iteration"),
    )

    def after_summary(state: AgentCampaignState) -> str:
        if state.get("status") == "failed":
            return "record_failed_iteration"
        if state["iteration"] < state["max_iterations"]:
            return "next_iteration"
        return "finalize_campaign"

    def next_iteration(state: AgentCampaignState) -> dict[str, Any]:
        next_number = state["iteration"] + 1
        append_campaign_event(
            state["campaign_dir"],
            campaign_id=state["campaign_id"],
            iteration=next_number,
            event_type="next_iteration_started",
            status="running",
            payload={
                "transformations": state.get("active_transformations", []),
                "severity": state.get("active_severity"),
            },
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        return {
            "iteration": next_number,
            "status": "running",
            "stage_status": {},
            "scenarios": [],
            "generation_failures": [],
            "detections": [],
            "failure_analysis": [],
            "adjudications": [],
            "hard_case_results": [],
            "evaluation_result": {},
            "regression_result": {},
            "adaptive_decision": {},
            "policy_decision": {},
        }

    workflow.add_node("next_iteration", guarded("next_iteration", next_iteration))
    workflow.add_conditional_edges("summarize_iteration", after_summary)
    workflow.add_edge("next_iteration", "generate_scenarios")
    workflow.add_edge("record_failed_iteration", "finalize_campaign")
    workflow.add_edge("finalize_campaign", END)
    return workflow.compile(checkpointer=checkpointer)


def make_initial_state(config: AgentCampaignConfig | dict[str, Any]) -> AgentCampaignState:
    """Build the JSON-compatible initial state for graph invocation or streaming."""
    values = config.model_dump(mode="json") if isinstance(config, AgentCampaignConfig) else config
    return {
        "config": dict(values),
        "status": "initializing",
        "iteration": 0,
        "errors": [],
        "warnings": [],
        "history": [],
        "stage_status": {},
    }
