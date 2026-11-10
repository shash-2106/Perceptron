"""One fixed-policy LangGraph workflow shared by all Perceptron domains."""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from langgraph.graph import END, START, StateGraph

from src.agent.adapters import DomainAdapter
from src.agent.orchestration_state import AgentCampaignConfig, AgentCampaignState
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
            try:
                updates = operation(state)
            except Exception as exc:
                errors = list(state.get("errors", []))
                errors.append({
                    "stage": stage_name,
                    "iteration": state.get("iteration", 0),
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                return {
                    "status": "failed",
                    "errors": errors,
                    "stage_status": {**state.get("stage_status", {}), stage_name: "failed"},
                }
            return {
                **updates,
                "stage_status": {
                    **state.get("stage_status", {}),
                    stage_name: "completed",
                },
            }

        node.__name__ = stage_name
        return node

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
                if prior_config != serialized_config:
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
            return {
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
            }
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
        output = adapter_for(state).generate_scenarios(
            config, state["iteration"], Path(state["campaign_dir"])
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
        return {"adjudications": adjudications}

    def persist(state: AgentCampaignState) -> dict[str, Any]:
        config = AgentCampaignConfig.model_validate(state["config"])
        records = adapter_for(state).persist_hard_cases(
            config, state.get("adjudications", [])
        )
        return {"hard_case_results": records}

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
            }}
        if not baseline_path or not candidate_path:
            return {"regression_result": {
                "status": "unavailable",
                "reason": "Both baseline_benchmark and candidate_benchmark are required.",
            }}
        baseline = json.loads(Path(baseline_path).expanduser().read_text(encoding="utf-8"))
        candidate = json.loads(Path(candidate_path).expanduser().read_text(encoding="utf-8"))
        return {"regression_result": evaluate_regression(baseline, candidate)}

    def summarize_iteration(state: AgentCampaignState) -> dict[str, Any]:
        completed_at = datetime.now(timezone.utc).isoformat()
        summary = {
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
            "regression": state.get("regression_result", {}),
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
            "completed_at": completed_at,
        }
        history = [*state.get("history", []), summary]
        history_path = Path(state["campaign_dir"]) / "metadata" / "campaign_history.json"
        _atomic_json(history_path, {"campaign_id": state["campaign_id"], "iterations": history})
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
        return {"history": history, "iteration_summary": summary}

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
            "final_regression": state.get("regression_result", {
                "status": "unavailable",
                "reason": "No iteration evaluation was completed.",
            }),
            "artifact_dir": campaign_dir if (campaign_dir := state.get("campaign_dir")) else None,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        if campaign_dir:
            _atomic_json(Path(campaign_dir) / "final_report.json", report)
        return {"status": status, "final_report": report}

    workflow = StateGraph(AgentCampaignState)
    workflow.add_node("initialize_campaign", initialize)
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
    workflow.add_node("record_failed_iteration", record_failed_iteration)
    workflow.add_node("finalize_campaign", finalize)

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

    for current, following in stages:
        workflow.add_conditional_edges(current, stage_route(current, following))

    def after_summary(state: AgentCampaignState) -> str:
        if state.get("status") == "failed":
            return "record_failed_iteration"
        if state["iteration"] < state["max_iterations"]:
            return "next_iteration"
        return "finalize_campaign"

    def next_iteration(state: AgentCampaignState) -> dict[str, Any]:
        return {
            "iteration": state["iteration"] + 1,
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
        }

    workflow.add_node("next_iteration", next_iteration)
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
