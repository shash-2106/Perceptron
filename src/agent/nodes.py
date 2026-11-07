"""LangGraph nodes: observe -> decide -> execute -> observe."""
from __future__ import annotations

import os
from typing import Any
from langgraph.types import interrupt
from langchain_openai import ChatOpenAI

from src.agent.prompts import AGENT_SYSTEM_PROMPT
from src.agent.state import AgentDecision, CampaignState
from src.agent.tools import AgentServices, build_tools


def create_nodes(services: AgentServices):
    tools = build_tools(services)

    api_key = os.getenv("AGENT_LLM_API_KEY") or os.getenv("NVIDIA_API_KEY")
    model_name = os.getenv("AGENT_LLM_MODEL")
    base_url = os.getenv("AGENT_LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    if not api_key or not model_name:
        raise RuntimeError(
            "Set AGENT_LLM_API_KEY and AGENT_LLM_MODEL. For NVIDIA hosted NIM, "
            "use an available model from the NVIDIA API catalog."
        )
    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        timeout=120,
        max_retries=2,
    ).with_structured_output(AgentDecision)

    def observe_node(state: CampaignState) -> dict[str, Any]:
        history = services.store.recent_events(state["campaign_id"], limit=30)
        observation = {
            "iteration": state.get("iteration", 0),
            "max_iterations": state["max_iterations"],
            "current_scenario": state.get("current_scenario"),
            "detections": state.get("detections"),
            "verification": state.get("verification"),
            "last_action": state.get("last_action"),
            "last_result": state.get("last_result"),
            "error": state.get("error"),
            "history": history,
        }
        services.store.record_event(state["campaign_id"], "observation", observation)
        return {"history": history, "error": None}

    def decide_node(state: CampaignState) -> dict[str, Any]:
        context = {
            "campaign_id": state["campaign_id"],
            "domain": state["domain"],
            "objective": state["objective"],
            "iteration": state.get("iteration", 0),
            "max_iterations": state["max_iterations"],
            "current_scenario": state.get("current_scenario"),
            "detections": state.get("detections"),
            "verification": state.get("verification"),
            "last_action": state.get("last_action"),
            "last_result": state.get("last_result"),
            "error": state.get("error"),
            "history": state.get("history", []),
            "available_actions": list(tools.keys()) + ["stop"],
        }
        decision: AgentDecision = llm.invoke([
            ("system", AGENT_SYSTEM_PROMPT),
            ("human", "Choose the next action from this live campaign state:\n" + str(context)),
        ])

        # Deterministic guardrails override the model if it exceeds the test cap.
        if state.get("iteration", 0) >= state["max_iterations"] and decision.action in {
            "generate_scenario", "run_perception"
        }:
            decision = AgentDecision(
                action="stop",
                reason="Maximum perception-test iteration limit has been reached.",
                params={},
            )

        decision_dict = decision.model_dump()
        services.store.record_event(state["campaign_id"], "agent_decision", decision_dict)
        return {"decision": decision_dict}

    def execute_node(state: CampaignState) -> dict[str, Any]:
        decision = state["decision"]
        action = decision["action"]
        params = dict(decision.get("params") or {})
        campaign_id = state["campaign_id"]
        domain = state["domain"]

        if action == "stop":
            services.store.set_status(campaign_id, "completed")
            services.store.record_event(campaign_id, "campaign_stopped", {"reason": decision.get("reason")})
            return {"last_action": action, "last_result": {"reason": decision.get("reason")}, "status": "completed"}

        if action == "generate_scenario":
            params.setdefault("domain", domain)
            params.setdefault("prompt", state["objective"])
        elif action == "retrieve_scenario":
            params.setdefault("domain", domain)
        elif action == "run_perception":
            scenario = state.get("current_scenario")
            if not scenario:
                return {
                    "last_action": action,
                    "last_result": {"error": "No current scenario to test"},
                    "error": "No current scenario",
                    "step_count": state.get("step_count", 0) + 1,
                }
            params.setdefault("image_path", scenario["image_path"])
        elif action == "verify_failure":
            scenario = state.get("current_scenario") or {}
            params.setdefault("scenario_id", scenario.get("scenario_id", ""))
            params.setdefault("image_path", scenario.get("image_path", ""))
            params.setdefault("detections", state.get("detections", []))
            params.setdefault("domain", domain)
        elif action == "request_retraining":
            verification = state.get("verification") or {}
            hard_case_ids = verification.get("verified_hard_case_ids", [])
            if not verification.get("verified", False) or not hard_case_ids:
                return {
                    "last_action": action,
                    "last_result": {"skipped": True, "reason": "No verified hard cases are available."},
                    "error": None,
                    "step_count": state.get("step_count", 0) + 1,
                }
            if not state.get("allow_retraining", False):
                return {
                    "last_action": action,
                    "last_result": {"skipped": True, "reason": "Retraining is disabled in campaign configuration."},
                    "error": None,
                    "step_count": state.get("step_count", 0) + 1,
                }
            approved = interrupt({
                "type": "human_approval_required",
                "action": "request_retraining",
                "campaign_id": campaign_id,
                "hard_case_ids": hard_case_ids,
                "message": "Approve retraining using these verified hard cases?",
            })
            if approved is not True:
                return {
                    "last_action": action,
                    "last_result": {"approved": False},
                    "status": "paused",
                    "step_count": state.get("step_count", 0) + 1,
                }
            params.update({"campaign_id": campaign_id, "domain": domain, "hard_case_ids": hard_case_ids})
        elif action == "evaluate_model":
            params.setdefault("domain", domain)
        elif action == "inspect_history":
            params.setdefault("campaign_id", campaign_id)

        try:
            result = tools[action].invoke(params)
            if action in {"generate_scenario", "retrieve_scenario"}:
                updates = {"current_scenario": result, "detections": [], "verification": None}
            elif action == "run_perception":
                updates = {"detections": result.get("detections", []), "iteration": state.get("iteration", 0) + 1}
            elif action == "verify_failure":
                updates = {"verification": result}
            else:
                updates = {}
            services.store.record_event(campaign_id, "tool_result", {"action": action, "result": result})
            updates.update({
                "last_action": action,
                "last_result": result,
                "error": None,
                "step_count": state.get("step_count", 0) + 1,
                "status": "running",
            })
            if updates["step_count"] >= state["max_iterations"] * 6 + 8:
                updates["status"] = "max_steps_reached"
                services.store.set_status(campaign_id, "max_steps_reached")
            return updates
        except Exception as exc:
            error_result = {"error": str(exc), "action": action}
            services.store.record_event(campaign_id, "tool_error", error_result)
            return {
                "last_action": action,
                "last_result": error_result,
                "error": str(exc),
                "step_count": state.get("step_count", 0) + 1,
            }

    return observe_node, decide_node, execute_node
