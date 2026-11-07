"""Typed state shared by all nodes in the LangGraph campaign."""
from __future__ import annotations

from typing import Any, Literal, TypedDict
from pydantic import BaseModel, Field


Action = Literal[
    "generate_scenario", "retrieve_scenario", "run_perception", "verify_failure",
    "request_retraining", "evaluate_model", "inspect_history", "stop"
]


class AgentDecision(BaseModel):
    action: Action = Field(description="Exactly one permitted next action")
    reason: str = Field(description="Evidence-based explanation for choosing this action")
    params: dict[str, Any] = Field(default_factory=dict, description="Arguments for the selected action")


class CampaignState(TypedDict, total=False):
    campaign_id: str
    domain: str
    objective: str
    max_iterations: int
    iteration: int
    step_count: int
    current_scenario: dict[str, Any] | None
    detections: list[dict[str, Any]]
    verification: dict[str, Any] | None
    decision: dict[str, Any]
    last_action: str | None
    last_result: dict[str, Any] | None
    history: list[dict[str, Any]]
    status: str
    error: str | None
    approval_granted: bool
    allow_retraining: bool
