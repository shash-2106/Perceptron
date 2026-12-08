"""Serializable state contract for the shared domain-agnostic campaign graph."""
from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AgentCampaignConfig(BaseModel):
    """Shared campaign options; domain-specific settings live in domain_options."""

    model_config = ConfigDict(extra="forbid")

    campaign_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    domain: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    objective: Literal["improve_robustness", "discover_failures"] = "improve_robustness"
    selection_policy: Literal["fixed", "random", "adaptive"] = "adaptive"
    max_iterations: int = Field(default=1, ge=1)
    dataset_config: str
    dataset_split: str = "val"
    transformations: list[str]
    images_per_iteration: int = Field(default=1, ge=1)
    seed: int = Field(default=42, ge=0, le=4_294_967_295)
    output_dir: str = "artifacts/agent_campaigns"
    severity: float = Field(default=0.5, ge=0.1, le=1.0)
    checkpoint_path: str | None = None
    baseline_benchmark: str | None = None
    candidate_benchmark: str | None = None
    domain_options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_shared_values(self) -> "AgentCampaignConfig":
        if not self.transformations:
            raise ValueError("At least one transformation must be selected")
        if len(set(self.transformations)) != len(self.transformations):
            raise ValueError("Transformations must not contain duplicates")
        if not self.dataset_split or self.dataset_split.strip() != self.dataset_split:
            raise ValueError("dataset_split must be a non-empty dataset configuration key")
        return self

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "AgentCampaignConfig":
        return cls.model_validate(values)


class AgentCampaignState(TypedDict, total=False):
    """Graph state contains JSON-safe values and artifact references, never images/models."""

    config: dict[str, Any]
    campaign_id: str
    domain: str
    objective: str
    selection_policy: str
    max_iterations: int
    iteration: int
    status: str
    adapter_name: str
    campaign_dir: str
    active_transformations: list[str]
    active_severity: float

    # Policy selection state
    policy_decision: dict[str, Any]
    policy_decisions: list[dict[str, Any]]

    # Backward-compatible adaptive state
    adaptive_decision: dict[str, Any]
    adaptive_decisions: list[dict[str, Any]]
    dataset_info: dict[str, Any]
    scenarios: list[dict[str, Any]]
    generation_failures: list[dict[str, Any]]
    detections: list[dict[str, Any]]
    failure_analysis: list[dict[str, Any]]
    adjudications: list[dict[str, Any]]
    hard_case_results: list[dict[str, Any]]
    evaluation_result: dict[str, Any]
    regression_result: dict[str, Any]
    iteration_summary: dict[str, Any]
    stage_status: dict[str, str]
    errors: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    history: list[dict[str, Any]]
    final_report: dict[str, Any]
