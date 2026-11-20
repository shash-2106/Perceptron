"""Validated campaign configuration (what the dashboard's Campaign Configuration page produces)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.physical_state.core.config import PerceptronConfig
from src.physical_state.core.exceptions import ConfigurationError
from src.physical_state.simulation.sampler import Cell, ScenarioSampler

OBJECTIVES = {
    "improve_robustness": "Find state-vs-observation failures, then retrain on them (closed loop)",
    "discover_failures": "Only search for failures and report them (no retraining)",
}


class CampaignConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    campaign_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,80}$")
    description: str = ""
    environments: list[str] = Field(min_length=1)
    objective: Literal["improve_robustness", "discover_failures"] = "improve_robustness"
    testing_mode: Literal["adaptive", "random"] = "adaptive"
    max_iterations: int = Field(3, ge=1, le=30, description="Testing iterations per round")
    scenarios_per_iteration: int = Field(48, ge=4, le=512)
    cells_per_iteration: int = Field(6, ge=1, le=32)
    conditions: list[str] | None = None
    physical_states: list[str] | None = Field(None, description="Subset of none/linear/area/material_loss/deformation")
    severity_min: float = Field(0.0, ge=0.0, le=1.0)
    severity_max: float = Field(1.0, ge=0.0, le=1.0)
    model_version: str | None = None
    retraining_rounds: int = Field(1, ge=0, le=5)
    min_hard_cases: int = Field(8, ge=1)
    retrain_epochs: int | None = Field(None, ge=1, le=50)
    approval_mode: Literal["human", "automatic_experiment"] = "human"
    promote_on_pass: bool = True
    stop_failure_rate: float = Field(0.0, ge=0.0, le=1.0, description="Stop a round early below this failure rate")
    seed: int = Field(0, ge=0, le=2**32 - 1)

    @model_validator(mode="after")
    def _consistent(self) -> "CampaignConfig":
        if self.severity_min >= self.severity_max:
            raise ValueError("severity_min must be below severity_max")
        if self.objective == "discover_failures" and self.retraining_rounds:
            raise ValueError("discover_failures campaigns do not retrain; set retraining_rounds to 0")
        if self.objective == "improve_robustness" and self.retraining_rounds == 0:
            raise ValueError("improve_robustness needs at least one retraining round")
        if len(set(self.environments)) != len(self.environments):
            raise ValueError("environments must be unique")
        return self

    def cells(self, config: PerceptronConfig) -> list[Cell]:
        return ScenarioSampler(config).cells(self.environments, conditions=self.conditions,
                                             defect_types=self.physical_states,
                                             severity_range=(self.severity_min, self.severity_max))

    def validate_against(self, config: PerceptronConfig) -> list[str]:
        """Semantic checks that need the system configuration; returns human-readable errors."""
        errors = []
        unknown = [e for e in self.environments if e not in config.scenarios.environments]
        if unknown:
            errors.append(f"Unknown environment(s): {unknown}")
            return errors
        all_conditions = {c for e in self.environments for c in config.environment(e).observation_conditions}
        if self.conditions:
            missing = sorted(set(self.conditions) - all_conditions)
            if missing:
                errors.append(f"Condition(s) {missing} do not exist in {self.environments}")
        valid_states = {"none"} | {d.value for e in self.environments for d in config.environment(e).defect_types}
        if self.physical_states:
            invalid = sorted(set(self.physical_states) - valid_states)
            if invalid:
                errors.append(f"Physical state(s) {invalid} are not valid; choose from {sorted(valid_states)}")
        if not errors and not self.cells(config):
            errors.append("The selected environments/conditions/states/severity range leave no cells to test")
        if self.cells_per_iteration > self.scenarios_per_iteration:
            errors.append("cells_per_iteration cannot exceed scenarios_per_iteration")
        return errors

    def require_valid(self, config: PerceptronConfig) -> None:
        errors = self.validate_against(config)
        if errors:
            raise ConfigurationError("; ".join(errors))
