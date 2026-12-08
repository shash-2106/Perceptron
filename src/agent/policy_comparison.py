
"""Selection-only comparison runner for stress-condition policies.

Runs fixed, random, and adaptive policies under a shared iteration budget.
Each policy maintains an independent history and severity state.

Important:
    This is a synthetic orchestration harness. It records policy selections
    as synthetic scenarios so that the adaptive policy can track which
    transformations have already been selected.

    It does NOT execute transformations, model inference, adjudication,
    hard-case persistence, or retraining. Results must not be interpreted
    as evidence of model-performance improvement.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

from src.agent.policy_factory import create_policy
from src.agent.policy_interface import (
    PolicyContext,
    PolicyName,
    PolicyObjective,
)


DEFAULT_POLICIES: tuple[PolicyName, ...] = (
    "fixed",
    "random",
    "adaptive",
)


@dataclass(frozen=True)
class PolicyComparisonConfig:
    """Configuration shared by all policy arms."""

    campaign_id: str
    seed: int
    objective: PolicyObjective
    supported_transformations: tuple[str, ...]
    iterations: int
    initial_severity: float = 0.5
    policy_names: tuple[PolicyName, ...] = DEFAULT_POLICIES

    def __post_init__(self) -> None:
        if not self.campaign_id.strip():
            raise ValueError("campaign_id must not be empty")

        if self.seed < 0:
            raise ValueError("seed must be >= 0")

        if self.iterations < 1:
            raise ValueError("iterations must be >= 1")

        if not 0.1 <= self.initial_severity <= 1.0:
            raise ValueError("initial_severity must be in [0.1, 1.0]")

        if not self.supported_transformations:
            raise ValueError(
                "At least one supported transformation is required"
            )

        if any(
            not transformation.strip()
            for transformation in self.supported_transformations
        ):
            raise ValueError(
                "Transformation names must not be empty"
            )

        if len(set(self.supported_transformations)) != len(
            self.supported_transformations
        ):
            raise ValueError(
                "Supported transformations must be unique"
            )

        if not self.policy_names:
            raise ValueError("At least one policy must be configured")

        if len(set(self.policy_names)) != len(self.policy_names):
            raise ValueError("Policy names must be unique")

        allowed_policies = {"fixed", "random", "adaptive"}
        invalid_policies = set(self.policy_names) - allowed_policies

        if invalid_policies:
            raise ValueError(
                f"Unsupported policies: {sorted(invalid_policies)}"
            )


class PolicyComparisonRunner:
    """Run interchangeable selection policies under equal budgets."""

    def __init__(self, config: PolicyComparisonConfig) -> None:
        self.config = config

    def run(self) -> dict[str, Any]:
        """Execute all configured policy arms and return their traces."""

        results: dict[str, Any] = {
            "schema_version": "1.0",
            "experiment_type": "selection_only_synthetic",
            "description": (
                "Synthetic policy-selection comparison. "
                "No model inference or performance evaluation is performed."
            ),
            "config": self._serialize_config(),
            "arms": {},
        }

        for policy_name in self.config.policy_names:
            results["arms"][policy_name] = self._run_policy_arm(
                policy_name
            )

        return results

    def _run_policy_arm(
        self,
        policy_name: PolicyName,
    ) -> dict[str, Any]:
        """Run one policy with an isolated history and severity state."""

        policy = create_policy(policy_name)

        history: list[dict[str, Any]] = []
        decisions: list[dict[str, Any]] = []
        current_severity = self.config.initial_severity

        for iteration in range(1, self.config.iterations + 1):
            # The adaptive policy normally receives evidence from a
            # completed iteration. This selection-only harness has no
            # execution results, so the current record is intentionally
            # empty. Previous selections are available through history.
            current_iteration_record: dict[str, Any] = {
                "iteration": iteration - 1,
                "scenarios": [],
                "failure_analysis": [],
            }

            context = PolicyContext(
                campaign_id=self.config.campaign_id,
                iteration=iteration,
                seed=self.config.seed,
                supported_transformations=(
                    self.config.supported_transformations
                ),
                objective=self.config.objective,
                current_severity=current_severity,
                history=tuple(history),
                current_iteration_record=current_iteration_record,
            )

            decision = policy.select(context)
            context.validate_decision(decision)

            decision_record = decision.to_dict()
            decisions.append(decision_record)

            # Record the selection as a synthetic scenario. This allows
            # the adaptive policy to distinguish previously selected
            # transformations from untested ones in later iterations.
            synthetic_iteration_record = {
                "iteration": iteration,
                "scenarios": [
                    {
                        "transformation": decision.selected_transformation,
                        "severity": decision.severity,
                    }
                ],
                "failure_analysis": [],
                "policy_selection": decision_record,
                "execution_status": "not_executed",
            }

            history.append(synthetic_iteration_record)
            current_severity = decision.severity

        selection_counts = Counter(
            decision["selected_transformation"]
            for decision in decisions
        )

        return {
            "policy_name": policy_name,
            "campaign_id": self.config.campaign_id,
            "seed": self.config.seed,
            "iteration_budget": self.config.iterations,
            "decisions": decisions,
            "selection_counts": {
                transformation: selection_counts.get(
                    transformation, 0
                )
                for transformation in self.config.supported_transformations
            },
            "final_severity": current_severity,
            "history": history,
        }

    def _serialize_config(self) -> dict[str, Any]:
        """Convert configuration into a JSON-compatible dictionary."""

        config = asdict(self.config)
        config["supported_transformations"] = list(
            self.config.supported_transformations
        )
        config["policy_names"] = list(self.config.policy_names)
        return config

    def save_results(
        self,
        results: Mapping[str, Any],
        output_path: str | Path,
    ) -> Path:
        """Save results as JSON using an atomic file replacement."""

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = destination.with_name(
            f"{destination.name}.tmp"
        )

        try:
            temporary_path.write_text(
                json.dumps(results, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            temporary_path.replace(destination)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return destination

    def run_and_save(
        self,
        output_path: str | Path,
    ) -> dict[str, Any]:
        """Run the comparison and persist its results."""

        results = self.run()
        self.save_results(results, output_path)
        return results
