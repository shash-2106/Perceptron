
"""Shared contracts for interchangeable stress-condition selection policies.

The comparison framework depends on these interfaces rather than on any
specific policy implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Protocol, runtime_checkable


PolicyName = Literal["fixed", "random", "adaptive"]
PolicyObjective = Literal["improve_robustness", "discover_failures"]
PolicyStrategy = Literal["exploration", "exploitation", "fixed", "random"]


@dataclass(frozen=True)
class PolicyContext:
    """Common information supplied to every policy at each iteration."""

    campaign_id: str
    iteration: int
    seed: int
    supported_transformations: tuple[str, ...]
    objective: PolicyObjective
    current_severity: float
    history: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    current_iteration_record: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.campaign_id.strip():
            raise ValueError("campaign_id must not be empty")

        if self.iteration < 1:
            raise ValueError("iteration must be >= 1")

        if self.seed < 0:
            raise ValueError("seed must be >= 0")

        if not self.supported_transformations:
            raise ValueError("At least one supported transformation is required")

        if any(not item.strip() for item in self.supported_transformations):
            raise ValueError("Transformation names must not be empty")

        if len(set(self.supported_transformations)) != len(
            self.supported_transformations
        ):
            raise ValueError("Supported transformations must be unique")

        if not 0.1 <= self.current_severity <= 1.0:
            raise ValueError("current_severity must be in [0.1, 1.0]")

    def validate_decision(self, decision: "PolicyDecision") -> None:
        """Ensure a policy's output is valid for this context."""

        if decision.seed != self.seed:
            raise ValueError("Decision seed does not match policy context")

        if decision.iteration != self.iteration:
            raise ValueError("Decision iteration does not match policy context")

        if decision.selected_transformation not in self.supported_transformations:
            raise ValueError(
                "Selected transformation is not in the supported candidate pool"
            )


@dataclass(frozen=True)
class PolicyDecision:
    """Normalized, serializable output produced by any selection policy."""

    policy_name: PolicyName
    selected_transformation: str
    severity: float
    reason: str
    strategy: PolicyStrategy
    seed: int
    iteration: int
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.selected_transformation.strip():
            raise ValueError("selected_transformation must not be empty")

        if not 0.1 <= self.severity <= 1.0:
            raise ValueError("severity must be in [0.1, 1.0]")

        if self.seed < 0:
            raise ValueError("seed must be >= 0")

        if self.iteration < 1:
            raise ValueError("iteration must be >= 1")

        if not self.reason.strip():
            raise ValueError("reason must not be empty")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation of the decision."""

        return asdict(self)


@runtime_checkable
class SelectionPolicy(Protocol):
    """Interface implemented by every stress-condition selection policy."""

    @property
    def name(self) -> PolicyName:
        """Stable identifier for experiment records."""
        ...

    def select(self, context: PolicyContext) -> PolicyDecision:
        """Select exactly one supported transformation."""
        ...
