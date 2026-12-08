
"""Factory for constructing stress-condition selection policies."""

from __future__ import annotations

from src.agent.fixed_policy import FixedSelectionPolicy
from src.agent.random_policy import RandomSelectionPolicy
from src.agent.adaptive_policy import decide_next_condition
from src.agent.policy_interface import (
    PolicyContext,
    PolicyDecision,
    PolicyName,
    SelectionPolicy,
)


class AdaptiveSelectionPolicy:
    """Adapter exposing the existing adaptive algorithm through SelectionPolicy."""

    @property
    def name(self) -> str:
        return "adaptive"

    def select(self, context: PolicyContext) -> PolicyDecision:
        adaptive_decision = decide_next_condition(
            campaign_id=context.campaign_id,
            objective=context.objective,
            next_iteration=context.iteration,
            seed=context.seed,
            current_severity=context.current_severity,
            supported_transformations=list(
                context.supported_transformations
            ),
            history=[dict(record) for record in context.history],
            current_iteration_record=dict(context.current_iteration_record),
        )

        decision = PolicyDecision(
            policy_name="adaptive",
            selected_transformation=(
                adaptive_decision.selected_transformations[0]
            ),
            severity=adaptive_decision.severity,
            reason=adaptive_decision.reason,
            strategy=adaptive_decision.strategy,
            seed=adaptive_decision.seed,
            iteration=adaptive_decision.iteration,
            evidence={
                "adaptive_evidence": adaptive_decision.evidence,
                "candidate_evidence": adaptive_decision.candidate_evidence,
                "previous_metrics": adaptive_decision.previous_metrics,
                "previous_failure_patterns": (
                    adaptive_decision.previous_failure_patterns
                ),
                "evidence_sufficiency": (
                    adaptive_decision.evidence_sufficiency
                ),
                "confidence": adaptive_decision.confidence,
                "tie_break_key": adaptive_decision.tie_break_key,
                #"created_at": adaptive_decision.created_at,
            },
        )

        context.validate_decision(decision)
        return decision


def create_policy(policy_name: PolicyName) -> SelectionPolicy:
    """Construct a selection policy by its registered name.

    Args:
        policy_name: One of 'fixed', 'random', or 'adaptive'.

    Returns:
        An instance implementing the SelectionPolicy interface.

    Raises:
        ValueError: If the requested policy is not yet registered.
    """

    policy_registry: dict[str, type] = {
        "fixed": FixedSelectionPolicy,
        "random": RandomSelectionPolicy,
        "adaptive": AdaptiveSelectionPolicy,
    }

    policy_class = policy_registry.get(policy_name)

    if policy_class is None:
        raise ValueError(
            f"Policy '{policy_name}' is not currently registered. "
            f"Available policies: {', '.join(sorted(policy_registry))}"
        )

    policy = policy_class()

    if not isinstance(policy, SelectionPolicy):
        raise TypeError(
            f"Policy '{policy_name}' does not implement SelectionPolicy"
        )

    return policy
