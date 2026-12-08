
"""Deterministic round-robin stress-condition selection policy."""

from __future__ import annotations

from collections.abc import Sequence

from src.agent.policy_interface import PolicyContext, PolicyDecision


class FixedSelectionPolicy:
    """Select stress transformations using a deterministic round-robin schedule.

    The schedule order must remain frozen throughout an experiment campaign.
    If no explicit schedule is supplied, the order in
    context.supported_transformations is used.
    """

    def __init__(self, schedule: Sequence[str] | None = None) -> None:
        if schedule is not None:
            normalized_schedule = tuple(schedule)

            if not normalized_schedule:
                raise ValueError("Fixed policy schedule must not be empty")

            if any(not item.strip() for item in normalized_schedule):
                raise ValueError("Schedule entries must not be empty")

            if len(set(normalized_schedule)) != len(normalized_schedule):
                raise ValueError("Schedule entries must be unique")

            self._schedule: tuple[str, ...] | None = normalized_schedule
        else:
            self._schedule = None

    @property
    def name(self) -> str:
        return "fixed"

    def select(self, context: PolicyContext) -> PolicyDecision:
        """Select the next transformation in the fixed schedule."""

        schedule = self._schedule or context.supported_transformations

        unsupported = set(schedule) - set(context.supported_transformations)
        if unsupported:
            raise ValueError(
                "Fixed schedule contains unsupported transformations: "
                f"{sorted(unsupported)}"
            )

        schedule_index = (context.iteration - 1) % len(schedule)
        selected = schedule[schedule_index]

        decision = PolicyDecision(
            policy_name="fixed",
            selected_transformation=selected,
            severity=context.current_severity,
            reason=(
                f"Round-robin selection at schedule position "
                f"{schedule_index + 1} of {len(schedule)}"
            ),
            strategy="fixed",
            seed=context.seed,
            iteration=context.iteration,
            evidence={
                "schedule": list(schedule),
                "schedule_index": schedule_index,
                "schedule_length": len(schedule),
                "selection_method": "round_robin",
            },
        )

        context.validate_decision(decision)
        return decision
