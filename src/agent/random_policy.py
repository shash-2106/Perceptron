
"""Reproducible random stress-condition selection policy."""

from __future__ import annotations

import hashlib
import random

from src.agent.policy_interface import PolicyContext, PolicyDecision


class RandomSelectionPolicy:
    """Select stress transformations randomly but reproducibly.

    Each decision uses a deterministic seed derived from the campaign seed,
    campaign ID, and iteration. This avoids stateful RNG behaviour and makes
    individual decisions independently reproducible.
    """

    @property
    def name(self) -> str:
        return "random"

    @staticmethod
    def _derive_iteration_seed(context: PolicyContext) -> int:
        """Derive a stable random seed for a specific campaign iteration."""

        seed_material = (
            f"{context.seed}:{context.campaign_id}:{context.iteration}"
        ).encode("utf-8")

        digest = hashlib.sha256(seed_material).digest()

        # Use the first 8 bytes as a deterministic unsigned integer.
        return int.from_bytes(digest[:8], byteorder="big", signed=False)

    def select(self, context: PolicyContext) -> PolicyDecision:
        """Randomly select one supported transformation."""

        effective_seed = self._derive_iteration_seed(context)
        rng = random.Random(effective_seed)

        selected = rng.choice(context.supported_transformations)

        decision = PolicyDecision(
            policy_name="random",
            selected_transformation=selected,
            severity=context.current_severity,
            reason=(
                "Random selection using a deterministic "
                "campaign-and-iteration seed"
            ),
            strategy="random",
            seed=context.seed,
            iteration=context.iteration,
            evidence={
                "selection_method": "seeded_random",
                "effective_seed": effective_seed,
                "candidate_count": len(context.supported_transformations),
                "candidates": list(context.supported_transformations),
            },
        )

        context.validate_decision(decision)
        return decision
