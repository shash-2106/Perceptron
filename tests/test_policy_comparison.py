
"""Tests for interchangeable stress-condition selection policies."""

import pytest

from src.agent.fixed_policy import FixedSelectionPolicy
from src.agent.policy_factory import create_policy
from src.agent.policy_interface import (
    PolicyContext,
    PolicyDecision,
    SelectionPolicy,
)
from src.agent.random_policy import RandomSelectionPolicy


@pytest.fixture
def context():
    return PolicyContext(
        campaign_id="test-campaign",
        iteration=1,
        seed=42,
        supported_transformations=("brightness", "blur", "noise"),
        objective="discover_failures",
        current_severity=0.5,
    )


@pytest.mark.parametrize(
    "policy_name",
    ["fixed", "random", "adaptive"],
)
def test_factory_returns_selection_policy(policy_name):
    policy = create_policy(policy_name)

    assert isinstance(policy, SelectionPolicy)
    assert policy.name == policy_name


@pytest.mark.parametrize(
    "policy_name",
    ["fixed", "random", "adaptive"],
)
def test_policy_returns_valid_decision(policy_name, context):
    decision = create_policy(policy_name).select(context)

    assert isinstance(decision, PolicyDecision)
    assert decision.policy_name == policy_name
    assert decision.selected_transformation in (
        context.supported_transformations
    )
    assert decision.seed == context.seed
    assert decision.iteration == context.iteration
    assert 0.1 <= decision.severity <= 1.0
    assert decision.reason


def test_fixed_policy_uses_round_robin(context):
    policy = FixedSelectionPolicy()

    selections = []

    for iteration in range(1, 7):
        current_context = PolicyContext(
            campaign_id=context.campaign_id,
            iteration=iteration,
            seed=context.seed,
            supported_transformations=context.supported_transformations,
            objective=context.objective,
            current_severity=context.current_severity,
        )

        selections.append(
            policy.select(current_context).selected_transformation
        )

    assert selections == [
        "brightness",
        "blur",
        "noise",
        "brightness",
        "blur",
        "noise",
    ]


def test_random_policy_is_reproducible(context):
    policy = RandomSelectionPolicy()

    first = policy.select(context)
    second = policy.select(context)

    assert first == second


def test_random_policy_changes_with_iteration(context):
    policy = RandomSelectionPolicy()

    first = policy.select(context)

    next_context = PolicyContext(
        campaign_id=context.campaign_id,
        iteration=2,
        seed=context.seed,
        supported_transformations=context.supported_transformations,
        objective=context.objective,
        current_severity=context.current_severity,
    )

    second = policy.select(next_context)

    assert (
        first.evidence["effective_seed"]
        != second.evidence["effective_seed"]
    )


def test_adaptive_policy_is_reproducible(context):
    policy = create_policy("adaptive")

    first = policy.select(context)
    second = policy.select(context)

    assert first.selected_transformation == second.selected_transformation
    assert first.severity == second.severity
    assert first.reason == second.reason
    assert first.strategy == second.strategy
    assert first.evidence == second.evidence


def test_factory_rejects_unknown_policy():
    with pytest.raises(ValueError, match="not currently registered"):
        create_policy("unknown")


def test_context_rejects_invalid_severity():
    with pytest.raises(ValueError, match="current_severity"):
        PolicyContext(
            campaign_id="test",
            iteration=1,
            seed=42,
            supported_transformations=("brightness",),
            objective="discover_failures",
            current_severity=1.5,
        )


def test_fixed_policy_rejects_unsupported_schedule():
    policy = FixedSelectionPolicy(
        schedule=("brightness", "rotation")
    )

    context = PolicyContext(
        campaign_id="test",
        iteration=1,
        seed=42,
        supported_transformations=("brightness", "blur"),
        objective="discover_failures",
        current_severity=0.5,
    )

    with pytest.raises(ValueError, match="unsupported transformations"):
        policy.select(context)
