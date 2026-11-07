"""Stable contracts for teammate-owned verification and training modules.

Implement these callables in the teammate modules and inject them into
AgentServices. Do not put VLM judging, hard-case policy or training internals here.
"""
from __future__ import annotations

from typing import Any, Protocol


class VerificationAdapter(Protocol):
    def __call__(self, *, scenario: dict[str, Any], detections: list[dict[str, Any]], domain: str) -> dict[str, Any]: ...


class RetrainingAdapter(Protocol):
    def __call__(self, *, campaign_id: str, domain: str, hard_case_ids: list[str]) -> dict[str, Any]: ...


class EvaluationAdapter(Protocol):
    def __call__(self, *, domain: str, model_version: str | None = None) -> dict[str, Any]: ...


class IntegrationNotConfigured(RuntimeError):
    pass
