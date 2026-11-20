"""Mine hard cases from analysed predictions and persist them.

Before a failure is accepted, the scenario is re-rendered from its stored spec
and must hash to the same pixels (simulator determinism check). The label then
gets status ``auto_verified_simulator``, which is trustworthy by construction
but still *not* human-approved: retraining requires a separate human approval
of the batch.
"""
from __future__ import annotations

from typing import Any

from src.physical_state.core.config import PerceptronConfig
from src.physical_state.core.logging_setup import get_logger
from src.physical_state.simulation.registry import create_simulator
from src.physical_state.storage.database import PerceptronDatabase

LOGGER = get_logger("miner")


def select_failures(analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every sample with at least one failure category is a candidate hard case."""
    return [analysis for analysis in analyses if analysis["categories"]]


def verify_determinism(config: PerceptronConfig, database: PerceptronDatabase, candidates: list[dict[str, Any]]
                       ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    simulators: dict = {}
    verified, rejected = [], []
    for candidate in candidates:
        record = database.get_sample(candidate["sample_id"])
        if record is None:
            rejected.append({**candidate, "rejection": "sample not registered"})
            continue
        if record.environment not in simulators:
            simulators[record.environment] = create_simulator(config, record.environment)
        rerendered = simulators[record.environment].render(record.spec)
        if rerendered.content_sha256 != record.content_sha256:
            rejected.append({**candidate, "rejection": "re-render produced different pixels"})
            LOGGER.warning("Determinism check failed for %s", candidate["sample_id"])
            continue
        verified.append({**candidate, "content_sha256": record.content_sha256, "scenario_id": record.scenario_id})
    return verified, rejected


def persist_hard_cases(database: PerceptronDatabase, verified: list[dict[str, Any]], *, campaign_id: str,
                       iteration: int, model_version: str, cell_by_sample: dict[str, str]) -> dict[str, Any]:
    inserted, duplicates = [], []
    for case in verified:
        case_id, is_new = database.insert_hard_case(
            case_id=f"hc-{case['content_sha256'][:16]}", sample_id=case["sample_id"],
            content_sha256=case["content_sha256"], model_version=model_version, failure_category=case["primary"],
            campaign_id=campaign_id, iteration=iteration,
            details={"categories": case["categories"], "ground_truth": case["ground_truth"],
                     "prediction": case["prediction"], "environment": case["environment"],
                     "conditions": case["conditions"], "cell": cell_by_sample.get(case["sample_id"]),
                     "verification": "re-rendered from spec; SHA-256 identical"},
        )
        (inserted if is_new else duplicates).append(case_id)
    return {"inserted": inserted, "duplicates": duplicates}
