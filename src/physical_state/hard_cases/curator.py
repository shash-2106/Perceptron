"""Curate mined hard cases into a proposed retraining batch, and record human review.

Leakage protection
------------------
1. Hard cases are rendered from agent seeds (split ``loop``), never from the
   fixed dataset seeds; in addition every case's sample ID *and* pixel hash is
   checked against all fixed splits (train/val/val_hard/test_*) before it can
   enter a batch.
2. Duplicates are impossible (``hard_cases.content_sha256`` is UNIQUE).
3. The hard-case train/validation split is made by *scenario family*
   (scenario_id = same query, different seeds), so near-identical variants never
   straddle the split.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from src.physical_state.core.config import PerceptronConfig
from src.physical_state.core.exceptions import LeakageError, PerceptronError
from src.physical_state.core.schemas import utc_now
from src.physical_state.core.seeding import derive_seed
from src.physical_state.storage.database import PerceptronDatabase
from src.physical_state.training.dataset import DATASET_SPLITS, split_path


def fixed_split_identities(config: PerceptronConfig) -> tuple[set[str], set[str]]:
    ids, contents = set(), set()
    for environment in config.enabled_environments:
        for split in DATASET_SPLITS:
            path = split_path(config, environment, split)
            if path.is_file():
                with np.load(path, allow_pickle=False) as data:
                    ids.update(data["sample_ids"].tolist())
                    contents.update(data["content_sha256"].tolist())
    return ids, contents


def family_split(cases: list[dict[str, Any]], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Assign whole scenario families to train or validation, deterministically."""
    families = sorted({case["scenario_id"] for case in cases})
    val_families = {f for f in families if (derive_seed(seed, "family", f) % 1000) / 1000 < val_fraction}
    if len(families) > 1 and not val_families and val_fraction > 0:
        val_families = {families[derive_seed(seed, "family-fallback") % len(families)]}
    if val_families == set(families) and len(families) > 1:
        val_families.discard(sorted(val_families)[0])
    train = [c["case_id"] for c in cases if c["scenario_id"] not in val_families]
    val = [c["case_id"] for c in cases if c["scenario_id"] in val_families]
    return train, val


def propose_batch(config: PerceptronConfig, database: PerceptronDatabase, *, run_id: str, campaign_id: str,
                  parent_version: str, seed: int, exclude_case_ids: set[str] | None = None,
                  approval_mode: str = "human") -> dict[str, Any]:
    exclude = exclude_case_ids or set()
    cases = [c for c in database.list_hard_cases(campaign_id=campaign_id)
             if c["label_status"] != "human_rejected" and c["case_id"] not in exclude]
    if not cases:
        raise PerceptronError("No eligible hard cases to propose for retraining")
    fixed_ids, fixed_contents = fixed_split_identities(config)
    leaked = [c["case_id"] for c in cases if c["sample_id"] in fixed_ids or c["content_sha256"] in fixed_contents]
    if leaked:
        raise LeakageError(f"{len(leaked)} hard case(s) collide with fixed dataset splits: {leaked[:5]}")
    train_ids, val_ids = family_split(cases, config.retraining.hard_case_val_fraction, seed)
    manifest = {
        "run_id": run_id, "campaign_id": campaign_id, "parent_version": parent_version,
        "case_ids": [c["case_id"] for c in cases], "train_case_ids": train_ids, "val_case_ids": val_ids,
        "counts": {
            "total": len(cases), "train": len(train_ids), "val": len(val_ids),
            "families": len({c["scenario_id"] for c in cases}),
            "by_category": dict(Counter(c["failure_category"] for c in cases)),
            "by_environment": dict(Counter(c["environment"] for c in cases)),
        },
        "leakage_check": {"status": "passed", "checked_against_samples": len(fixed_ids)},
        "replay_fraction": config.training.replay_fraction,
        "approval_mode": approval_mode,
        "created_at": utc_now(),
    }
    database.create_training_run(run_id, parent_version=parent_version, manifest=manifest,
                                 config={"retraining": config.retraining.model_dump(),
                                         "training": config.training.model_dump()})
    database.record_event("retraining_proposed", {"run_id": run_id, "counts": manifest["counts"]},
                          campaign_id=campaign_id)
    return manifest


def review_training_run(database: PerceptronDatabase, run_id: str, *, approved: bool, reviewer: str, note: str = "",
                        rejected_case_ids: list[str] | None = None, mode: str = "human") -> dict[str, Any]:
    """Record the approval decision. Approving marks the batch's remaining cases human-approved."""
    run = database.get_training_run(run_id)
    if run is None:
        raise PerceptronError(f"Unknown training run {run_id!r}")
    if run["status"] != "proposed":
        raise PerceptronError(f"Training run {run_id} is already {run['status']}")
    if mode == "human" and not reviewer.strip():
        raise PerceptronError("A reviewer name is required")
    rejected = list(rejected_case_ids or [])
    if rejected:
        database.review_hard_cases(rejected, status="human_rejected", reviewer=reviewer, note=note or "rejected")
    remaining = [c for c in run["manifest"]["case_ids"] if c not in set(rejected)]
    if approved and mode == "human":
        database.review_hard_cases(remaining, status="human_approved", reviewer=reviewer, note=note)
    approval = {"approved": approved, "reviewer": reviewer, "note": note, "mode": mode,
                "rejected_case_ids": rejected, "approved_case_count": len(remaining) if approved else 0,
                "reviewed_at": utc_now()}
    if approved and not remaining:
        approved = False
        approval["note"] = (note + " | all cases rejected").strip(" |")
    database.update_training_run(run_id, status="approved" if approved else "rejected", approval=approval)
    database.record_event("retraining_reviewed", {"run_id": run_id, **approval},
                          campaign_id=run["manifest"].get("campaign_id"))
    return approval
