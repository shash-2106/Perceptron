"""Run fixed, random, and adaptive policies under a matched discovery budget.

Each policy arm executes through the same shared campaign graph. The comparison
records the eligible source-image pool, selected stress scenarios, and budget
validation so that the three runs can be audited independently.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from src.agent.adapters import DomainAdapter
from src.agent.orchestration import (
    build_perception_campaign_graph,
    make_initial_state,
)
from src.agent.orchestration_state import AgentCampaignConfig


POLICY_ARMS = ("fixed", "random", "adaptive")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically so an interrupted write cannot corrupt an artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            dir=path.parent,
            delete=False,
        ) as file:
            temporary_path = file.name
            json.dump(payload, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)

    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _eligible_pool_manifest(split_path: str | Path) -> dict[str, Any]:
    """Fingerprint the eligible image pool using relative paths and file content."""
    root = Path(split_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset split directory does not exist: {root}")

    images = []
    for image_path in sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ):
        images.append({
            "relative_path": image_path.relative_to(root).as_posix(),
            "sha256": _sha256_file(image_path),
            "size_bytes": image_path.stat().st_size,
        })

    if not images:
        raise FileNotFoundError(f"No eligible source images found in: {root}")

    canonical = json.dumps(images, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "split_path": str(root),
        "image_count": len(images),
        "fingerprint": hashlib.sha256(canonical).hexdigest(),
        "images": images,
    }


def _selected_case_manifest(
    policy_name: str,
    campaign_id: str,
    history: list[dict[str, Any]],
    eligible_pool_fingerprint: str,
) -> dict[str, Any]:
    """Flatten iteration history into an auditable list of generated scenarios."""
    cases: list[dict[str, Any]] = []

    for iteration_record in history:
        iteration = iteration_record.get("iteration")
        for scenario in iteration_record.get("scenarios", []):
            cases.append({
                "iteration": iteration,
                "scenario_id": scenario.get("scenario_id", scenario.get("id")),
                "source_image": scenario.get("source_image"),
                "generated_image": scenario.get("generated_image"),
                "transformation": scenario.get("transformation"),
                "severity": scenario.get("severity"),
                "source_label": scenario.get("source_label"),
                "annotation_status": scenario.get("annotation_status"),
            })

    return {
        "manifest_type": "selected_stress_scenarios",
        "schema_version": "1.0",
        "policy_name": policy_name,
        "campaign_id": campaign_id,
        "eligible_pool_fingerprint": eligible_pool_fingerprint,
        "case_count": len(cases),
        "cases": cases,
    }


def _requested_scenario_budget(config: AgentCampaignConfig) -> int:
    """Budget = all initial transforms once, then one selected transform per iteration."""
    initial_iteration_scenarios = len(config.transformations)
    adaptive_iterations = max(0, config.max_iterations - 1)
    return (
        initial_iteration_scenarios + adaptive_iterations
    ) * config.images_per_iteration


def run_policy_orchestration_comparison(
    config: AgentCampaignConfig | dict[str, Any],
    adapters: Mapping[str, DomainAdapter],
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute all three policy arms and validate their matched discovery budget.

    The arms share the same campaign configuration, seed, source pool, graph,
    and generation budget. Only campaign ID and selection policy differ.
    """
    base_config = AgentCampaignConfig.model_validate(config)
    if base_config.domain not in adapters:
        raise KeyError(
            f"No adapter registered for domain {base_config.domain!r}; "
            f"available adapters: {sorted(adapters)}"
        )

    adapter = adapters[base_config.domain]
    dataset_info = adapter.get_dataset_info(base_config)
    split_path = dataset_info["split_path"]

    initial_pool = _eligible_pool_manifest(split_path)
    graph = build_perception_campaign_graph(adapters)

    shared_config = base_config.model_dump(mode="json")
    shared_config.pop("campaign_id")
    shared_config.pop("selection_policy")

    requested_budget = _requested_scenario_budget(base_config)
    shared_budget = {
        "seed": base_config.seed,
        "max_iterations": base_config.max_iterations,
        "images_per_iteration": base_config.images_per_iteration,
        "initial_transformations": list(base_config.transformations),
        "scenario_count": requested_budget,
        "budget_definition": (
            "all configured transformations in iteration 1, then one "
            "policy-selected transformation in each remaining iteration"
        ),
    }

    results: dict[str, Any] = {
        "schema_version": "1.0",
        "comparison_type": "matched_discovery_budget_policy_comparison",
        "base_campaign_id": base_config.campaign_id,
        "status": "pending",
        "shared_config": shared_config,
        "shared_budget": shared_budget,
        "requested_scenario_budget_per_arm": requested_budget,
        "eligible_pool": initial_pool,
        "arms": {},
        "validation": {},
    }

    arm_pool_fingerprints: dict[str, str] = {}
    scenario_counts: dict[str, int] = {}
    arm_statuses: dict[str, bool] = {}

    for policy_name in POLICY_ARMS:
        # Recompute before each arm to detect changes to the source pool between runs.
        arm_pool = _eligible_pool_manifest(split_path)
        arm_pool_fingerprints[policy_name] = arm_pool["fingerprint"]

        arm_config = base_config.model_copy(
            update={
                "campaign_id": f"{base_config.campaign_id}-{policy_name}",
                "selection_policy": policy_name,
            }
        )

        result = graph.invoke(make_initial_state(arm_config))
        history = result.get("history", [])
        report = result.get("final_report", {})
        actual_scenario_count = sum(
            len(iteration_record.get("scenarios", []))
            for iteration_record in history
        )

        arm_campaign_dir = (
            Path(arm_config.output_dir).expanduser().resolve()
            / arm_config.campaign_id
        )
        manifest_path = arm_campaign_dir / "metadata" / "selected_case_manifest.json"
        manifest = _selected_case_manifest(
            policy_name,
            arm_config.campaign_id,
            history,
            arm_pool["fingerprint"],
        )
        _atomic_write_json(manifest_path, manifest)

        arm_status = result.get("status", "unknown")
        arm_statuses[policy_name] = arm_status == "completed"
        scenario_counts[policy_name] = actual_scenario_count

        results["arms"][policy_name] = {
            "campaign_id": arm_config.campaign_id,
            "selection_policy": policy_name,
            "status": arm_status,
            "seed": arm_config.seed,
            "budget": dict(shared_budget),
            "iterations_completed": len(history),
            "actual_scenario_count": actual_scenario_count,
            "eligible_pool_fingerprint": arm_pool["fingerprint"],
            "selected_case_manifest": str(manifest_path),
            "policy_decisions": result.get("policy_decisions", []),
            "errors": result.get("errors", []),
            "final_report": report,
        }

    final_pool = _eligible_pool_manifest(split_path)
    pool_fingerprints = list(arm_pool_fingerprints.values())
    all_arms_completed = all(arm_statuses.values())
    eligible_pool_identical = (
        len(set(pool_fingerprints)) == 1
        and final_pool["fingerprint"] == initial_pool["fingerprint"]
    )
    actual_scenario_counts_equal = (
        len(set(scenario_counts.values())) == 1
    )
    all_arms_consumed_requested_budget = all(
        count == requested_budget for count in scenario_counts.values()
    )

    validation = {
        "all_arms_completed": all_arms_completed,
        "eligible_pool_identical": eligible_pool_identical,
        "actual_scenario_counts_equal": actual_scenario_counts_equal,
        "all_arms_consumed_requested_budget": all_arms_consumed_requested_budget,
    }
    validation["matched_budget_passed"] = all(validation.values())

    results["validation"] = validation
    results["status"] = "passed" if validation["matched_budget_passed"] else "failed"
    results["eligible_pool_after_runs"] = {
        "fingerprint": final_pool["fingerprint"],
        "image_count": final_pool["image_count"],
    }

    # Keep the previous key as a compatibility alias for existing consumers.
    results["policy_arms"] = results["arms"]

    if output_path is not None:
        _atomic_write_json(Path(output_path), results)

    return results
