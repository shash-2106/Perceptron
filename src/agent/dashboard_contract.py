"""Versioned JSON/JSONL campaign interface for future dashboard consumers."""
from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_CAMPAIGN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class CampaignEvent(BaseModel):
    """Append-only event record; payloads are summaries and artifact references."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1, 2] = 2
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    campaign_id: str
    iteration: int = Field(ge=0)
    event_type: str
    timestamp: str
    status: str
    sequence: int | None = Field(default=None, ge=1)
    stage_id: str | None = None
    stage_name: str | None = None
    duration_ms: int | None = Field(default=None, ge=0)
    payload: dict[str, Any] = Field(default_factory=dict)


class CampaignDashboardData(BaseModel):
    """Normalized campaign view assembled from orchestration's canonical JSON files."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1, 2] = 2
    campaign_id: str
    status: str
    current_iteration: int = Field(ge=0)
    configuration: dict[str, Any]
    dataset_info: dict[str, Any] = Field(default_factory=dict)
    iterations: list[dict[str, Any]] = Field(default_factory=list)
    adaptive_decisions: list[dict[str, Any]] = Field(default_factory=list)
    performance_series: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    hard_cases: list[dict[str, Any]] = Field(default_factory=list)
    events: list[CampaignEvent] = Field(default_factory=list)
    final_report: dict[str, Any] | None = None


def _read_json(path: Path, *, required: bool) -> dict[str, Any] | None:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Campaign dashboard input does not exist: {path}")
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read campaign dashboard input {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Campaign dashboard input must be a JSON object: {path}")
    return value


def append_campaign_event(
    campaign_dir: str | Path,
    *,
    campaign_id: str,
    iteration: int,
    event_type: str,
    status: str,
    payload: dict[str, Any] | None = None,
    timestamp: str,
    stage_id: str | None = None,
    stage_name: str | None = None,
    duration_ms: int | None = None,
) -> dict[str, Any]:
    """Append one validated event to the campaign's versioned JSONL stream."""
    path = Path(campaign_dir) / "metadata" / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_sequences = [
        event.sequence or index
        for index, event in enumerate(_read_events(path, campaign_id), start=1)
    ]
    event = CampaignEvent(
        campaign_id=campaign_id,
        iteration=iteration,
        event_type=event_type,
        timestamp=timestamp,
        status=status,
        sequence=max(existing_sequences, default=0) + 1,
        stage_id=stage_id,
        stage_name=stage_name,
        duration_ms=duration_ms,
        payload=payload or {},
    )
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(event.model_dump_json())
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    return event.model_dump(mode="json")


def _read_events(path: Path, campaign_id: str) -> list[CampaignEvent]:
    if not path.is_file():
        return []
    events = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Could not read campaign events {path}: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            event = CampaignEvent.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(f"Invalid event at {path}:{line_number}: {exc}") from exc
        if event.campaign_id != campaign_id:
            raise ValueError(f"Event campaign ID does not match {campaign_id!r}: {path}:{line_number}")
        if event.sequence is None:
            event.sequence = len(events) + 1
        if event.sequence is not None and events:
            previous_sequence = events[-1].sequence
            if previous_sequence is not None and event.sequence <= previous_sequence:
                raise ValueError(f"Non-monotonic event sequence at {path}:{line_number}")
        events.append(event)
    return events


def _adaptive_record(item: dict[str, Any]) -> dict[str, Any] | None:
    """Return an iteration's adaptive decision in the shape the dashboard displays."""
    if isinstance(item.get("adaptive_decision"), dict):
        return item["adaptive_decision"]
    policy = item.get("policy_decision")
    if not isinstance(policy, dict) or policy.get("policy_name") != "adaptive":
        return None
    detail = policy.get("evidence", {})
    return {
        **detail,
        "iteration": policy["iteration"],
        "selected_transformations": [policy["selected_transformation"]],
        "severity": policy["severity"],
        "reason": policy["reason"],
        "strategy": policy["strategy"],
        "seed": policy["seed"],
        "evidence": detail.get("adaptive_evidence", []),
    }


def load_campaign_dashboard_data(
    output_dir: str | Path,
    campaign_id: str,
) -> CampaignDashboardData:
    """Retrieve actual orchestration data by campaign ID without trusting path input."""
    if not _CAMPAIGN_ID.fullmatch(campaign_id):
        raise ValueError(f"Invalid campaign ID: {campaign_id!r}")
    campaign_dir = (Path(output_dir).expanduser().resolve() / campaign_id).resolve()
    try:
        campaign_dir.relative_to(Path(output_dir).expanduser().resolve())
    except ValueError as exc:
        raise ValueError(f"Campaign ID escapes output directory: {campaign_id!r}") from exc

    config = _read_json(campaign_dir / "metadata" / "orchestration_config.json", required=True)
    history_file = _read_json(campaign_dir / "metadata" / "campaign_history.json", required=False)
    final_report = _read_json(campaign_dir / "final_report.json", required=False)
    if config is None:
        raise FileNotFoundError("Campaign configuration is unavailable")
    if config.get("campaign_id") != campaign_id:
        raise ValueError(f"Campaign configuration does not match campaign ID {campaign_id!r}")
    if history_file is not None and history_file.get("campaign_id") != campaign_id:
        raise ValueError(f"Campaign history does not match campaign ID {campaign_id!r}")
    iterations = [] if history_file is None else history_file.get("iterations", [])
    if not isinstance(iterations, list):
        raise ValueError("Campaign history iterations must be a list")
    if final_report is not None and final_report.get("campaign_id") != campaign_id:
        raise ValueError(f"Final report does not match campaign ID {campaign_id!r}")

    adaptive_decisions = [
        decision
        for item in iterations
        if isinstance(item, dict) and (decision := _adaptive_record(item)) is not None
    ]
    performance_series: dict[str, list[dict[str, Any]]] = {
        metric: [] for metric in ("precision", "recall", "f1", "mAP50", "mAP50_95")
    }
    hard_cases = []
    for item in iterations:
        if not isinstance(item, dict):
            continue
        paired = item.get("adaptive_evidence", {})
        source = paired.get("source", {}).get("metrics", {})
        transformed = paired.get("transformed", {}).get("metrics", {})
        for metric in ("precision", "recall", "f1"):
            performance_series[metric].append({
                "iteration": item.get("iteration"),
                "source": source.get(metric),
                "transformed": transformed.get(metric),
            })
        for metric in ("mAP50", "mAP50_95"):
            performance_series[metric].append({
                "iteration": item.get("iteration"),
                "source": None,
                "transformed": None,
                "status": "unavailable_from_per_image_matcher",
            })
        for record in item.get("hard_case_results", []):
            hard_cases.append({
                "iteration": item.get("iteration"),
                **record,
            })

    return CampaignDashboardData(
        campaign_id=campaign_id,
        status=(
            final_report.get("status", "running")
            if final_report is not None
            else "running"
        ),
        current_iteration=max(
            (int(item.get("iteration", 0)) for item in iterations if isinstance(item, dict)),
            default=0,
        ),
        configuration=config,
        dataset_info=(
            final_report.get("dataset_info", {})
            if final_report is not None else {}
        ),
        iterations=iterations,
        adaptive_decisions=adaptive_decisions,
        performance_series=performance_series,
        hard_cases=hard_cases,
        events=_read_events(campaign_dir / "metadata" / "events.jsonl", campaign_id),
        final_report=final_report,
    )


def write_campaign_dashboard_snapshot(
    output_dir: str | Path,
    campaign_id: str,
) -> Path:
    """Materialize the versioned dashboard data document after finalization."""
    data = load_campaign_dashboard_data(output_dir, campaign_id)
    path = (
        Path(output_dir).expanduser().resolve()
        / campaign_id
        / "metadata"
        / "dashboard_campaign.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=f".{path.name}.",
            dir=path.parent, delete=False,
        ) as file:
            temporary_path = file.name
            json.dump(data.model_dump(mode="json"), file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return path
