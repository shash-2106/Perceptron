from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from threading import Thread
from typing import Any

import pytest

from src.dashboard.campaign_service import (
    CampaignManager,
    CampaignServiceError,
    make_api_server,
)
from tests.agentic_validation import (
    INDUSTRIAL_TRANSFORMATION,
    IndustrialInspectionAdapter,
    create_industrial_fixture,
)


class DashboardTestDrivingAdapter(IndustrialInspectionAdapter):
    domain = "driving"

    def get_available_transformations(self) -> tuple[str, ...]:
        return (INDUSTRIAL_TRANSFORMATION,)


def _adapter_factory(dataset_config: Path):
    return lambda: DashboardTestDrivingAdapter(dataset_config)


def _config(dataset_config: Path, campaign_id: str = "dashboard-api-test") -> dict[str, Any]:
    return {
        "campaign_id": campaign_id,
        "domain": "driving",
        "objective": "improve_robustness",
        "max_iterations": 2,
        "dataset_config": str(dataset_config),
        "dataset_split": "val",
        "transformations": [INDUSTRIAL_TRANSFORMATION],
        "images_per_iteration": 1,
        "seed": 42,
        "severity": 0.5,
    }


@pytest.fixture
def api(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path / "synthetic")
    manager = CampaignManager(
        tmp_path / "campaigns",
        adapter_factory=_adapter_factory(dataset_config),
        allow_custom_resources=True,
    )
    server = make_api_server(manager, port=0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield manager, base_url, _config(dataset_config)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def _request(
    base_url: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="GET" if data is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_campaign_api_validates_real_adapter_contract_and_rejects_bad_options(api):
    _, base_url, config = api
    status, result = _request(
        base_url,
        "/api/v1/campaigns/validate",
        payload=config,
    )

    assert status == 200
    assert result["valid"] is True
    assert result["dataset_info"]["image_count"] > 0
    assert result["configuration"]["domain"] == "driving"
    assert result["configuration"]["domain_options"]["device"] == "cpu"

    unsupported = {**config, "transformations": ["pcb_only"]}
    status, error = _request(
        base_url,
        "/api/v1/campaigns/validate",
        payload=unsupported,
    )
    assert status == 400
    assert "Unsupported industrial transformation" in error["error"]


def test_campaign_api_runs_shared_graph_persists_history_and_recovers_events(api):
    _, base_url, config = api
    status, started = _request(base_url, "/api/v1/campaigns", payload=config)

    assert status == 200
    campaign_id = started["campaign_id"]
    assert started["status"] == "running"

    deadline = time.monotonic() + 15
    campaign = {}
    while time.monotonic() < deadline:
        status, campaign = _request(base_url, f"/api/v1/campaigns/{campaign_id}")
        if status == 200 and campaign["status"] not in {"running", "initializing"}:
            break
        time.sleep(0.05)

    assert status == 200
    assert campaign["status"] == "completed"
    assert campaign["current_iteration"] == 2
    assert len(campaign["iterations"]) == 2
    assert len(campaign["adaptive_decisions"]) == 1
    assert campaign["final_report"]["status"] == "completed"
    assert (Path(campaign["final_report"]["artifact_dir"]) / "metadata" / "dashboard_campaign.json").is_file()

    events = campaign["events"]
    sequences = [event["sequence"] for event in events]
    assert sequences == sorted(set(sequences))
    stage_starts = [
        event["stage_id"] for event in events
        if event["event_type"] == "stage_started"
    ]
    stage_completions = [
        event["stage_id"] for event in events
        if event["event_type"] == "stage_completed"
    ]
    assert "generate_scenarios" in stage_starts
    assert "run_inference" in stage_starts
    assert len(stage_starts) == len(stage_completions)

    _, replay = _request(
        base_url,
        f"/api/v1/campaigns/{campaign_id}/events?after=0",
    )
    assert replay["events"] == events
    cursor = replay["next_after"]
    _, empty_replay = _request(
        base_url,
        f"/api/v1/campaigns/{campaign_id}/events?after={cursor}",
    )
    assert empty_replay["events"] == []

    duplicate_status, duplicate = _request(
        base_url,
        "/api/v1/campaigns",
        payload=config,
    )
    assert duplicate_status == 409
    assert "already exists" in duplicate["error"]


def test_campaign_manager_prevents_domain_escape_and_reports_missing_campaign(api):
    manager, _, config = api
    with pytest.raises(CampaignServiceError, match="only the driving domain"):
        manager.validate({**config, "domain": "pcb"})
    with pytest.raises(CampaignServiceError, match="Invalid campaign ID"):
        manager.get_campaign("../outside")


def test_production_api_locks_dataset_checkpoint_and_device_to_mvp_resources(tmp_path: Path):
    manager = CampaignManager(tmp_path / "strict-resources")
    base = {
        "campaign_id": "strict-resource-check",
        "domain": "driving",
        "transformations": ["fog"],
    }

    with pytest.raises(CampaignServiceError, match="locked to configs/domain2_idd.yaml"):
        manager.build_config({**base, "dataset_config": "C:/outside/dataset.yaml"})
    with pytest.raises(CampaignServiceError, match="locked to the verified IDD-AW checkpoint"):
        manager.build_config({**base, "checkpoint_path": "C:/outside/model.pt"})
    with pytest.raises(CampaignServiceError, match="CPU inference only"):
        manager.build_config({
            **base,
            "domain_options": {"device": "cuda:0"},
        })


def test_interrupted_campaign_is_marked_and_resumes_from_persisted_history(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path / "synthetic")
    output_root = tmp_path / "campaigns"
    first_manager = CampaignManager(
        output_root,
        adapter_factory=_adapter_factory(dataset_config),
        allow_custom_resources=True,
    )
    config = first_manager.build_config(_config(dataset_config, "resume-dashboard-campaign"))
    campaign_dir = output_root / config.campaign_id
    metadata = campaign_dir / "metadata"
    metadata.mkdir(parents=True)
    (metadata / "orchestration_config.json").write_text(
        json.dumps(config.model_dump(mode="json")),
        encoding="utf-8",
    )
    (metadata / "dashboard_status.json").write_text(
        json.dumps({
            "campaign_id": config.campaign_id,
            "status": "running",
            "current_iteration": 0,
            "iterations_requested": config.max_iterations,
        }),
        encoding="utf-8",
    )

    restarted_manager = CampaignManager(
        output_root,
        adapter_factory=_adapter_factory(dataset_config),
        allow_custom_resources=True,
    )
    status = restarted_manager.get_campaign(config.campaign_id)
    assert status["status"] == "interrupted"

    started = restarted_manager.start(
        _config(dataset_config, config.campaign_id),
        resume=True,
        expected_campaign_id=config.campaign_id,
    )
    assert started["status"] == "running"

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status = restarted_manager.get_campaign(config.campaign_id)
        if status["status"] not in {"running", "initializing"}:
            break
        time.sleep(0.05)

    assert status["status"] == "completed"
    assert status["current_iteration"] == 2
    assert len(status["iterations"]) == 2
