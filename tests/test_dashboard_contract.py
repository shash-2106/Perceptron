from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agent.dashboard_contract import (
    CampaignEvent,
    load_campaign_dashboard_data,
)
from src.agent.orchestration import build_perception_campaign_graph, make_initial_state
from tests.agentic_validation import (
    INDUSTRIAL_DOMAIN,
    IndustrialInspectionAdapter,
    create_industrial_config,
    create_industrial_fixture,
)


def test_campaign_dashboard_data_reads_actual_graph_artifacts(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path)
    config = create_industrial_config(
        tmp_path, dataset_config, campaign_id="dashboard-contract", iterations=2
    )
    result = build_perception_campaign_graph({
        INDUSTRIAL_DOMAIN: IndustrialInspectionAdapter(dataset_config)
    }).invoke(make_initial_state(config))

    dashboard = load_campaign_dashboard_data(config.output_dir, config.campaign_id)
    snapshot_path = (
        Path(config.output_dir) / config.campaign_id / "metadata" / "dashboard_campaign.json"
    )
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))

    assert result["status"] == "completed"
    assert dashboard.schema_version == 2
    assert dashboard.campaign_id == config.campaign_id
    assert dashboard.current_iteration == 2
    assert len(dashboard.iterations) == 2
    assert len(dashboard.adaptive_decisions) == 1
    assert [event.iteration for event in dashboard.events]
    assert all(event.campaign_id == config.campaign_id for event in dashboard.events)
    assert any(event.event_type == "adaptive_decision_generated" for event in dashboard.events)
    stage_events = [event for event in dashboard.events if event.stage_id]
    assert stage_events
    assert all(event.sequence is not None for event in stage_events)
    assert any(
        event.event_type == "stage_started" and event.stage_id == "generate_scenarios"
        for event in stage_events
    )
    assert any(
        event.event_type == "stage_completed"
        and event.stage_id == "run_inference"
        and event.duration_ms is not None
        for event in stage_events
    )
    assert set(dashboard.performance_series) == {
        "precision", "recall", "f1", "mAP50", "mAP50_95"
    }
    assert snapshot["schema_version"] == 2
    assert dashboard.final_report["campaign_id"] == config.campaign_id


def test_dashboard_contract_supports_incomplete_campaigns(tmp_path: Path):
    campaign_id = "partial-dashboard"
    metadata = tmp_path / campaign_id / "metadata"
    metadata.mkdir(parents=True)
    (metadata / "orchestration_config.json").write_text(
        json.dumps({"campaign_id": campaign_id, "domain": "driving"}),
        encoding="utf-8",
    )
    event_path = metadata / "events.jsonl"
    event_path.write_text(
        CampaignEvent(
            schema_version=1,
            campaign_id=campaign_id,
            iteration=1,
            event_type="inference",
            timestamp="2026-11-10T00:00:00+00:00",
            status="failed",
            payload={"error": "detector unavailable"},
        ).model_dump_json() + "\n",
        encoding="utf-8",
    )

    data = load_campaign_dashboard_data(tmp_path, campaign_id)

    assert data.status == "running"
    assert data.current_iteration == 0
    assert len(data.iterations) == 0
    assert len(data.events) == 1
    assert data.events[0].status == "failed"
    assert data.events[0].schema_version == 1
    assert data.events[0].sequence == 1
    assert data.final_report is None


@pytest.mark.parametrize("campaign_id", ["../other", "with/slash", ""])
def test_dashboard_retrieval_rejects_unsafe_campaign_ids(tmp_path: Path, campaign_id: str):
    with pytest.raises(ValueError, match="Invalid campaign ID"):
        load_campaign_dashboard_data(tmp_path, campaign_id)
