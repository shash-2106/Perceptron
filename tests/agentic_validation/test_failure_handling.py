from pathlib import Path

import pytest

from src.agent.adapters import DrivingAdapter
from src.agent.orchestration import build_perception_campaign_graph, make_initial_state
from src.agent.orchestration_state import AgentCampaignConfig
from src.perception.judge import VLMJudge

from tests.agentic_validation import (
    INDUSTRIAL_DOMAIN,
    IndustrialInspectionAdapter,
    create_industrial_config,
    create_industrial_fixture,
)
from tests.agentic_validation.adapter_fixtures import (
    DRIVING_CLASS_NAMES,
    NormalizedMockDetector,
    make_yolo_fixture,
)


@pytest.mark.parametrize(
    "stage",
    [
        "generate_scenarios",
        "load_detector",
        "run_inference",
        "analyze_failures",
        "vlm_adjudication",
        "persist_hard_cases",
        "evaluate_results",
    ],
)
def test_failed_adapter_stages_are_recorded_and_stop_campaign(
    tmp_path: Path, stage: str
):
    dataset_config, _ = create_industrial_fixture(tmp_path)
    adapter = IndustrialInspectionAdapter(dataset_config, fail_at=stage)
    config = create_industrial_config(tmp_path, dataset_config)

    result = build_perception_campaign_graph({INDUSTRIAL_DOMAIN: adapter}).invoke(
        make_initial_state(config)
    )

    assert result["status"] == "failed"
    assert result["errors"][0]["stage"] == stage
    assert result["errors"][0]["message"] == f"test failure at {stage}"
    assert result["stage_status"][stage] == "failed"
    assert result["history"][0]["status"] == "failed"
    assert result["final_report"]["status"] == "failed"


def test_missing_vlm_is_explicit_and_never_promoted_to_verified_failure(tmp_path: Path):
    dataset_config, checkpoint, source, generated = make_yolo_fixture(
        tmp_path, "driving", DRIVING_CLASS_NAMES
    )
    adapter = DrivingAdapter(
        detector_factory=lambda path, **kwargs: NormalizedMockDetector(DRIVING_CLASS_NAMES),
        judge=VLMJudge(adjudicator=None),
    )
    config = AgentCampaignConfig(
        campaign_id="no-vlm-campaign",
        domain="driving",
        dataset_config=str(dataset_config),
        dataset_split="val",
        transformations=["fog"],
        checkpoint_path=str(checkpoint),
        output_dir=str(tmp_path / "artifacts"),
    )
    info = adapter.validate_config(config)
    analysis = {
        "scenario": {"generated_image": str(generated), "source_image": str(source)},
        "status": "candidate_analysis",
        "ground_truth": [{
            "class_id": 0,
            "bbox_xyxy": [100, 100, 110, 110],
        }],
        "transformed_analysis": {
            "is_failure": True,
            "failures": [{"error_type": "missed_detection"}],
            "failure_counts": {"missed_detection": 1},
        },
        "transformed_detections": [],
    }

    result = adapter.adjudicate_failures([analysis])[0]
    persisted = adapter.persist_hard_cases(config, [result])

    assert result["status"] == "candidate_failure"
    assert result["adjudication_status"] == "not_configured"
    assert result["requires_human_review"] is False
    assert persisted[0]["status"] == "skipped"
    assert persisted[0]["reason"] == "hard_case_store_unavailable"


def test_missing_regression_inputs_are_reported_as_unavailable(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path)
    config = create_industrial_config(tmp_path, dataset_config)
    result = build_perception_campaign_graph({
        INDUSTRIAL_DOMAIN: IndustrialInspectionAdapter(dataset_config)
    }).invoke(make_initial_state(config))

    assert result["regression_result"]["status"] == "unavailable"
    assert "No candidate" in result["regression_result"]["reason"]
