import json
from pathlib import Path

from src.agent.orchestration import build_perception_campaign_graph, make_initial_state

from tests.agentic_validation import (
    INDUSTRIAL_DOMAIN,
    IndustrialInspectionAdapter,
    create_industrial_config,
    create_industrial_fixture,
)


def test_history_is_persisted_and_completed_campaign_does_not_repeat(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path)
    adapter = IndustrialInspectionAdapter(dataset_config)
    config = create_industrial_config(tmp_path, dataset_config, iterations=2)
    graph = build_perception_campaign_graph({INDUSTRIAL_DOMAIN: adapter})

    first = graph.invoke(make_initial_state(config))
    call_count = len(adapter.calls)
    resumed = graph.invoke(make_initial_state(config))

    history_file = Path(config.output_dir) / config.campaign_id / "metadata" / "campaign_history.json"
    history = json.loads(history_file.read_text(encoding="utf-8"))
    assert first["status"] == resumed["status"] == "completed"
    assert len(history["iterations"]) == 2
    assert len(adapter.calls) == call_count
    assert resumed["final_report"]["iterations_completed"] == 2


def test_prior_iterations_are_preserved_when_resuming_partial_campaign(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path, image_count=4)
    adapter = IndustrialInspectionAdapter(dataset_config)
    config = create_industrial_config(tmp_path, dataset_config, iterations=2)
    graph = build_perception_campaign_graph({INDUSTRIAL_DOMAIN: adapter})

    campaign_dir = Path(config.output_dir) / config.campaign_id
    metadata_dir = campaign_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    (metadata_dir / "orchestration_config.json").write_text(
        config.model_dump_json(indent=2), encoding="utf-8"
    )
    (metadata_dir / "campaign_history.json").write_text(
        json.dumps({
            "campaign_id": config.campaign_id,
            "iterations": [{"iteration": 1, "status": "completed"}],
        }),
        encoding="utf-8",
    )

    second = graph.invoke(make_initial_state(config))

    history = json.loads(
        (metadata_dir / "campaign_history.json").read_text(encoding="utf-8")
    )
    assert second["status"] == "completed_with_errors"
    assert [item["iteration"] for item in history["iterations"]] == [1, 2]
    assert any(
        warning.get("stage") == "adaptive_decision"
        for warning in second["final_report"]["warnings"]
    )


def test_initial_and_final_states_contain_references_not_model_or_image_arrays(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path)
    config = create_industrial_config(tmp_path, dataset_config)
    result = build_perception_campaign_graph({
        INDUSTRIAL_DOMAIN: IndustrialInspectionAdapter(dataset_config)
    }).invoke(make_initial_state(config))

    assert isinstance(result["config"], dict)
    assert isinstance(result["scenarios"][0]["generated_image"], str)
    assert not any(hasattr(value, "predict") for value in result.values())
    assert not any(hasattr(value, "shape") for value in result.values())
