import json
from pathlib import Path

from src.agent.orchestration import build_perception_campaign_graph, make_initial_state

from tests.agentic_validation import (
    INDUSTRIAL_DOMAIN,
    IndustrialInspectionAdapter,
    create_industrial_config,
    create_industrial_fixture,
)


def test_single_iteration_routes_to_termination_and_final_report(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path)
    config = create_industrial_config(tmp_path, dataset_config, iterations=1)
    adapter = IndustrialInspectionAdapter(dataset_config)

    events = list(build_perception_campaign_graph({INDUSTRIAL_DOMAIN: adapter}).stream(
        make_initial_state(config), stream_mode="updates"
    ))
    names = [name for event in events for name in event]
    final = events[-1]["finalize_campaign"]["final_report"]

    assert names.count("generate_scenarios") == 1
    assert "next_iteration" not in names
    assert names[-1] == "finalize_campaign"
    assert final["iterations_completed"] == 1
    assert final["status"] == "completed"


def test_multiple_iterations_route_through_next_iteration_exactly(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path, image_count=4)
    config = create_industrial_config(tmp_path, dataset_config, iterations=3)
    adapter = IndustrialInspectionAdapter(dataset_config)
    graph = build_perception_campaign_graph({INDUSTRIAL_DOMAIN: adapter})

    events = list(graph.stream(make_initial_state(config), stream_mode="updates"))
    names = [name for event in events for name in event]

    assert names.count("generate_scenarios") == 3
    assert names.count("next_iteration") == 2
    assert names.count("finalize_campaign") == 1
    assert [scenario["iteration"] for row in events if "summarize_iteration" in row
            for scenario in row["summarize_iteration"]["iteration_summary"]["scenarios"]] == [1, 2, 3]


def test_campaign_fields_and_artifacts_survive_iteration_routing(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path, image_count=3)
    config = create_industrial_config(
        tmp_path, dataset_config, iterations=2, campaign_id="industrial-state-history"
    )
    result = build_perception_campaign_graph({
        INDUSTRIAL_DOMAIN: IndustrialInspectionAdapter(dataset_config)
    }).invoke(make_initial_state(config))

    root = Path(config.output_dir) / config.campaign_id
    saved_config = json.loads((root / "metadata" / "orchestration_config.json").read_text())
    history = json.loads((root / "metadata" / "campaign_history.json").read_text())
    report = json.loads((root / "final_report.json").read_text())
    assert saved_config["domain"] == INDUSTRIAL_DOMAIN
    assert result["campaign_id"] == config.campaign_id
    assert result["domain"] == INDUSTRIAL_DOMAIN
    assert len(history["iterations"]) == 2
    assert report["campaign_id"] == config.campaign_id
    assert report["iterations_completed"] == 2

