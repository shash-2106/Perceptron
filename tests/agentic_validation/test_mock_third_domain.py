import json
from pathlib import Path

from src.agent.orchestration import build_perception_campaign_graph, make_initial_state
from src.agent.adapters import DomainAdapter

from tests.agentic_validation import (
    INDUSTRIAL_DOMAIN,
    INDUSTRIAL_TRANSFORMATION,
    IndustrialInspectionAdapter,
    create_industrial_config,
    create_industrial_fixture,
)


def test_third_domain_runs_actual_shared_graph_and_persists_history(tmp_path: Path):
    dataset_config, source_images = create_industrial_fixture(tmp_path, image_count=3)
    adapter = IndustrialInspectionAdapter(dataset_config)
    config = create_industrial_config(
        tmp_path, dataset_config, iterations=2
    )
    graph = build_perception_campaign_graph({INDUSTRIAL_DOMAIN: adapter})

    result = graph.invoke(make_initial_state(config))

    assert result["status"] == "completed"
    assert result["adapter_name"] == INDUSTRIAL_DOMAIN
    assert result["dataset_info"]["domain"] == INDUSTRIAL_DOMAIN
    assert result["history"][-1]["domain"] == INDUSTRIAL_DOMAIN
    assert [item["iteration"] for item in result["history"]] == [1, 2]
    assert adapter.calls.count("generate_scenarios") == 2
    assert adapter.calls.count("run_inference") == 2
    assert all(Path(path).is_file() for path in source_images)

    campaign_dir = Path(config.output_dir) / config.campaign_id
    history = json.loads(
        (campaign_dir / "metadata" / "campaign_history.json").read_text(encoding="utf-8")
    )
    report = json.loads((campaign_dir / "final_report.json").read_text(encoding="utf-8"))
    assert [row["iteration"] for row in history["iterations"]] == [1, 2]
    assert report["status"] == "completed"
    assert report["iterations_completed"] == 2
    assert all(
        scenario["transformation"] == INDUSTRIAL_TRANSFORMATION
        for row in history["iterations"]
        for scenario in row["scenarios"]
    )
    assert all(
        Path(scenario["generated_image"]).is_file()
        for row in history["iterations"]
        for scenario in row["scenarios"]
    )


def test_test_only_adapter_implements_production_contract_without_registration():
    assert set(IndustrialInspectionAdapter.__abstractmethods__) == set()
    assert issubclass(IndustrialInspectionAdapter, DomainAdapter)
    assert INDUSTRIAL_DOMAIN not in {
        "driving",
        "pcb",
    }


def test_new_adapter_does_not_change_shared_graph_structure(tmp_path: Path):
    dataset_config, _ = create_industrial_fixture(tmp_path)
    adapter = IndustrialInspectionAdapter(dataset_config)
    graph = build_perception_campaign_graph({INDUSTRIAL_DOMAIN: adapter})

    node_names = set(graph.get_graph().nodes)
    expected_nodes = {
        "__start__",
        "__end__",
        "initialize_campaign",
        "select_domain_adapter",
        "validate_configuration",
        "load_detector",
        "generate_scenarios",
        "run_inference",
        "analyze_failures",
        "vlm_adjudication",
        "persist_hard_cases",
        "evaluate_results",
        "regression_gate",
        "summarize_iteration",
        "adaptive_decision",
        "validate_adaptive_decision",
        "next_iteration",
        "record_failed_iteration",
        "finalize_campaign",
    }
    assert node_names == expected_nodes
    assert set(build_perception_campaign_graph({}).get_graph().nodes) == node_names
