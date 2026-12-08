import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.agent.adapters import DrivingAdapter, PCBAdapter
from src.agent.orchestration import build_perception_campaign_graph, make_initial_state
from src.agent.orchestration_state import AgentCampaignConfig
from src.storage.hard_case_store import HardCaseStore
from src.agent.orchestration_comparison import (
    run_policy_orchestration_comparison,
)


DRIVING_NAMES = {
    0: "car",
    1: "motorcycle",
    2: "rider",
    3: "person",
    4: "bus",
    5: "truck",
    6: "auto_rickshaw",
}
PCB_NAMES = {
    0: "Open",
    1: "Short",
    2: "Mousebite",
    3: "Spur",
    4: "Missing-hole",
    5: "Copper",
}


class EmptyDetector:
    def __init__(self, names):
        self.names = names
        self.calls = []

    def predict(self, path):
        self.calls.append(str(path))
        return []


def _dataset(tmp_path: Path, domain: str, names: dict[int, str], count: int = 2):
    root = tmp_path / domain
    image_dir = root / "images" / "val"
    label_dir = root / "labels" / "val"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    for index in range(count):
        image_path = image_dir / f"sample_{index}.png"
        assert cv2.imwrite(
            str(image_path),
            np.full((48, 64, 3), 80 + index * 30, dtype=np.uint8),
        )
        (label_dir / f"sample_{index}.txt").write_text(
            "0 0.5 0.5 0.25 0.25\n",
            encoding="utf-8",
        )
    config_path = tmp_path / f"{domain}.yaml"
    config_path.write_text(
        "path: " + json.dumps(str(root)) + "\n"
        "train: images/val\n"
        "val: images/val\n"
        "names:\n"
        + "".join(f"  {index}: {json.dumps(name)}\n" for index, name in names.items()),
        encoding="utf-8",
    )
    checkpoint = tmp_path / f"{domain}.pt"
    checkpoint.write_bytes(b"test checkpoint placeholder")
    return config_path, checkpoint


def _adapters(tmp_path: Path):
    driving_config, driving_checkpoint = _dataset(tmp_path, "driving_data", DRIVING_NAMES)
    pcb_config, pcb_checkpoint = _dataset(tmp_path, "pcb_data", PCB_NAMES)
    detector_instances = {}

    def detector_factory(key, names):
        def create(path):
            detector = EmptyDetector(names)
            detector_instances[key] = detector
            return detector
        return create

    adapters = {
        "driving": DrivingAdapter(
            detector_factory=detector_factory("driving", DRIVING_NAMES)
        ),
        "pcb": PCBAdapter(
            detector_factory=detector_factory("pcb", PCB_NAMES)
        ),
    }
    return adapters, detector_instances, driving_config, driving_checkpoint, pcb_config, pcb_checkpoint


def _config(
    tmp_path: Path,
    domain: str,
    dataset_config: Path,
    checkpoint: Path,
    *,
    campaign_id: str | None = None,
    transforms: list[str] | None = None,
    iterations: int = 1,
):
    return AgentCampaignConfig(
        campaign_id=campaign_id or f"{domain}_campaign",
        domain=domain,
        objective="discover_failures",
        max_iterations=iterations,
        dataset_config=str(dataset_config),
        dataset_split="val",
        transformations=transforms or (["fog"] if domain == "driving" else ["blur"]),
        images_per_iteration=1,
        seed=23,
        output_dir=str(tmp_path / "artifacts"),
        checkpoint_path=str(checkpoint),
    )


@pytest.mark.parametrize(
    "domain,expected",
    [
        ("driving", "driving"),
        ("pcb", "pcb"),
    ],
)
def test_both_domains_use_the_same_shared_graph_and_keep_domain_metadata(
    tmp_path: Path, domain: str, expected: str
):
    adapters, detectors, driving_yaml, driving_pt, pcb_yaml, pcb_pt = _adapters(tmp_path)
    if domain == "driving":
        config = _config(tmp_path, domain, driving_yaml, driving_pt)
    else:
        config = _config(tmp_path, domain, pcb_yaml, pcb_pt)

    graph = build_perception_campaign_graph(adapters)
    result = graph.invoke(make_initial_state(config))

    assert result["status"] == "completed"
    assert result["adapter_name"] == expected
    assert result["dataset_info"]["domain"] == expected
    assert result["dataset_info"]["class_names"] == {
        str(key): value for key, value in (DRIVING_NAMES if domain == "driving" else PCB_NAMES).items()
    }
    assert Path(result["scenarios"][0]["generated_image"]).is_relative_to(
        Path(result["campaign_dir"])
    )
    assert len(result["history"]) == 1
    assert result["evaluation_result"]["status"] == "diagnostic_only"
    assert result["adjudications"][0]["adjudication_status"] == "not_configured"
    assert result["hard_case_results"][0]["status"] == "skipped"
    assert result["stage_status"]["vlm_adjudication"] == "skipped"
    assert result["stage_status"]["persist_hard_cases"] == "skipped"
    assert result["stage_status"]["regression_gate"] == "skipped"
    assert "paired_metrics" in result["evaluation_result"]
    assert len(detectors[domain].calls) == 2
    assert Path(result["final_report"]["artifact_dir"], "final_report.json").is_file()
    assert all(
        "detector" not in repr(value).lower() and "numpy" not in repr(value).lower()
        for value in (result["scenarios"], result["failure_analysis"])
    )


def test_shared_workflow_persists_iteration_history_and_final_report(tmp_path: Path):
    adapters, _, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)
    config = _config(
        tmp_path, "driving", driving_yaml, driving_pt, iterations=2, transforms=["fog", "rain"]
    )
    result = build_perception_campaign_graph(adapters).invoke(make_initial_state(config))

    campaign_dir = Path(config.output_dir) / config.campaign_id
    history = json.loads((campaign_dir / "metadata" / "campaign_history.json").read_text())
    report = json.loads((campaign_dir / "final_report.json").read_text())
    assert result["status"] == "completed"
    assert [record["iteration"] for record in history["iterations"]] == [1, 2]
    assert report["iterations_completed"] == 2
    assert [record["iteration"] for record in result["history"]] == [1, 2]



def test_driving_campaign_adapts_conditions_between_iterations(tmp_path: Path):
    adapters, _, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)

    # The first iteration uses both configured transformations.
    # The next two iterations each use one selected transformation.
    # Provide enough unique source images for all four scenarios.
    image_dir = tmp_path / "driving_data" / "images" / "val"
    label_dir = tmp_path / "driving_data" / "labels" / "val"

    for index in range(2, 4):
        image_path = image_dir / f"sample_{index}.png"
        assert cv2.imwrite(
            str(image_path),
            np.full((48, 64, 3), 80 + index * 30, dtype=np.uint8),
        )
        (label_dir / f"sample_{index}.txt").write_text(
            "0 0.5 0.5 0.25 0.25\n",
            encoding="utf-8",
        )

    config = _config(
        tmp_path,
        "driving",
        driving_yaml,
        driving_pt,
        campaign_id="adaptive-driving",
        transforms=["fog", "rain"],
        iterations=3,
    )

    result = build_perception_campaign_graph(adapters).invoke(
        make_initial_state(config)
    )
    history = result["history"]

    first_decision = history[0]["policy_decision"]
    second_decision = history[1]["policy_decision"]

    assert result["status"] == "completed", (
        f"Campaign errors: {result.get('errors')}\n"
        f"Stage status: {result.get('stage_status')}"
    )

    assert {
        scenario["transformation"] for scenario in history[0]["scenarios"]
    } == {"fog", "rain"}

    assert first_decision["policy_name"] == "adaptive"
    assert second_decision["policy_name"] == "adaptive"

    assert first_decision["iteration"] == 2
    assert second_decision["iteration"] == 3

    assert {
        scenario["transformation"] for scenario in history[1]["scenarios"]
    } == {first_decision["selected_transformation"]}

    assert {
        scenario["transformation"] for scenario in history[2]["scenarios"]
    } == {second_decision["selected_transformation"]}

    assert len(result["policy_decisions"]) == 2
    assert result["final_report"]["policy_decisions"] == result["policy_decisions"]

@pytest.mark.parametrize("policy_name", ["fixed", "random", "adaptive"])
def test_campaign_uses_configured_selection_policy(
    tmp_path: Path, policy_name: str
):
    adapters, _, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)

    config = _config(
        tmp_path,
        "driving",
        driving_yaml,
        driving_pt,
        campaign_id=f"policy-{policy_name}",
        transforms=["fog", "rain"],
        iterations=2,
    ).model_copy(update={"selection_policy": policy_name})

    result = build_perception_campaign_graph(adapters).invoke(
        make_initial_state(config)
    )

    assert result["status"] == "completed"
    assert result["final_report"]["selection_policy"] == policy_name

    decisions = result["policy_decisions"]
    assert len(decisions) == 1
    assert decisions[0]["policy_name"] == policy_name
    assert decisions[0]["iteration"] == 2

    selected = decisions[0]["selected_transformation"]
    assert selected in config.transformations

    second_iteration_transforms = {
        scenario["transformation"]
        for scenario in result["history"][1]["scenarios"]
    }
    assert second_iteration_transforms == {selected}



def test_one_compiled_graph_runs_both_domains_without_state_leakage(tmp_path: Path):
    adapters, _, driving_yaml, driving_pt, pcb_yaml, pcb_pt = _adapters(tmp_path)
    graph = build_perception_campaign_graph(adapters)

    driving_result = graph.invoke(make_initial_state(
        _config(tmp_path, "driving", driving_yaml, driving_pt, campaign_id="shared-driving")
    ))
    pcb_result = graph.invoke(make_initial_state(
        _config(tmp_path, "pcb", pcb_yaml, pcb_pt, campaign_id="shared-pcb")
    ))

    assert driving_result["status"] == pcb_result["status"] == "completed"
    assert driving_result["adapter_name"] == "driving"
    assert pcb_result["adapter_name"] == "pcb"
    assert driving_result["dataset_info"]["domain"] == "driving"
    assert pcb_result["dataset_info"]["domain"] == "pcb"
    assert driving_result["history"][0]["scenarios"][0]["domain"] == "driving"
    assert pcb_result["history"][0]["scenarios"][0]["domain"] == "pcb"


def test_campaign_resume_preserves_history_without_repeating_completed_work(tmp_path: Path):
    adapters, detectors, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)
    graph = build_perception_campaign_graph(adapters)
    config = _config(tmp_path, "driving", driving_yaml, driving_pt)

    first = graph.invoke(make_initial_state(config))
    calls_after_first = len(detectors["driving"].calls)
    resumed = graph.invoke(make_initial_state(config))
    history = json.loads(
        (Path(config.output_dir) / config.campaign_id / "metadata" / "campaign_history.json").read_text()
    )

    assert first["status"] == resumed["status"] == "completed"
    assert len(history["iterations"]) == 1
    assert len(detectors["driving"].calls) == calls_after_first
    assert resumed["final_report"]["iterations_completed"] == 1


def test_transformations_are_checked_by_the_selected_adapter(tmp_path: Path):
    adapters, _, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)
    config = _config(tmp_path, "driving", driving_yaml, driving_pt, transforms=["lighting_variations"])

    result = build_perception_campaign_graph(adapters).invoke(make_initial_state(config))

    assert result["status"] == "failed"
    assert result["stage_status"]["validate_configuration"] == "failed"
    assert "Unsupported driving transformation" in result["errors"][0]["message"]
    assert result["history"][0]["status"] == "failed"


def test_missing_pcb_dataset_fails_explicitly_without_running_other_adapter(tmp_path: Path):
    adapters, _, driving_yaml, driving_pt, _, pcb_pt = _adapters(tmp_path)
    missing_pcb = tmp_path / "missing_pcb.yaml"
    missing_pcb.write_text(
        "path: " + json.dumps(str(tmp_path / "no_pcb_dataset")) + "\n"
        "val: images/val\nnames:\n  0: Open\n",
        encoding="utf-8",
    )
    config = _config(tmp_path, "pcb", missing_pcb, pcb_pt)

    result = build_perception_campaign_graph(adapters).invoke(make_initial_state(config))

    assert result["status"] == "failed"
    assert result["errors"][0]["stage"] == "validate_configuration"
    assert "pcb dataset split directory does not exist" in result["errors"][0]["message"]
    assert not result.get("detections")
    assert driving_yaml.is_file() and driving_pt.is_file()


def test_detector_class_mapping_mismatch_is_a_real_stage_failure(tmp_path: Path):
    driving_yaml, driving_pt = _dataset(tmp_path, "driving", DRIVING_NAMES)
    adapter = DrivingAdapter(detector_factory=lambda _: EmptyDetector(PCB_NAMES))
    graph = build_perception_campaign_graph({"driving": adapter})
    result = graph.invoke(
        make_initial_state(_config(tmp_path, "driving", driving_yaml, driving_pt))
    )

    assert result["status"] == "failed"
    assert result["errors"][0]["stage"] == "load_detector"
    assert "class mapping" in result["errors"][0]["message"]


def test_invalid_domain_and_objective_are_rejected():
    with pytest.raises(ValueError):
        AgentCampaignConfig(
            campaign_id="bad_domain",
            domain="../escape",
            dataset_config="unused.yaml",
            transformations=["fog"],
        )
    with pytest.raises(ValueError):
        AgentCampaignConfig(
            campaign_id="bad_objective",
            domain="driving",
            objective="train_model",
            dataset_config="unused.yaml",
            transformations=["fog"],
        )


def test_regression_gate_is_unavailable_without_candidate_benchmark(tmp_path: Path):
    adapters, _, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)
    config = _config(tmp_path, "driving", driving_yaml, driving_pt)

    result = build_perception_campaign_graph(adapters).invoke(make_initial_state(config))

    assert result["regression_result"]["status"] == "unavailable"
    assert "No candidate" in result["regression_result"]["reason"]


def test_regression_gate_uses_compatible_benchmark_reports(tmp_path: Path):
    adapters, _, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)
    baseline = {
        "experiment": {"domain": "driving", "split": "val"},
        "artifacts": {"data_config_sha256": "same"},
        "evaluation": {"imgsz": 640, "batch": 8, "device": "cpu"},
        "metrics": {"overall": {
            "precision": 0.9,
            "recall": 0.9,
            "map50": 0.9,
            "map50_95": 0.9,
        }},
    }
    candidate = {
        **baseline,
        "metrics": {"overall": {
            "precision": 0.8,
            "recall": 0.8,
            "map50": 0.8,
            "map50_95": 0.8,
        }},
    }
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    config = _config(tmp_path, "driving", driving_yaml, driving_pt).model_copy(
        update={
            "baseline_benchmark": str(baseline_path),
            "candidate_benchmark": str(candidate_path),
        }
    )

    result = build_perception_campaign_graph(adapters).invoke(make_initial_state(config))

    assert result["regression_result"]["status"] == "FAIL"
    assert result["status"] == "completed_with_regression_failure"
    assert result["final_report"]["final_regression"]["status"] == "FAIL"


def test_graph_stream_reports_real_stage_updates(tmp_path: Path):
    adapters, _, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)
    config = _config(tmp_path, "driving", driving_yaml, driving_pt)
    events = list(
        build_perception_campaign_graph(adapters).stream(
            make_initial_state(config), stream_mode="updates"
        )
    )

    node_names = [name for event in events for name in event]
    assert node_names[:4] == [
        "initialize_campaign",
        "select_domain_adapter",
        "validate_configuration",
        "load_detector",
    ]
    assert node_names[-1] == "finalize_campaign"
    assert "run_inference" in node_names


def test_adapter_owned_detector_options_are_validated(tmp_path: Path):
    dataset_yaml, checkpoint = _dataset(tmp_path, "driving", DRIVING_NAMES)
    adapter = DrivingAdapter(detector_factory=lambda path, **options: EmptyDetector(DRIVING_NAMES))
    config = _config(tmp_path, "driving", dataset_yaml, checkpoint)
    config = config.model_copy(update={"domain_options": {"conf_threshold": 1.5}})
    graph = build_perception_campaign_graph({"driving": adapter})

    result = graph.invoke(make_initial_state(config))

    assert result["status"] == "failed"
    assert "conf_threshold must be in [0, 1]" in result["errors"][0]["message"]


def test_dataset_info_identifies_missing_ground_truth_instead_of_inventing_failures(tmp_path: Path):
    dataset_yaml, checkpoint = _dataset(tmp_path, "driving", DRIVING_NAMES, count=1)
    label = tmp_path / "driving" / "labels" / "val" / "sample_0.txt"
    label.unlink()
    adapter = DrivingAdapter(detector_factory=lambda _: EmptyDetector(DRIVING_NAMES))
    result = build_perception_campaign_graph({"driving": adapter}).invoke(
        make_initial_state(_config(tmp_path, "driving", dataset_yaml, checkpoint))
    )

    assert result["dataset_info"]["unlabeled_image_count"] == 1
    assert result["failure_analysis"][0]["status"] == "unavailable_missing_ground_truth"
    assert result["adjudications"][0]["status"] == "skipped"


def test_only_confirmed_non_review_cases_reach_existing_hard_case_store(tmp_path: Path):
    dataset_yaml, checkpoint = _dataset(tmp_path, "driving", DRIVING_NAMES, count=1)

    class ConfirmingJudge:
        adjudicator = object()

        def evaluate(self, image, predictions, ground_truth, image_id=None):
            return {
                "image_id": image_id,
                "image_path": str(image),
                "status": "verified_failure",
                "failure_types": ["missed_detection"],
                "failure_counts": {"missed_detection": 1},
                "matches": [],
                "failures": [{
                    "error_type": "missed_detection",
                    "prediction_indices": [],
                    "ground_truth_indices": [0],
                    "iou": None,
                    "details": "No prediction matched this ground-truth object.",
                }],
                "matching_config": {},
                "requires_human_review": False,
                "vlm_adjudication": {
                    "status": "verified_failure",
                    "provider": "test",
                    "model": "fake",
                    "annotation_issue": False,
                    "requires_human_review": False,
                    "decisions": [{
                        "failure_index": 0,
                        "decision": "confirmed",
                        "reason": "The annotated object is visible and has no corresponding prediction.",
                    }],
                },
            }

    store = HardCaseStore(tmp_path / "hard_cases")
    adapter = DrivingAdapter(
        detector_factory=lambda _: EmptyDetector(DRIVING_NAMES),
        judge=ConfirmingJudge(),
        hard_case_store=store,
    )
    config = _config(tmp_path, "driving", dataset_yaml, checkpoint)

    result = build_perception_campaign_graph({"driving": adapter}).invoke(make_initial_state(config))

    assert result["hard_case_results"][0]["status"] == "stored"
    saved = store.list_cases(domain="driving")
    assert len(saved) == 1
    assert saved[0].annotation["metadata"]["human_annotation_approved"] is False


def test_all_policies_run_through_shared_campaign_graph(tmp_path: Path):
    adapters, _, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)

    config = _config(
        tmp_path,
        "driving",
        driving_yaml,
        driving_pt,
        campaign_id="three-policy-comparison",
        transforms=["fog", "rain"],
        iterations=2,
    )

    output_path = tmp_path / "policy_comparison.json"

    result = run_policy_orchestration_comparison(
        config,
        adapters,
        output_path=output_path,
    )

    assert set(result["policy_arms"]) == {
        "fixed",
        "random",
        "adaptive",
    }

    assert output_path.is_file()

    for policy_name, arm in result["policy_arms"].items():
        assert arm["status"] == "completed"
        assert arm["selection_policy"] == policy_name
        assert arm["campaign_id"] == (
            f"three-policy-comparison-{policy_name}"
        )

        assert arm["iterations_completed"] == 2
        assert len(arm["policy_decisions"]) == 1

        decision = arm["policy_decisions"][0]

        assert decision["policy_name"] == policy_name
        assert decision["iteration"] == 2
        assert decision["selected_transformation"] in config.transformations

        assert (
            arm["final_report"]["selection_policy"] == policy_name
        )


@pytest.mark.parametrize("policy_name", ["fixed", "random", "adaptive"])
def test_interrupted_campaign_resumes_with_identical_policy_trace(
    tmp_path: Path,
    policy_name: str,
):
    adapters, _, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)

    
    driving_images = tmp_path / "driving_data" / "images" / "val"
    driving_labels = tmp_path / "driving_data" / "labels" / "val"

    for index in (2, 3):
        image_path = driving_images / f"sample_{index}.png"
        label_path = driving_labels / f"sample_{index}.txt"

        Image.new("RGB", (64, 64), color=(index * 40, 100, 150)).save(
            image_path
        )
        label_path.write_text(
            "0 0.5 0.5 0.25 0.25\n",
            encoding="utf-8",
        )

    # Reference: uninterrupted execution.
    reference_config = _config(
        tmp_path / "reference",
        "driving",
        driving_yaml,
        driving_pt,
        campaign_id=f"resume-{policy_name}",
        transforms=["fog", "rain"],
        iterations=3,
    ).model_copy(update={"selection_policy": policy_name})

    reference_graph = build_perception_campaign_graph(adapters)
    reference = reference_graph.invoke(
        make_initial_state(reference_config)
    )

    print("REFERENCE ERRORS:", reference.get("errors"))
    print("REFERENCE STAGE STATUS:", reference.get("stage_status"))
    print("REFERENCE HISTORY:", reference.get("history"))

    assert reference["status"] == "completed", (
        f"Reference run failed for {policy_name!r}.\n"
        f"Errors: {reference.get('errors')}\n"
        f"Stage status: {reference.get('stage_status')}"
    )

    # Experiment: execute only until iteration 1 has been persisted.
    interrupted_config = reference_config.model_copy(
        update={"output_dir": str(tmp_path / "interrupted" / "artifacts")}
    )

    interrupted_graph = build_perception_campaign_graph(adapters)

    stream = interrupted_graph.stream(
        make_initial_state(interrupted_config),
        stream_mode="updates",
    )

    stopped_after_first_iteration = False
    try:
        for event in stream:
            if "summarize_iteration" in event:
                stopped_after_first_iteration = True
                break
    finally:
        # Close the generator at the iteration boundary so no later graph
        # nodes execute after the simulated interruption.
        stream.close()

    assert stopped_after_first_iteration

    history_path = (
        Path(interrupted_config.output_dir)
        / interrupted_config.campaign_id
        / "metadata"
        / "campaign_history.json"
    )

    persisted = json.loads(history_path.read_text(encoding="utf-8"))

    assert [item["iteration"] for item in persisted["iterations"]] == [1]
    assert isinstance(persisted["iterations"][0].get("policy_decision"), dict)

    # Resume using the same campaign configuration.
    resumed = interrupted_graph.invoke(
        make_initial_state(interrupted_config)
    )

    assert resumed["status"] == "completed", (
        f"Resume failed for {policy_name!r}.\n"
        f"Errors: {resumed.get('errors')}\n"
        f"Stage status: {resumed.get('stage_status')}\n"
        f"History: {resumed.get('history')}"
    )
    assert len(resumed["history"]) == 3

    # policy_decisions contains PolicyDecision dictionaries directly.
    reference_trace = [
        (item["selected_transformation"], item["severity"])
        for item in reference["policy_decisions"]
    ]

    resumed_trace = [
        (item["selected_transformation"], item["severity"])
        for item in resumed["policy_decisions"]
    ]

    assert resumed_trace == reference_trace

    assert [
        item["iteration"] for item in resumed["history"]
    ] == [1, 2, 3]


def test_policy_comparison_keeps_campaign_artifacts_isolated(tmp_path: Path):
    adapters, _, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)

    config = _config(
        tmp_path,
        "driving",
        driving_yaml,
        driving_pt,
        campaign_id="isolation-check",
        transforms=["fog", "rain"],
        iterations=2,
    )

    result = run_policy_orchestration_comparison(config, adapters)

    campaign_ids = {
        arm["campaign_id"]
        for arm in result["policy_arms"].values()
    }

    assert campaign_ids == {
        "isolation-check-fixed",
        "isolation-check-random",
        "isolation-check-adaptive",
    }

    artifact_dirs = {
        Path(arm["final_report"]["artifact_dir"]).resolve()
        for arm in result["policy_arms"].values()
    }

    assert len(artifact_dirs) == 3

    for arm in result["policy_arms"].values():
        campaign_dir = Path(arm["final_report"]["artifact_dir"])

        assert (
            campaign_dir / "metadata" / "campaign_history.json"
        ).is_file()

        assert (campaign_dir / "final_report.json").is_file()

