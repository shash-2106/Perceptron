from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.agent.adapters import PCBAdapter
from src.agent.orchestration_state import AgentCampaignConfig
from src.perception.detector import YOLODetector

from tests.agentic_validation.adapter_fixtures import (
    NormalizedMockDetector,
    PCB_CLASS_NAMES,
    make_yolo_fixture,
)


ROOT = Path(__file__).resolve().parents[2]


def _config(
    dataset_config: str,
    checkpoint: str,
    output_dir: str = "artifacts/agentic_validation",
) -> AgentCampaignConfig:
    return AgentCampaignConfig(
        campaign_id="pcb-adapter-validation",
        domain="pcb",
        dataset_config=dataset_config,
        dataset_split="val",
        transformations=["lighting_variations", "reflections", "blur", "occlusion"],
        checkpoint_path=checkpoint,
        output_dir=output_dir,
    )


def test_pcb_adapter_defaults_match_repository_resources():
    adapter = PCBAdapter()
    assert adapter.default_config == "configs/domain1_pcb.yaml"
    assert adapter.default_checkpoint == "experiments/domain1_pcb/best.pt"
    assert set(adapter.get_available_transformations()) == {
        "lighting_variations", "reflections", "blur", "occlusion"
    }
    assert (ROOT / adapter.default_config).is_file()
    assert (ROOT / adapter.default_checkpoint).is_file()


def test_pcb_adapter_reads_real_config_and_reports_dataset_availability():
    adapter = PCBAdapter()
    config = _config(adapter.default_config, adapter.default_checkpoint)
    try:
        info = adapter.get_dataset_info(config)
    except FileNotFoundError as exc:
        pytest.skip(f"PCB configured dataset split is unavailable: {exc}")

    assert info["domain"] == "pcb"
    assert info["class_names"] == {
        str(key): value for key, value in {
            0: "Open", 1: "Short", 2: "Mousebite",
            3: "Spur", 4: "Missing-hole", 5: "Copper",
        }.items()
    }
    assert info["image_count"] > 0


def test_pcb_validation_split_is_not_substituted_with_test(tmp_path: Path):
    root = tmp_path / "pcb_dataset"
    test_images = root / "images" / "test"
    test_images.mkdir(parents=True)
    assert cv2.imwrite(str(test_images / "test.png"), np.zeros((32, 48, 3), dtype=np.uint8))
    config_path = tmp_path / "pcb.yaml"
    config_path.write_text(
        yaml.safe_dump({
            "path": str(root),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": 6,
            "names": PCB_CLASS_NAMES,
        }),
        encoding="utf-8",
    )
    adapter = PCBAdapter()
    validation_config = _config(
        str(config_path), adapter.default_checkpoint, str(tmp_path / "artifacts")
    )

    with pytest.raises(FileNotFoundError) as error:
        adapter.get_dataset_info(validation_config)
    assert str(root / "images" / "val") in str(error.value)

    diagnostic_config = validation_config.model_copy(update={"dataset_split": "test"})
    test_info = adapter.get_dataset_info(diagnostic_config)
    assert test_info["split"] == "test"
    assert test_info["image_count"] == 1
    assert test_info["label_count"] == 0
    assert test_info["unlabeled_image_count"] == 1


def test_pcb_best_checkpoint_loads_with_dataset_class_mapping(tmp_path: Path):
    config_path, _, _, _ = make_yolo_fixture(tmp_path, "pcb", PCB_CLASS_NAMES)
    adapter = PCBAdapter()
    config = _config(
        str(config_path), adapter.default_checkpoint, str(tmp_path / "artifacts")
    ).model_copy(update={"checkpoint_path": None})

    dataset_info = adapter.validate_config(config)
    detector = adapter.load_detector(config, dataset_info)

    assert Path(dataset_info["checkpoint_path"]) == (ROOT / adapter.default_checkpoint).resolve()
    assert isinstance(detector, YOLODetector)
    assert detector.names == PCB_CLASS_NAMES


def test_pcb_image_discovery_and_missing_annotations_are_explicit(tmp_path: Path):
    config_path, checkpoint, source, generated = make_yolo_fixture(
        tmp_path, "pcb", PCB_CLASS_NAMES
    )
    assert cv2.imwrite(
        str(source.parent / "unlabeled.webp"), np.zeros((32, 48, 3), dtype=np.uint8)
    )
    (source.parent.parent.parent / "labels" / "val" / "source.txt").unlink()
    adapter = PCBAdapter(
        detector_factory=lambda path, **kwargs: NormalizedMockDetector(PCB_CLASS_NAMES)
    )
    config = _config(str(config_path), str(checkpoint), str(tmp_path / "artifacts"))
    dataset_info = adapter.validate_config(config)

    scenarios = [{
        "domain": "pcb",
        "iteration": 1,
        "source_image": str(source),
        "generated_image": str(generated),
        "source_label": None,
        "annotation_status": "unavailable",
    }]
    detections = adapter.run_inference(adapter.load_detector(config, dataset_info), scenarios)
    analyses = adapter.analyze_failures(scenarios, detections, dataset_info)
    evaluation = adapter.evaluate_results(analyses)

    assert dataset_info["image_count"] == 2
    assert dataset_info["label_count"] == 0
    assert dataset_info["unlabeled_image_count"] == 2
    assert analyses[0]["status"] == "unavailable_missing_ground_truth"
    assert analyses[0]["ground_truth"] is None
    assert evaluation["status"] == "unavailable"
    assert evaluation["unlabeled_samples"] == 1


def test_pcb_adapter_uses_dataset_checkpoint_transforms_and_detection_contract(tmp_path: Path):
    config_path, checkpoint, source, generated = make_yolo_fixture(
        tmp_path, "pcb", PCB_CLASS_NAMES
    )
    adapter = PCBAdapter(
        detector_factory=lambda path, **kwargs: NormalizedMockDetector(PCB_CLASS_NAMES)
    )
    config = _config(str(config_path), str(checkpoint), str(tmp_path / "artifacts"))
    info = adapter.validate_config(config)
    detector = adapter.load_detector(config, info)
    results = adapter.run_inference(detector, [{
        "domain": "pcb",
        "iteration": 1,
        "source_image": str(source),
        "generated_image": str(generated),
    }])

    assert Path(info["split_path"]).parts[-2:] == ("images", "val")
    assert info["checkpoint_path"] == str(checkpoint.resolve())
    assert set(adapter.get_available_transformations()).issuperset(config.transformations)
    assert results[0]["source_detections"][0]["class_name"] == "Open"
    assert results[0]["transformed_detections"][0]["bbox_normalized"] == [.5, .5, .5, .5]


def test_pcb_adapter_rejects_driving_only_transform(tmp_path: Path):
    config_path, checkpoint, _, _ = make_yolo_fixture(
        tmp_path, "pcb", PCB_CLASS_NAMES
    )
    config = _config(str(config_path), str(checkpoint), str(tmp_path / "artifacts")).model_copy(
        update={"transformations": ["fog"]}
    )
    with pytest.raises(ValueError, match="Unsupported pcb transformation"):
        PCBAdapter().validate_config(config)
