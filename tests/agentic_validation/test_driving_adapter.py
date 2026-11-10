from pathlib import Path

import pytest

from src.agent.adapters import DrivingAdapter
from src.agent.orchestration_state import AgentCampaignConfig

from tests.agentic_validation.adapter_fixtures import (
    DRIVING_CLASS_NAMES,
    NormalizedMockDetector,
    make_yolo_fixture,
)


ROOT = Path(__file__).resolve().parents[2]


def _config(
    dataset_config: str,
    checkpoint: str,
    output_dir: str = "artifacts/agentic_validation",
) -> AgentCampaignConfig:
    return AgentCampaignConfig(
        campaign_id="driving-adapter-validation",
        domain="driving",
        dataset_config=dataset_config,
        dataset_split="val",
        transformations=["fog", "rain", "glare", "low_light", "occlusion"],
        checkpoint_path=checkpoint,
        output_dir=output_dir,
    )


def test_driving_adapter_defaults_match_repository_resources():
    adapter = DrivingAdapter()
    assert adapter.default_config == "configs/domain2_idd.yaml"
    assert adapter.default_checkpoint == "iddaw_yolov8m_baseline/weights/best.pt"
    assert set(adapter.get_available_transformations()) == {
        "fog", "rain", "glare", "low_light", "occlusion"
    }
    assert (ROOT / adapter.default_config).is_file()
    assert (ROOT / adapter.default_checkpoint).is_file()


def test_driving_adapter_reads_real_config_and_dataset_when_installed():
    adapter = DrivingAdapter()
    config = _config(adapter.default_config, adapter.default_checkpoint)
    try:
        info = adapter.get_dataset_info(config)
    except FileNotFoundError as exc:
        pytest.skip(f"IDD-AW configured split is unavailable: {exc}")

    assert info["domain"] == "driving"
    assert Path(info["dataset_config"]).name == "domain2_idd.yaml"
    assert info["class_names"] == {
        str(key): value for key, value in {
            0: "car", 1: "motorcycle", 2: "rider", 3: "person",
            4: "bus", 5: "truck", 6: "auto_rickshaw",
        }.items()
    }
    assert info["image_count"] > 0
    assert Path(info["checkpoint_path"]).is_file()


def test_driving_adapter_validates_transformations_and_normalizes_inference(tmp_path: Path):
    config_path, checkpoint, source, generated = make_yolo_fixture(
        tmp_path, "driving", DRIVING_CLASS_NAMES
    )
    adapter = DrivingAdapter(
        detector_factory=lambda path, **kwargs: NormalizedMockDetector(DRIVING_CLASS_NAMES)
    )
    config = _config(str(config_path), str(checkpoint), str(tmp_path / "artifacts"))
    info = adapter.validate_config(config)
    detector = adapter.load_detector(config, info)
    scenario = {
        "domain": "driving",
        "iteration": 1,
        "source_image": str(source),
        "generated_image": str(generated),
    }

    results = adapter.run_inference(detector, [scenario])

    assert info["split"] == "val"
    assert len(results) == 1
    for key in ("source_detections", "transformed_detections"):
        detection = results[0][key][0]
        assert detection["class_id"] == 0
        assert detection["class_name"] == "car"
        assert detection["bbox_normalized"] == [0.5, 0.5, 0.5, 0.5]
        assert len(detection["bbox_xyxy"]) == 4


def test_driving_adapter_rejects_pcb_only_transform(tmp_path: Path):
    config_path, checkpoint, _, _ = make_yolo_fixture(
        tmp_path, "driving", DRIVING_CLASS_NAMES
    )
    adapter = DrivingAdapter()
    config = _config(str(config_path), str(checkpoint), str(tmp_path / "artifacts")).model_copy(
        update={"transformations": ["lighting_variations"]}
    )
    with pytest.raises(ValueError, match="Unsupported driving transformation"):
        adapter.validate_config(config)
