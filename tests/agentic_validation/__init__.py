"""Test-only adapters and fixtures for the agentic validation suite."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.agent.adapters.base import DomainAdapter
from src.agent.orchestration_state import AgentCampaignConfig


INDUSTRIAL_DOMAIN = "industrial_inspection"
INDUSTRIAL_TRANSFORMATION = "surface_glare"
INDUSTRIAL_CLASSES = {"0": "surface_defect"}


class MockDetectionModel:
    """Tiny deterministic detector with the repository's normalized box API."""

    def __init__(self) -> None:
        self.names = {0: "surface_defect"}

    def predict(self, image_path: str) -> list[dict[str, Any]]:
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Mock detector cannot read image: {image_path}")
        height, width = image.shape[:2]
        return [{
            "class_id": 0,
            "class_name": "surface_defect",
            "confidence": 0.9,
            "bbox_xyxy": [width * 0.25, height * 0.25, width * 0.75, height * 0.75],
            "bbox_normalized": [0.5, 0.5, 0.5, 0.5],
        }]


class MockScenarioGenerator:
    """Apply a deterministic lightweight image edit into the campaign artifact directory."""

    def generate(
        self,
        source: Path,
        destination: Path,
        transformation: str,
    ) -> None:
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Mock generator cannot read image: {source}")
        edited = cv2.convertScaleAbs(image, alpha=1.0, beta=32)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), edited):
            raise OSError(f"Could not write generated image: {destination}")


class IndustrialInspectionAdapter(DomainAdapter):
    """Test-only third domain proving adapter injection without production registration."""

    domain = INDUSTRIAL_DOMAIN

    def __init__(self, dataset_config: Path, *, fail_at: str | None = None) -> None:
        self.dataset_config = dataset_config
        self.fail_at = fail_at
        self.detector = MockDetectionModel()
        self.generator = MockScenarioGenerator()
        self.calls: list[str] = []

    def _fail_if(self, stage: str) -> None:
        if self.fail_at == stage:
            raise RuntimeError(f"test failure at {stage}")

    def validate_config(self, config: AgentCampaignConfig) -> dict[str, Any]:
        self.calls.append("validate_config")
        self._fail_if("validate_configuration")
        if config.domain != self.domain:
            raise ValueError(f"Expected {self.domain}, got {config.domain}")
        if config.dataset_config != str(self.dataset_config):
            raise ValueError("Adapter received another domain's dataset config")
        unsupported = set(config.transformations) - set(self.get_available_transformations())
        if unsupported:
            raise ValueError(f"Unsupported industrial transformation(s): {sorted(unsupported)}")
        return self.get_dataset_info(config)

    def get_dataset_info(self, config: AgentCampaignConfig) -> dict[str, Any]:
        options = yaml.safe_load(self.dataset_config.read_text(encoding="utf-8"))
        root = Path(options["path"])
        split_path = root / options[config.dataset_split]
        if not split_path.is_dir():
            raise FileNotFoundError(split_path)
        sources = sorted(split_path.glob("*.png"))
        if not sources:
            raise FileNotFoundError(f"No industrial samples in {split_path}")
        return {
            "domain": self.domain,
            "dataset_config": str(self.dataset_config),
            "split_path": str(split_path),
            "image_paths": [str(path.resolve()) for path in sources],
            "class_names": INDUSTRIAL_CLASSES,
            "image_count": len(sources),
        }

    def get_available_transformations(self) -> tuple[str, ...]:
        return (INDUSTRIAL_TRANSFORMATION,)

    def generate_scenarios(
        self, config: AgentCampaignConfig, iteration: int, campaign_dir: Path
    ) -> dict[str, Any]:
        self.calls.append("generate_scenarios")
        self._fail_if("generate_scenarios")
        dataset_info = self.get_dataset_info(config)
        sources = dataset_info["image_paths"]
        scenarios = []
        for transformation_index, transformation in enumerate(config.transformations):
            source = Path(sources[(iteration - 1 + transformation_index) % len(sources)])
            generated = (
                campaign_dir
                / "generated"
                / f"iteration_{iteration:03d}"
                / transformation
                / f"{source.stem}_{transformation}.png"
            )
            self.generator.generate(source, generated, transformation)
            scenarios.append({
                "campaign_id": config.campaign_id,
                "iteration": iteration,
                "domain": self.domain,
                "objective": config.objective,
                "source_image": str(source),
                "generated_image": str(generated.resolve()),
                "transformation": transformation,
                "transformation_parameters": {"brightness_offset": 32},
                "seed": config.seed + iteration,
                "status": "success",
            })
        return {"scenarios": scenarios, "generation_failures": []}

    def load_detector(self, config: AgentCampaignConfig, dataset_info: dict[str, Any]) -> Any:
        self.calls.append("load_detector")
        self._fail_if("load_detector")
        return self.detector

    def run_inference(
        self, detector: MockDetectionModel, scenarios: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        self.calls.append("run_inference")
        self._fail_if("run_inference")
        return [
            {
                "scenario": scenario,
                "source_detections": detector.predict(scenario["source_image"]),
                "transformed_detections": detector.predict(scenario["generated_image"]),
            }
            for scenario in scenarios
        ]

    def analyze_failures(
        self,
        scenarios: list[dict[str, Any]],
        detections: list[dict[str, Any]],
        dataset_info: dict[str, Any],
    ) -> list[dict[str, Any]]:
        self.calls.append("analyze_failures")
        self._fail_if("analyze_failures")
        return [{
            "scenario": item["scenario"],
            "status": "diagnostic_only",
            "source_detection_count": len(item["source_detections"]),
            "transformed_detection_count": len(item["transformed_detections"]),
            "ground_truth_status": "not_configured_for_mock_domain",
        } for item in detections]

    def adjudicate_failures(self, analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.calls.append("adjudicate_failures")
        self._fail_if("vlm_adjudication")
        return [{
            "scenario": analysis["scenario"],
            "status": "skipped",
            "adjudication_status": "not_configured",
            "reason": "The third-domain fixture does not configure a VLM.",
            "requires_human_review": True,
        } for analysis in analyses]

    def persist_hard_cases(
        self, config: AgentCampaignConfig, adjudications: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        self.calls.append("persist_hard_cases")
        self._fail_if("persist_hard_cases")
        return [{
            "status": "skipped",
            "reason": "No VLM-verified failure was supplied.",
        } for _ in adjudications]

    def evaluate_results(self, analyses: list[dict[str, Any]]) -> dict[str, Any]:
        self.calls.append("evaluate_results")
        self._fail_if("evaluate_results")
        return {
            "status": "diagnostic_only",
            "evaluated_samples": len(analyses),
            "domain": self.domain,
        }


def create_industrial_fixture(tmp_path: Path, *, image_count: int = 3) -> tuple[Path, list[Path]]:
    """Create isolated dataset/config/checkpoint-like fixture files under tmp_path."""
    root = tmp_path / "industrial_dataset"
    split = root / "images" / "val"
    split.mkdir(parents=True)
    images = []
    for index in range(image_count):
        image_path = split / f"board_{index}.png"
        image = np.full((48, 64, 3), 80 + index * 20, dtype=np.uint8)
        cv2.rectangle(image, (16, 12), (48, 36), (30, 180, 90), -1)
        if not cv2.imwrite(str(image_path), image):
            raise OSError(f"Could not create fixture image: {image_path}")
        images.append(image_path)
    config_path = tmp_path / "industrial_inspection.yaml"
    config_path.write_text(
        yaml.safe_dump({
            "path": str(root),
            "val": "images/val",
            "names": {0: "surface_defect"},
        }),
        encoding="utf-8",
    )
    return config_path, images


def create_industrial_config(
    tmp_path: Path,
    dataset_config: Path,
    *,
    campaign_id: str = "industrial-validation",
    iterations: int = 1,
    transformations: list[str] | None = None,
) -> AgentCampaignConfig:
    return AgentCampaignConfig(
        campaign_id=campaign_id,
        domain=INDUSTRIAL_DOMAIN,
        objective="discover_failures",
        max_iterations=iterations,
        dataset_config=str(dataset_config),
        dataset_split="val",
        transformations=transformations or [INDUSTRIAL_TRANSFORMATION],
        images_per_iteration=1,
        seed=42,
        output_dir=str(tmp_path / "artifacts"),
    )
