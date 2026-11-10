"""Shared adapter contract and YOLO dataset implementation for campaign domains."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import cv2
import yaml

from src.agent.adaptive_policy import aggregate_paired_evidence
from src.agent.orchestration_state import AgentCampaignConfig
from src.generation.core_generator import CampaignConfig as GeneratorConfig
from src.generation.core_generator import CoreGenerator
from src.perception.detector import YOLODetector
from src.perception.judge import GroqVLMAdjudicator, VLMJudge
from src.perception.matching import match_detections
from src.storage.hard_case_store import HardCaseStore


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class DomainAdapter(ABC):
    """Contract consumed by the shared LangGraph; adapters own all domain policy."""

    domain: str

    @abstractmethod
    def validate_config(self, config: AgentCampaignConfig) -> dict[str, Any]:
        """Validate dataset, transforms and model configuration; return dataset metadata."""

    @abstractmethod
    def get_dataset_info(self, config: AgentCampaignConfig) -> dict[str, Any]:
        """Return JSON-safe paths and class metadata for the selected dataset split."""

    @abstractmethod
    def get_available_transformations(self) -> tuple[str, ...]:
        """Return transformations supported for this domain."""

    @abstractmethod
    def generate_scenarios(
        self, config: AgentCampaignConfig, iteration: int, campaign_dir: Path
    ) -> dict[str, Any]:
        """Generate stress samples using the existing CoreGenerator."""

    @abstractmethod
    def load_detector(self, config: AgentCampaignConfig, dataset_info: dict[str, Any]) -> Any:
        """Load and validate the detector against this domain's class mapping."""

    @abstractmethod
    def run_inference(
        self, detector: Any, scenarios: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Run paired source/transformed inference and normalize outputs."""

    @abstractmethod
    def analyze_failures(
        self,
        scenarios: list[dict[str, Any]],
        detections: list[dict[str, Any]],
        dataset_info: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Analyze detections only where valid ground truth is available."""

    @abstractmethod
    def adjudicate_failures(self, analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Optionally adjudicate candidate failures with a configured VLM."""

    @abstractmethod
    def persist_hard_cases(
        self, config: AgentCampaignConfig, adjudications: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Persist only confirmed, storage-eligible cases."""

    @abstractmethod
    def evaluate_results(self, analyses: list[dict[str, Any]]) -> dict[str, Any]:
        """Return comparable paired diagnostic results without claiming model improvement."""


class YoloDomainAdapter(DomainAdapter):
    """Common YOLO/IDD-style dataset handling; subclasses supply domain resources."""

    domain = ""
    default_checkpoint = ""
    default_config = ""
    default_transformations: tuple[str, ...] = ()
    transformations: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        detector_factory: Callable[[str], Any] = YOLODetector,
        judge: VLMJudge | None = None,
        hard_case_store: HardCaseStore | None = None,
    ) -> None:
        self.detector_factory = detector_factory
        self.judge = judge or VLMJudge()
        self.hard_case_store = hard_case_store
        self._generators: dict[str, CoreGenerator] = {}

    def get_available_transformations(self) -> tuple[str, ...]:
        return self.transformations

    @staticmethod
    def _resolve_path(path: str | Path, *, relative_to: Path = PROJECT_ROOT) -> Path:
        result = Path(path).expanduser()
        return (result if result.is_absolute() else relative_to / result).resolve()

    def get_dataset_info(self, config: AgentCampaignConfig) -> dict[str, Any]:
        dataset_config_path = self._resolve_path(config.dataset_config)
        if not dataset_config_path.is_file():
            raise FileNotFoundError(f"Dataset configuration does not exist: {dataset_config_path}")
        try:
            options = yaml.safe_load(dataset_config_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"Could not read dataset configuration {dataset_config_path}: {exc}") from exc
        if not isinstance(options, dict):
            raise ValueError(f"Dataset configuration must contain a YAML mapping: {dataset_config_path}")

        dataset_root_value = options.get("path")
        split_value = options.get(config.dataset_split)
        if not isinstance(dataset_root_value, str) or not dataset_root_value.strip():
            raise ValueError(f"Dataset configuration is missing a valid 'path': {dataset_config_path}")
        if not isinstance(split_value, str) or not split_value.strip():
            raise ValueError(
                f"Dataset configuration {dataset_config_path} has no split {config.dataset_split!r}"
            )

        dataset_root = self._resolve_path(dataset_root_value)
        split_path = self._resolve_path(split_value, relative_to=dataset_root)
        if not split_path.is_dir():
            raise FileNotFoundError(
                f"{self.domain} dataset split directory does not exist: {split_path}"
            )

        names = options.get("names", {})
        if isinstance(names, list):
            class_names = {index: str(name) for index, name in enumerate(names)}
        elif isinstance(names, dict):
            class_names = {int(index): str(name) for index, name in names.items()}
        else:
            raise ValueError(f"Dataset class names must be a list or mapping: {dataset_config_path}")
        if not class_names:
            raise ValueError(f"Dataset configuration has no class names: {dataset_config_path}")

        image_paths = [
            path.resolve()
            for path in sorted(split_path.rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
        if not image_paths:
            raise FileNotFoundError(f"No images found in {self.domain} split: {split_path}")
        label_dir = self._label_directory(split_path)
        label_paths = {}
        for image in image_paths:
            label = self._label_path(image, split_path, label_dir)
            if label.is_file():
                label_paths[str(image)] = str(label.resolve())

        checkpoint = self._resolve_path(
            config.checkpoint_path or self.default_checkpoint
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"{self.domain} detector checkpoint does not exist: {checkpoint}")

        return {
            "domain": self.domain,
            "dataset_config": str(dataset_config_path),
            "dataset_root": str(dataset_root),
            "split": config.dataset_split,
            "split_path": str(split_path),
            "image_count": len(image_paths),
            "label_count": len(label_paths),
            "unlabeled_image_count": len(image_paths) - len(label_paths),
            "class_names": {str(key): value for key, value in class_names.items()},
            "checkpoint_path": str(checkpoint),
            "label_dir": str(label_dir),
        }

    def _label_directory(self, split_path: Path) -> Path:
        parts = list(split_path.parts)
        if "images" not in parts:
            raise ValueError(f"YOLO dataset image split must contain an 'images' directory: {split_path}")
        parts[parts.index("images")] = "labels"
        return Path(*parts)

    def _label_path(self, image: Path, split_path: Path, label_dir: Path) -> Path:
        try:
            relative = image.relative_to(split_path)
        except ValueError:
            return label_dir / image.with_suffix(".txt").name
        return (label_dir / relative).with_suffix(".txt")

    def validate_config(self, config: AgentCampaignConfig) -> dict[str, Any]:
        if config.domain != self.domain:
            raise ValueError(f"{type(self).__name__} cannot handle domain {config.domain!r}")
        unsupported = sorted(set(config.transformations) - set(self.transformations))
        if unsupported:
            raise ValueError(
                f"Unsupported {self.domain} transformation(s): {', '.join(unsupported)}. "
                f"Available: {', '.join(self.transformations)}"
            )
        option_names = {"conf_threshold", "iou_threshold", "device"}
        unknown_options = sorted(set(config.domain_options) - option_names)
        if unknown_options:
            raise ValueError(
                f"Unsupported {self.domain} detector option(s): {', '.join(unknown_options)}"
            )
        for option_name in ("conf_threshold", "iou_threshold"):
            option_value = config.domain_options.get(option_name)
            if option_value is not None and (
                isinstance(option_value, bool)
                or not isinstance(option_value, (int, float))
                or not 0 <= option_value <= 1
            ):
                raise ValueError(f"domain_options.{option_name} must be in [0, 1]")
        device = config.domain_options.get("device")
        if device is not None and (not isinstance(device, str) or not device.strip()):
            raise ValueError("domain_options.device must be a non-empty string")
        dataset_info = self.get_dataset_info(config)
        generator_config = GeneratorConfig(
            campaign_id=config.campaign_id,
            domain=config.domain,
            objective=config.objective,
            max_iterations=config.max_iterations,
            dataset_config=dataset_info["dataset_config"],
            dataset_split=config.dataset_split,
            transformations=config.transformations,
            images_per_iteration=config.images_per_iteration,
            seed=config.seed,
            severity=config.severity,
            output_dir=config.output_dir,
        )
        generator_config.output_dir = Path(config.output_dir)
        self._generators[config.campaign_id] = CoreGenerator(generator_config)
        return dataset_info

    def generate_scenarios(
        self, config: AgentCampaignConfig, iteration: int, campaign_dir: Path
    ) -> dict[str, Any]:
        generator = self._generators.get(config.campaign_id)
        if generator is None:
            raise RuntimeError("Adapter was not validated for this campaign")
        result = generator.generate_iteration(
            iteration,
            transformations=config.transformations,
            severity=config.severity,
        )
        failures = [item.model_dump(mode="json") for item in result.errors]
        if not result.generated_samples:
            detail = "; ".join(error["reason"] for error in failures) or "No scenarios were generated"
            raise RuntimeError(detail)
        scenarios = [item.model_dump(mode="json") for item in result.generated_samples]
        for scenario in scenarios:
            scenario["source_label"] = None
            image = Path(scenario["source_image"])
            label = self._label_path(
                image,
                Path(generator.split_path),
                Path(self._label_directory(Path(generator.split_path))),
            )
            if label.is_file():
                scenario["source_label"] = str(label.resolve())
                scenario["annotation_status"] = "inherited_needs_visual_review"
            else:
                scenario["annotation_status"] = "unavailable"
        return {
            "scenarios": scenarios,
            "generation_failures": failures,
            "output_dir": result.output_dir,
            "selected_source_count": result.source_images_selected,
        }

    def load_detector(self, config: AgentCampaignConfig, dataset_info: dict[str, Any]) -> Any:
        detector_options = {
            key: value
            for key, value in config.domain_options.items()
            if key in {"conf_threshold", "iou_threshold", "device"}
        }
        detector = self.detector_factory(dataset_info["checkpoint_path"], **detector_options)
        expected = {int(key): str(value) for key, value in dataset_info["class_names"].items()}
        actual_names = detector.names
        actual = (
            {int(key): str(value) for key, value in actual_names.items()}
            if isinstance(actual_names, dict)
            else {index: str(value) for index, value in enumerate(actual_names)}
        )
        if actual != expected:
            raise ValueError(
                f"{self.domain} checkpoint class mapping {actual} does not match dataset mapping {expected}"
            )
        return detector

    def run_inference(
        self, detector: Any, scenarios: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        results = []
        for scenario in scenarios:
            source_detections = detector.predict(scenario["source_image"])
            transformed_detections = detector.predict(scenario["generated_image"])
            results.append({
                "scenario": scenario,
                "source_detections": source_detections,
                "transformed_detections": transformed_detections,
            })
        return results

    def _load_ground_truth(
        self, scenario: dict[str, Any], dataset_info: dict[str, Any]
    ) -> list[dict[str, Any]] | None:
        label_path = scenario.get("source_label")
        if not label_path or not Path(label_path).is_file():
            return None
        image = cv2.imread(scenario["source_image"], cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read labeled source image: {scenario['source_image']}")
        height, width = image.shape[:2]
        class_ids = {int(key) for key in dataset_info["class_names"]}
        ground_truth = []
        for line_number, line in enumerate(Path(label_path).read_text(encoding="utf-8").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"Invalid YOLO label at {label_path}:{line_number}")
            class_id = int(fields[0])
            cx, cy, box_width, box_height = map(float, fields[1:])
            if class_id not in class_ids or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < box_width <= 1 and 0 < box_height <= 1):
                raise ValueError(f"Invalid YOLO annotation at {label_path}:{line_number}")
            ground_truth.append({
                "class_id": class_id,
                "class_name": dataset_info["class_names"][str(class_id)],
                "bbox_xyxy": [
                    (cx - box_width / 2) * width,
                    (cy - box_height / 2) * height,
                    (cx + box_width / 2) * width,
                    (cy + box_height / 2) * height,
                ],
            })
        return ground_truth

    def analyze_failures(
        self,
        scenarios: list[dict[str, Any]],
        detections: list[dict[str, Any]],
        dataset_info: dict[str, Any],
    ) -> list[dict[str, Any]]:
        analyses = []
        for item in detections:
            scenario = item["scenario"]
            ground_truth = self._load_ground_truth(scenario, dataset_info)
            if ground_truth is None:
                analyses.append({
                    "scenario": scenario,
                    "status": "unavailable_missing_ground_truth",
                    "reason": "No paired YOLO label exists; failure status cannot be inferred from predictions alone.",
                    "ground_truth": None,
                    "source_analysis": None,
                    "transformed_analysis": None,
                })
                continue
            analyses.append({
                "scenario": scenario,
                "status": "candidate_analysis",
                "ground_truth": ground_truth,
                "source_analysis": match_detections(item["source_detections"], ground_truth),
                "transformed_analysis": match_detections(item["transformed_detections"], ground_truth),
                "source_detections": item["source_detections"],
                "transformed_detections": item["transformed_detections"],
                "annotation_status": scenario.get("annotation_status", "unavailable"),
            })
        return analyses

    def adjudicate_failures(self, analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results = []
        for analysis in analyses:
            if analysis["status"] == "unavailable_missing_ground_truth":
                results.append({
                    "scenario": analysis["scenario"],
                    "status": "skipped",
                    "reason": analysis["reason"],
                    "requires_human_review": True,
                    "ground_truth": None,
                })
                continue
            transformed = analysis["transformed_analysis"]
            if not transformed["is_failure"]:
                results.append({
                    "scenario": analysis["scenario"],
                    "status": "no_failure_detected",
                    "failure_types": [],
                    "requires_human_review": False,
                    "vlm_adjudication": None,
                    "ground_truth": analysis["ground_truth"],
                    "predictions": analysis["transformed_detections"],
                })
                continue
            judgment = self.judge.evaluate(
                image=analysis["scenario"]["generated_image"],
                predictions=analysis["transformed_detections"],
                ground_truth=analysis["ground_truth"],
                image_id=Path(analysis["scenario"]["generated_image"]).stem,
            )
            if judgment.get("vlm_adjudication") is None:
                judgment["adjudication_status"] = "not_configured"
                judgment["adjudication_note"] = (
                    "Deterministic matching identified a candidate failure; no VLM adjudicator is configured."
                )
            results.append({
                **judgment,
                "scenario": analysis["scenario"],
                "ground_truth": analysis["ground_truth"],
                "predictions": analysis["transformed_detections"],
            })
        return results

    def persist_hard_cases(
        self, config: AgentCampaignConfig, adjudications: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        records = []
        for result in adjudications:
            if (
                result.get("status") != "verified_failure"
                or result.get("requires_human_review")
                or not self.hard_case_store
            ):
                records.append({
                    "scenario": result.get("scenario", {}).get("generated_image"),
                    "status": "skipped",
                    "reason": "hard_case_store_unavailable" if self.hard_case_store is None
                    else "failure_not_vlm_confirmed_or_requires_human_review",
                })
                continue
            ground_truth = result.get("ground_truth")
            if ground_truth is None:
                records.append({
                    "scenario": result["scenario"]["generated_image"],
                    "status": "skipped",
                    "reason": "ground_truth_unavailable",
                })
                continue
            stored = self.hard_case_store.save_case(
                result=result,
                image_path=result["scenario"]["generated_image"],
                predictions=result["predictions"],
                ground_truth=ground_truth,
                domain=self.domain,
                model_version=str(config.checkpoint_path or self.default_checkpoint),
                tags=[
                    self.domain,
                    result["scenario"]["transformation"],
                    *result.get("failure_types", []),
                ],
                metadata={
                    "campaign_id": config.campaign_id,
                    "iteration": result["scenario"]["iteration"],
                    "annotation_status": "inherited_needs_visual_review",
                    "human_annotation_approved": False,
                },
            )
            records.append({"case_id": stored.case_id, "status": "stored"})
        return records

    def evaluate_results(self, analyses: list[dict[str, Any]]) -> dict[str, Any]:
        evaluated = [
            item for item in analyses
            if item.get("transformed_analysis") is not None
        ]
        failure_counts: dict[str, int] = {}
        source_failure_count = 0
        transformed_failure_count = 0
        for item in evaluated:
            source = item["source_analysis"]
            transformed = item["transformed_analysis"]
            source_failure_count += int(source["is_failure"])
            transformed_failure_count += int(transformed["is_failure"])
            for failure_type, count in transformed["failure_counts"].items():
                failure_counts[failure_type] = failure_counts.get(failure_type, 0) + count
        paired_metrics = aggregate_paired_evidence(analyses)
        return {
            "status": "diagnostic_only" if evaluated else "unavailable",
            "evaluated_samples": len(evaluated),
            "unlabeled_samples": len(analyses) - len(evaluated),
            "source_samples_with_candidate_failures": source_failure_count,
            "transformed_samples_with_candidate_failures": transformed_failure_count,
            "transformed_failure_counts": failure_counts,
            "paired_metrics": paired_metrics,
            "annotation_caveat": (
                "Source labels are inherited by image-space transforms and require visual review. "
                "These paired per-image diagnostics are not mAP, a formal benchmark, or evidence of model improvement."
            ),
        }

    @classmethod
    def with_groq_judge(
        cls,
        *,
        detector_factory: Callable[[str], Any] = YOLODetector,
        hard_case_store: HardCaseStore | None = None,
    ) -> "YoloDomainAdapter":
        judge = VLMJudge(adjudicator=GroqVLMAdjudicator())
        return cls(
            detector_factory=detector_factory,
            judge=judge,
            hard_case_store=hard_case_store,
        )
