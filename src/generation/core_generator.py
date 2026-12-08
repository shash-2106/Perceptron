"""Reusable campaign generator backed by the existing procedural stress engine."""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import cv2
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.generation.procedural import ProceduralScenarioGenerator


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_TRANSFORMATIONS = {
    "driving": {"fog", "rain", "glare", "low_light", "occlusion"},
    "pcb": {"lighting_variations", "reflections", "blur", "occlusion"},
}
_DEFAULT_TRANSFORMATIONS = {
    "driving": ["fog", "rain", "low_light"],
    "pcb": ["lighting_variations", "reflections", "blur"],
}
_TRANSFORMATION_ALIASES = {
    "low light": "low_light",
    "lowlight": "low_light",
    "night glare": "glare",
    "lighting variation": "lighting_variations",
    "lighting variations": "lighting_variations",
    "illumination": "lighting_variations",
    "reflection": "reflections",
}


def _normalise_transformation(value: str) -> str:
    normalised = value.strip().lower().replace("-", " ").replace("_", " ")
    if normalised in _TRANSFORMATION_ALIASES:
        return _TRANSFORMATION_ALIASES[normalised]
    return normalised.replace(" ", "_")


class CampaignConfig(BaseModel):
    """Validated options for one reproducible procedural generation campaign."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    campaign_id: str = Field(default_factory=lambda: f"campaign_{uuid.uuid4().hex[:12]}")
    domain: Literal["driving", "pcb"] = "driving"
    objective: Literal["improve_robustness", "discover_failures"] = "improve_robustness"
    max_iterations: int = Field(default=10, ge=1)
    dataset_config: Path = Path("configs/domain2_idd.yaml")
    dataset_split: str = "train"
    transformations: list[str] = Field(default_factory=lambda: ["fog", "rain", "low_light"])
    images_per_iteration: int = Field(default=1, ge=1)
    seed: int = Field(default=42, ge=0, le=4_294_967_295)
    output_dir: Path = Path("artifacts/campaigns")
    severity: float = Field(default=0.5, ge=0.1, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def set_domain_transformations(cls, values: Any) -> Any:
        if isinstance(values, dict) and "transformations" not in values:
            domain = values.get("domain", "driving")
            values = {**values, "transformations": _DEFAULT_TRANSFORMATIONS.get(domain, [])}
        return values

    @field_validator("campaign_id")
    @classmethod
    def validate_campaign_id(cls, value: str) -> str:
        if not value or not value[0].isalnum() or any(
            not (character.isalnum() or character in "._-") for character in value
        ):
            raise ValueError("campaign_id must be a safe path component using letters, digits, '.', '_' or '-'")
        return value

    @field_validator("dataset_split")
    @classmethod
    def validate_dataset_split(cls, value: str) -> str:
        if not value or value.strip() != value or any(char in value for char in ("/", "\\", "..")):
            raise ValueError("dataset_split must be a non-empty dataset configuration key")
        return value

    @field_validator("transformations", mode="before")
    @classmethod
    def normalise_transformations(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = [item for item in value.split(",") if item.strip()]
        if not isinstance(value, list) or not value:
            raise ValueError("transformations must contain at least one supported transformation")
        if not all(isinstance(item, str) and item.strip() for item in value):
            raise ValueError("each transformation must be a non-empty string")
        return [_normalise_transformation(item) for item in value]

    @model_validator(mode="after")
    def validate_transformations_for_domain(self) -> "CampaignConfig":
        allowed = _TRANSFORMATIONS[self.domain]
        unsupported = sorted(set(self.transformations) - allowed)
        if unsupported:
            raise ValueError(
                f"Unsupported {self.domain} transformation(s): {', '.join(unsupported)}. "
                f"Available: {', '.join(sorted(allowed))}"
            )
        if len(set(self.transformations)) != len(self.transformations):
            raise ValueError("transformations must not contain duplicates")
        return self


class GeneratedSample(BaseModel):
    """Metadata for one successfully generated image."""

    campaign_id: str
    iteration: int
    domain: str
    objective: str
    source_image: str
    generated_image: str
    transformation: str
    transformation_parameters: dict[str, Any]
    seed: int
    campaign_seed: int
    status: Literal["success"] = "success"
    created_at: str


class GenerationFailure(BaseModel):
    """A failed or skipped image-generation operation."""

    source_image: str | None = None
    transformation: str | None = None
    status: str
    reason: str
    seed: int | None = None


class IterationResult(BaseModel):
    """Structured output suitable for use as a future LangGraph node result."""

    campaign_id: str
    iteration: int
    requested_transformations: list[str]
    source_images_selected: int
    successful_images: int
    failures: int
    generated_samples: list[GeneratedSample]
    errors: list[GenerationFailure]
    output_dir: str
    seed: int
    started_at: str
    completed_at: str
    duration_seconds: float


def _resolve_dataset_split(config: CampaignConfig) -> tuple[Path, Path, Path]:
    config_path = config.dataset_config.expanduser()
    if not config_path.is_absolute():
        cwd_candidate = Path.cwd() / config_path
        project_candidate = _PROJECT_ROOT / config_path
        config_path = cwd_candidate if cwd_candidate.is_file() else project_candidate
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise ValueError(f"Dataset configuration does not exist: {config_path}")

    try:
        dataset_options = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not read dataset configuration {config_path}: {exc}") from exc
    if not isinstance(dataset_options, dict):
        raise ValueError(f"Dataset configuration must contain a YAML mapping: {config_path}")

    dataset_path_value = dataset_options.get("path")
    split_value = dataset_options.get(config.dataset_split)
    if not isinstance(dataset_path_value, str) or not dataset_path_value.strip():
        raise ValueError(f"Dataset configuration is missing a valid 'path': {config_path}")
    if not isinstance(split_value, str) or not split_value.strip():
        raise ValueError(
            f"Dataset configuration {config_path} has no valid split {config.dataset_split!r}"
        )

    dataset_root = Path(dataset_path_value).expanduser()
    if not dataset_root.is_absolute():
        local_candidate = config_path.parent / dataset_root
        project_candidate = _PROJECT_ROOT / dataset_root
        dataset_root = local_candidate if local_candidate.is_dir() else project_candidate
    dataset_root = dataset_root.resolve()

    split_path = Path(split_value).expanduser()
    if not split_path.is_absolute():
        split_path = dataset_root / split_path
    split_path = split_path.resolve()
    if not split_path.is_dir():
        raise ValueError(f"Dataset split directory does not exist: {split_path}")
    return config_path, dataset_root, split_path


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as temporary:
            temporary_path = temporary.name
            json.dump(value, temporary, indent=2, ensure_ascii=False)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


class CoreGenerator:
    """Sample dataset images and create adverse-condition images per campaign."""

    def __init__(
        self,
        config: CampaignConfig | dict[str, Any],
        *,
        engine: ProceduralScenarioGenerator | None = None,
    ) -> None:
        self.config = config if isinstance(config, CampaignConfig) else CampaignConfig.model_validate(config)
        self.engine = engine or ProceduralScenarioGenerator()
        self.dataset_config_path, self.dataset_root, self.split_path = _resolve_dataset_split(self.config)
        self.campaign_dir = (self.config.output_dir.expanduser().resolve() / self.config.campaign_id).resolve()
        try:
            self.campaign_dir.relative_to(self.dataset_root)
        except ValueError:
            pass
        else:
            raise ValueError(
                f"Campaign output directory must not be inside the source dataset: {self.campaign_dir}"
            )

        self.generated_root = self.campaign_dir / "generated"
        self.metadata_dir = self.campaign_dir / "metadata"
        self.config_path = self.metadata_dir / "campaign_config.json"
        self.history_path = self.metadata_dir / "generation_history.json"
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self._history = self._load_history()
        self._valid_images: list[Path] = []
        self._invalid_images: list[Path] = []
        self._reported_invalid_images: set[str] = set()
        self._index_images()
        self._write_campaign_config()

    @property
    def completed_iterations(self) -> set[int]:
        """Return iteration numbers already persisted for this campaign."""
        return {
            int(record["iteration"])
            for record in self._history["iterations"]
            if isinstance(record, dict) and "iteration" in record
        }

    def _index_images(self) -> None:
        for path in sorted(self.split_path.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            # Full decoding of every image makes campaign startup scale poorly
            # on large discovery pools.  The generator already validates the
            # produced artifact after rendering; use OpenCV's header-level
            # reader check here and leave pixel decoding to the generation
            # engine when a source is actually selected.
            if not cv2.haveImageReader(str(path)):
                self._invalid_images.append(path)
            else:
                self._valid_images.append(path)

    def _config_payload(self) -> dict[str, Any]:
        payload = self.config.model_dump(mode="json")
        payload["dataset_config"] = str(self.dataset_config_path)
        payload["dataset_root"] = str(self.dataset_root)
        payload["dataset_split_path"] = str(self.split_path)
        payload["output_dir"] = str(self.config.output_dir.expanduser().resolve())
        return payload

    def _write_campaign_config(self) -> None:
        payload = self._config_payload()
        if self.config_path.exists():
            try:
                existing = json.loads(self.config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Could not read existing campaign configuration: {exc}") from exc
            if existing != payload:
                raise ValueError(
                    f"Campaign {self.config.campaign_id!r} already exists with a different configuration"
                )
            return
        _atomic_write_json(self.config_path, payload)

    def _load_history(self) -> dict[str, Any]:
        if not self.history_path.is_file():
            return {"campaign_id": self.config.campaign_id, "iterations": []}
        try:
            history = json.loads(self.history_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read generation history: {exc}") from exc
        if (
            not isinstance(history, dict)
            or history.get("campaign_id") != self.config.campaign_id
            or not isinstance(history.get("iterations"), list)
        ):
            raise ValueError(f"Generation history is malformed: {self.history_path}")
        return history

    def _used_combinations(self) -> set[tuple[str, str]]:
        used: set[tuple[str, str]] = set()
        for iteration_record in self._history["iterations"]:
            for attempt in iteration_record.get("attempts", []):
                source_image = attempt.get("source_image")
                transformation = attempt.get("transformation")
                if source_image and transformation:
                    used.add((str(source_image), str(transformation)))
        return used

    def _sample_seed(self, source: Path, transformation: str) -> int:
        try:
            relative_source = source.relative_to(self.split_path).as_posix()
        except ValueError:
            relative_source = source.name
        seed_input = f"{self.config.seed}|{relative_source}|{transformation}".encode("utf-8")
        return int.from_bytes(hashlib.blake2b(seed_input, digest_size=4).digest(), "big")

    def generate_iteration(
        self,
        iteration: int,
        transformations: list[str] | None = None,
        *,
        severity: float | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> IterationResult:
        if iteration < 1 or iteration > self.config.max_iterations:
            raise ValueError(f"iteration must be between 1 and {self.config.max_iterations}")
        if any(record.get("iteration") == iteration for record in self._history["iterations"]):
            raise ValueError(f"Iteration {iteration} has already been recorded for this campaign")

        requested = self.config.transformations if transformations is None else transformations
        requested = [_normalise_transformation(item) for item in requested]
        if not requested:
            raise ValueError("At least one transformation must be requested")
        unsupported = sorted(set(requested) - _TRANSFORMATIONS[self.config.domain])
        if unsupported:
            raise ValueError(
                f"Unsupported {self.config.domain} transformation(s): {', '.join(unsupported)}"
            )
        if len(set(requested)) != len(requested):
            raise ValueError("transformations must not contain duplicates")
        selected_severity = self.config.severity if severity is None else float(severity)
        if not 0.1 <= selected_severity <= 1.0:
            raise ValueError("severity must be in [0.1, 1.0]")

        started = datetime.now(timezone.utc)
        start_time = time.perf_counter()
        used = self._used_combinations()
        samples: list[GeneratedSample] = []
        errors: list[GenerationFailure] = []
        attempts: list[dict[str, Any]] = []
        selected_sources: set[str] = set()
        iteration_dir = self.generated_root / f"iteration_{iteration:03d}"
        iteration_dir.mkdir(parents=True, exist_ok=True)

        for invalid_path in self._invalid_images:
            invalid_key = str(invalid_path)
            if invalid_key not in self._reported_invalid_images:
                errors.append(
                    GenerationFailure(
                        source_image=invalid_key,
                        status="invalid_source",
                        reason="Image file could not be decoded; excluded from sampling",
                    )
                )
                self._reported_invalid_images.add(invalid_key)

        for transformation in requested:
            if progress_callback:
                progress_callback(transformation)
            available = [
                path for path in self._valid_images
                if (str(path), transformation) not in used
            ]
            rng = random.Random(f"{self.config.seed}:{iteration}:{transformation}")
            rng.shuffle(available)
            selected = available[: self.config.images_per_iteration]
            for source in selected:
                selected_sources.add(str(source))
                sample_seed = self._sample_seed(source, transformation)
                attempt: dict[str, Any] = {
                    "source_image": str(source),
                    "transformation": transformation,
                    "seed": sample_seed,
                }
                output_directory = iteration_dir / transformation
                try:
                    engine_result = self.engine.generate(
                        image_path=str(source),
                        condition=transformation.replace("_", " "),
                        domain=self.config.domain,
                        output_dir=str(output_directory),
                        severity=selected_severity,
                        seed=sample_seed,
                    )
                    generated_image = Path(engine_result["output_image"]).resolve()
                    if engine_result.get("status") != "success":
                        raise RuntimeError(
                            f"Stress engine returned status {engine_result.get('status')!r}"
                        )
                    if not generated_image.is_file() or cv2.imread(
                        str(generated_image), cv2.IMREAD_COLOR
                    ) is None:
                        raise RuntimeError(f"Stress engine produced no readable image: {generated_image}")
                    metadata = engine_result.get("metadata") or {}
                    parameters = metadata.get("params_used", metadata)
                    sample = GeneratedSample(
                        campaign_id=self.config.campaign_id,
                        iteration=iteration,
                        domain=self.config.domain,
                        objective=self.config.objective,
                        source_image=str(source),
                        generated_image=str(generated_image),
                        transformation=transformation,
                        transformation_parameters=parameters,
                        seed=sample_seed,
                        campaign_seed=self.config.seed,
                        created_at=datetime.now(timezone.utc).isoformat(),
                    )
                    samples.append(sample)
                    attempt.update({"status": "success", "generated_image": str(generated_image)})
                except Exception as exc:
                    failure = GenerationFailure(
                        source_image=str(source),
                        transformation=transformation,
                        status="failure",
                        reason=f"{type(exc).__name__}: {exc}",
                        seed=sample_seed,
                    )
                    errors.append(failure)
                    attempt.update({"status": "failure", "reason": failure.reason})
                attempts.append(attempt)
                used.add((str(source), transformation))

            for _ in range(self.config.images_per_iteration - len(selected)):
                errors.append(
                    GenerationFailure(
                        transformation=transformation,
                        status="insufficient_sources",
                        reason=(
                            f"Only {len(selected)} unused valid source image(s) were available; "
                            f"requested {self.config.images_per_iteration}"
                        ),
                    )
                )

        completed = datetime.now(timezone.utc)
        iteration_result = IterationResult(
            campaign_id=self.config.campaign_id,
            iteration=iteration,
            requested_transformations=requested,
            source_images_selected=len(selected_sources),
            successful_images=len(samples),
            failures=len(errors),
            generated_samples=samples,
            errors=errors,
            output_dir=str(iteration_dir.resolve()),
            seed=self.config.seed,
            started_at=started.isoformat(),
            completed_at=completed.isoformat(),
            duration_seconds=round(time.perf_counter() - start_time, 6),
        )

        record = {
            **iteration_result.model_dump(mode="json", exclude={"generated_samples", "errors"}),
            "source_images": sorted(selected_sources),
            "generated_samples": [sample.model_dump(mode="json") for sample in samples],
            "errors": [error.model_dump(mode="json") for error in errors],
            "attempts": attempts,
        }
        self._history["iterations"].append(record)
        _atomic_write_json(self.history_path, self._history)
        return iteration_result
