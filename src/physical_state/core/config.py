"""Load and validate ``configs/physical_state/*.yaml`` into typed objects.

Every configuration error is raised as ``ConfigurationError`` naming the file
and the offending field, so a typo fails at start-up rather than mid-campaign.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from src.physical_state.core.exceptions import ConfigurationError
from src.physical_state.core.schemas import NAME_PATTERN, DefectType

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs" / "physical_state"
CONFIG_FILES = ("settings.yaml", "scenarios.yaml", "model.yaml", "training.yaml")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- settings.yaml


class PathsConfig(_Strict):
    artifacts_root: str
    database: str
    checkpoints: str
    reports: str
    logs: str

    def resolve(self, name: str) -> Path:
        value = Path(getattr(self, name)).expanduser()
        return value if value.is_absolute() else (PROJECT_ROOT / value)


class SeverityScale(_Strict):
    levels: dict[str, float]
    bin_edges: list[float]

    @field_validator("levels")
    @classmethod
    def _levels_increasing(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("at least one severity level is required")
        numbers = list(value.values())
        if any(not 0.0 <= number <= 1.0 for number in numbers):
            raise ValueError("severity levels must lie in [0, 1]")
        if any(b <= a for a, b in zip(numbers, numbers[1:])):
            raise ValueError("severity levels must be strictly increasing in the order listed")
        return value

    @field_validator("bin_edges")
    @classmethod
    def _edges_cover_unit_interval(cls, value: list[float]) -> list[float]:
        if len(value) < 2 or value[0] != 0.0 or value[-1] != 1.0:
            raise ValueError("bin_edges must start at 0.0 and end at 1.0")
        if any(b <= a for a, b in zip(value, value[1:])):
            raise ValueError("bin_edges must be strictly increasing")
        return value

    @property
    def num_bins(self) -> int:
        return len(self.bin_edges) - 1

    def bin_index(self, severity: float) -> int:
        if not 0.0 <= severity <= 1.0:
            raise ValueError("severity must lie in [0, 1]")
        for index in range(self.num_bins):
            if severity < self.bin_edges[index + 1]:
                return index
        return self.num_bins - 1  # severity == 1.0 belongs to the last bin

    def bin_bounds(self, index: int) -> tuple[float, float]:
        if not 0 <= index < self.num_bins:
            raise ValueError("bin index out of range")
        return self.bin_edges[index], self.bin_edges[index + 1]

    def nearest_level(self, severity: float) -> str:
        return min(self.levels, key=lambda name: abs(self.levels[name] - severity))


class ObservabilityThresholds(_Strict):
    defect_visibility_min: float = Field(ge=0.0, le=1.0)
    scene_visibility_min: float = Field(ge=0.0, le=1.0)


class SplitSizes(_Strict):
    train: int = Field(ge=0)
    val: int = Field(ge=0)
    val_hard: int = Field(ge=0)
    test_clean: int = Field(ge=0)
    test_hard: int = Field(ge=0)
    test_heldout_combo: int = Field(ge=0)
    loop_budget_per_iteration: int = Field(ge=1)


class LoggingConfig(_Strict):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json_file: str | None = None


class Settings(_Strict):
    project_name: str
    base_seed: int = Field(ge=0, le=2**32 - 1)
    generator_version: str = Field(min_length=1)
    run_profile: Literal["dev", "final"]
    paths: PathsConfig
    severity: SeverityScale
    observability: ObservabilityThresholds
    split_sizes: dict[Literal["dev", "final"], SplitSizes]
    logging: LoggingConfig = LoggingConfig()

    @model_validator(mode="after")
    def _profile_defined(self) -> "Settings":
        if self.run_profile not in self.split_sizes:
            raise ValueError(f"split_sizes has no entry for run_profile {self.run_profile!r}")
        return self


# --------------------------------------------------------------------------- scenarios.yaml


class ConditionConfig(_Strict):
    description: str
    modifies_geometry: bool = False
    mimics: list[DefectType] = Field(default_factory=list)
    max_severity: float = Field(1.0, gt=0.0, le=1.0)
    context_feature: str | None = None

    @field_validator("mimics")
    @classmethod
    def _no_none(cls, value: list[DefectType]) -> list[DefectType]:
        if DefectType.NONE in value:
            raise ValueError("a condition cannot mimic 'none'")
        return value


class EnvironmentConfig(_Strict):
    description: str
    enabled: bool = True
    sequence_length: int = Field(ge=2, le=64)
    image_size: int = Field(ge=32, le=256)
    defect_types: list[DefectType] = Field(min_length=1)
    context_features: list[str] = Field(default_factory=list)
    observation_conditions: dict[str, ConditionConfig] = Field(min_length=1)
    held_out_combinations: list[tuple[str, str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _references_valid(self) -> "EnvironmentConfig":
        import re

        if DefectType.NONE in self.defect_types:
            raise ValueError("defect_types lists physical changes; 'none' is implicit")
        if len(set(self.defect_types)) != len(self.defect_types):
            raise ValueError("defect_types must be unique")
        for name in [*self.observation_conditions, *self.context_features]:
            if not re.match(NAME_PATTERN, name):
                raise ValueError(f"invalid name {name!r}: use lower_snake_case")
        for name, condition in self.observation_conditions.items():
            if condition.context_feature and condition.context_feature not in self.context_features:
                raise ValueError(
                    f"condition {name!r} references unknown context feature {condition.context_feature!r}"
                )
        for pair in self.held_out_combinations:
            if pair[0] == pair[1]:
                raise ValueError(f"held-out combination {pair} must name two different conditions")
            unknown = [name for name in pair if name not in self.observation_conditions]
            if unknown:
                raise ValueError(f"held-out combination references unknown condition(s) {unknown}")
        return self

    def is_held_out(self, condition_names: set[str] | frozenset[str]) -> bool:
        """True if a set of active conditions contains a held-out pair (agent may not query it)."""
        return any(a in condition_names and b in condition_names for a, b in self.held_out_combinations)


class ScenariosConfig(_Strict):
    environments: dict[str, EnvironmentConfig] = Field(min_length=1)


# --------------------------------------------------------------------------- model.yaml / training.yaml


class EncoderConfig(_Strict):
    type: Literal["small_cnn"]
    channels: list[int] = Field(min_length=1)
    embedding_dim: int = Field(ge=8)


class TemporalConfig(_Strict):
    type: Literal["gru", "none"]
    hidden_dim: int = Field(ge=8)
    num_layers: int = Field(1, ge=1, le=4)


class HeadsConfig(_Strict):
    severity: bool = True
    onset: bool = True
    localization: bool = True
    mask_size: int = Field(8, ge=2, le=64)


class ModelConfig(_Strict):
    encoder: EncoderConfig
    temporal: TemporalConfig
    use_reference_frame: bool = True
    use_context: bool = True
    dropout: float = Field(0.2, ge=0.0, lt=0.9)
    heads: HeadsConfig = HeadsConfig()


class TrainingConfig(_Strict):
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    weight_decay: float = Field(0.0, ge=0.0)
    early_stopping_patience: int = Field(ge=1)
    num_workers: int = Field(0, ge=0)
    loss_weights: dict[Literal["change", "defect_type", "severity", "onset", "localization"], float]
    replay_fraction: float = Field(0.5, ge=0.0, le=1.0)


class InferenceConfig(_Strict):
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    batch_size: int = Field(ge=1)
    mc_dropout_samples: int = Field(ge=1)
    change_threshold: float = Field(gt=0.0, lt=1.0)
    uncertainty_threshold: float = Field(ge=0.0, le=1.0)
    abstention_cost: float = Field(0.3, gt=0.0, lt=1.0)


class RetrainingConfig(_Strict):
    epochs: int = Field(6, ge=1)
    learning_rate_scale: float = Field(0.5, gt=0.0, le=1.0)
    hard_case_val_fraction: float = Field(0.2, ge=0.0, lt=1.0)


class RegressionConfig(_Strict):
    max_clean_drop: float = Field(0.02, ge=0.0)
    max_environment_clean_drop: float = Field(0.05, ge=0.0)
    max_clean_false_alarm_increase: float = Field(0.03, ge=0.0)
    min_hard_improvement: float = 0.0
    max_hard_false_alarm_increase: float = Field(0.03, ge=0.0)
    max_hard_miss_increase: float = Field(0.03, ge=0.0)


class TrainingFile(_Strict):
    training: TrainingConfig
    retraining: RetrainingConfig = RetrainingConfig()
    regression: RegressionConfig = RegressionConfig()
    inference: InferenceConfig


# --------------------------------------------------------------------------- aggregate


class PerceptronConfig(_Strict):
    config_dir: str
    settings: Settings
    scenarios: ScenariosConfig
    model: ModelConfig
    training: TrainingConfig
    retraining: RetrainingConfig = RetrainingConfig()
    regression: RegressionConfig = RegressionConfig()
    inference: InferenceConfig

    @property
    def split_sizes(self) -> SplitSizes:
        return self.settings.split_sizes[self.settings.run_profile]

    @property
    def enabled_environments(self) -> list[str]:
        return [name for name, env in self.scenarios.environments.items() if env.enabled]

    def environment(self, name: str) -> EnvironmentConfig:
        try:
            return self.scenarios.environments[name]
        except KeyError:
            known = ", ".join(sorted(self.scenarios.environments))
            raise ConfigurationError(f"Unknown environment {name!r}. Configured: {known}") from None

    def path(self, name: str) -> Path:
        return self.settings.paths.resolve(name)


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigurationError(f"Missing configuration file: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Could not parse {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"{path} must contain a YAML mapping")
    return data


def _validate(model: type[BaseModel], data: dict, path: Path) -> BaseModel:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
            for error in exc.errors()
        )
        raise ConfigurationError(f"Invalid configuration in {path.name}: {problems}") from exc


def load_config(config_dir: str | Path = DEFAULT_CONFIG_DIR, *, run_profile: str | None = None) -> PerceptronConfig:
    """Load all configuration files; ``run_profile`` overrides settings.yaml (dev/final)."""
    directory = Path(config_dir)
    settings_data = _read_yaml(directory / "settings.yaml")
    if run_profile is not None:
        settings_data = {**settings_data, "run_profile": run_profile}
    settings = _validate(Settings, settings_data, directory / "settings.yaml")
    scenarios = _validate(ScenariosConfig, _read_yaml(directory / "scenarios.yaml"), directory / "scenarios.yaml")
    model = _validate(ModelConfig, _read_yaml(directory / "model.yaml"), directory / "model.yaml")
    training_file = _validate(TrainingFile, _read_yaml(directory / "training.yaml"), directory / "training.yaml")
    return PerceptronConfig(
        config_dir=str(directory),
        settings=settings,
        scenarios=scenarios,
        model=model,
        training=training_file.training,
        retraining=training_file.retraining,
        regression=training_file.regression,
        inference=training_file.inference,
    )
