"""Turns *questions* into reproducible ScenarioSpecs.

Two kinds of question are asked of the world model:

1. Dataset splits: ``spec_for_split(env, split, index)`` draws from a fixed,
   documented distribution per split (table ``SPLIT_DISTRIBUTIONS``). Seeds come
   from per-split hashed namespaces, so splits never share renderings.
2. Agent queries: ``spec_for_cell(cell, seed)``. A *cell* is the unit the
   closed-loop policy reasons about: (environment, observation condition,
   condition-severity bin, physical state). The agent never queries a held-out
   condition pair.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.physical_state.core.config import PerceptronConfig
from src.physical_state.core.exceptions import SimulationError
from src.physical_state.core.schemas import (
    DefectType,
    ObservationCondition,
    ObservationState,
    PhysicalState,
    Progression,
    ScenarioSpec,
    Split,
    TemporalProfile,
)
from src.physical_state.core.seeding import derive_seed, make_rng, split_seed

ALL_PROFILES = (TemporalProfile.CONSTANT, TemporalProfile.TRANSIENT, TemporalProfile.RAMP, TemporalProfile.FLICKER)


@dataclass(frozen=True)
class SplitDistribution:
    """How a split samples observation conditions (the physical state is always 50 % changed)."""

    min_conditions: int
    max_conditions: int
    severity_range: tuple[float, float]
    nominal_probability: float = 0.0
    held_out_only: bool = False


SPLIT_DISTRIBUTIONS: dict[Split, SplitDistribution] = {
    # "Typical operating conditions": what a team would realistically have collected and labelled.
    Split.TRAIN: SplitDistribution(1, 1, (0.05, 0.45), nominal_probability=0.4),
    Split.VAL: SplitDistribution(1, 1, (0.05, 0.45), nominal_probability=0.4),
    # Hard conditions: stronger shifts and combinations (gate uses VAL_HARD; reporting uses TEST_*).
    Split.VAL_HARD: SplitDistribution(1, 2, (0.35, 1.0)),
    Split.TEST_HARD: SplitDistribution(1, 2, (0.35, 1.0)),
    Split.TEST_CLEAN: SplitDistribution(0, 0, (0.0, 0.0), nominal_probability=1.0),
    Split.TEST_HELDOUT: SplitDistribution(2, 2, (0.35, 1.0), held_out_only=True),
    # Open-loop baseline: domain randomisation over the full condition space.
    Split.OPEN_LOOP: SplitDistribution(1, 2, (0.05, 1.0)),
}


@dataclass(frozen=True)
class Cell:
    environment: str
    condition: str
    severity_bin: int
    defect_type: str  # "none" probes false alarms; a defect type probes misses

    @property
    def key(self) -> str:
        return f"{self.environment}|{self.condition}|{self.severity_bin}|{self.defect_type}"

    @classmethod
    def from_key(cls, key: str) -> "Cell":
        environment, condition, severity_bin, defect_type = key.split("|")
        return cls(environment, condition, int(severity_bin), defect_type)


class ScenarioSampler:
    def __init__(self, config: PerceptronConfig) -> None:
        self.config = config
        self.settings = config.settings

    # ---------------------------------------------------------------- building blocks

    def _spec(self, environment: str, physical: PhysicalState, observation: ObservationState, seed: int,
              split: Split) -> ScenarioSpec:
        env = self.config.environment(environment)
        return ScenarioSpec(
            environment=environment, physical_state=physical, observation=observation,
            sequence_length=env.sequence_length, image_size=env.image_size, seed=seed, split=split,
            generator_version=self.settings.generator_version,
        )

    def random_physical_state(self, environment: str, rng: np.random.Generator, *, change_probability: float = 0.5,
                              defect_type: DefectType | str | None = None,
                              severity_range: tuple[float, float] = (0.3, 1.0)) -> PhysicalState:
        env = self.config.environment(environment)
        if defect_type is None:
            if rng.random() >= change_probability:
                return PhysicalState()
            defect = DefectType(env.defect_types[int(rng.integers(len(env.defect_types)))])
        else:
            defect = DefectType(defect_type)
            if defect is DefectType.NONE:
                return PhysicalState()
        length = env.sequence_length
        onset = int(rng.integers(1, length - 1))
        progression = Progression.GRADUAL if rng.random() < 0.5 else Progression.SUDDEN
        ramp = int(rng.integers(2, 5)) if progression is Progression.GRADUAL else 1
        return PhysicalState(
            defect_type=defect, severity=round(float(rng.uniform(*severity_range)), 4), progression=progression,
            onset_frame=onset, ramp_frames=ramp, location=tuple(np.round(rng.uniform(0.15, 0.85, 2), 4)),
            orientation=round(float(rng.uniform(0, np.pi - 1e-3)), 4), shape_seed=int(rng.integers(0, 2**31 - 1)),
        )

    def random_condition(self, environment: str, name: str, rng: np.random.Generator,
                         severity_range: tuple[float, float], profiles: tuple[TemporalProfile, ...] = ALL_PROFILES,
                         ) -> ObservationCondition:
        env = self.config.environment(environment)
        cap = env.observation_conditions[name].max_severity
        low, high = severity_range
        severity = round(float(min(cap, rng.uniform(low, high))), 4)
        profile = profiles[int(rng.integers(len(profiles)))]
        length = env.sequence_length
        if profile is TemporalProfile.TRANSIENT:
            start = int(rng.integers(0, length - 1))
            return ObservationCondition(name=name, severity=severity, profile=profile, start_frame=start,
                                        duration=int(rng.integers(1, 4)))
        if profile is TemporalProfile.RAMP:
            return ObservationCondition(name=name, severity=severity, profile=profile,
                                        start_frame=int(rng.integers(0, length // 2)))
        if profile is TemporalProfile.FLICKER:
            return ObservationCondition(name=name, severity=severity, profile=profile,
                                        start_frame=int(rng.integers(0, 3)))
        return ObservationCondition(name=name, severity=severity, profile=profile)

    def random_observation(self, environment: str, rng: np.random.Generator, distribution: SplitDistribution
                           ) -> ObservationState:
        env = self.config.environment(environment)
        if distribution.held_out_only:
            if not env.held_out_combinations:
                raise SimulationError(f"{environment} has no held-out condition combinations configured")
            pair = env.held_out_combinations[int(rng.integers(len(env.held_out_combinations)))]
            return ObservationState(conditions=tuple(
                self.random_condition(environment, name, rng, distribution.severity_range, (TemporalProfile.CONSTANT,))
                for name in pair))
        if rng.random() < distribution.nominal_probability or distribution.max_conditions == 0:
            return ObservationState()
        names = list(env.observation_conditions)
        for _ in range(100):
            count = int(rng.integers(distribution.min_conditions, distribution.max_conditions + 1))
            chosen = [names[i] for i in rng.choice(len(names), size=count, replace=False)]
            if not env.is_held_out(set(chosen)):
                return ObservationState(conditions=tuple(
                    self.random_condition(environment, name, rng, distribution.severity_range) for name in chosen))
        raise SimulationError(f"Could not sample an allowed condition set for {environment}")

    # ---------------------------------------------------------------- dataset splits

    def spec_for_split(self, environment: str, split: Split | str, index: int) -> ScenarioSpec:
        split = Split(split)
        if split not in SPLIT_DISTRIBUTIONS:
            raise SimulationError(f"Split {split.value!r} is not a fixed dataset split")
        return self.spec_from_seed(environment, split, split_seed(self.settings.base_seed, split.value, environment,
                                                                  index))

    def spec_from_seed(self, environment: str, split: Split | str, seed: int) -> ScenarioSpec:
        """Draw from ``split``'s distribution with an explicit seed (used by the open-loop baseline)."""
        split = Split(split)
        rng = make_rng(derive_seed(seed, "spec"))
        physical = self.random_physical_state(environment, rng)
        observation = self.random_observation(environment, rng, SPLIT_DISTRIBUTIONS[split])
        return self._spec(environment, physical, observation, seed, split)

    # ---------------------------------------------------------------- agent cells

    def cells(self, environments: list[str], *, conditions: list[str] | None = None,
              defect_types: list[str] | None = None, severity_range: tuple[float, float] = (0.0, 1.0)) -> list[Cell]:
        scale = self.settings.severity
        bins = [b for b in range(scale.num_bins)
                if scale.bin_bounds(b)[1] > severity_range[0] and scale.bin_bounds(b)[0] < severity_range[1]]
        cells = []
        for environment in environments:
            env = self.config.environment(environment)
            names = [n for n in env.observation_conditions if conditions is None or n in conditions]
            physical = ["none", *[d.value for d in env.defect_types]]
            if defect_types is not None:
                physical = [p for p in physical if p in defect_types]
            cells.extend(Cell(environment, name, b, p) for name in names for b in bins for p in physical)
        return cells

    def spec_for_cell(self, cell: Cell, seed: int, *, secondary_probability: float = 0.3,
                      split: Split = Split.LOOP) -> ScenarioSpec:
        env = self.config.environment(cell.environment)
        if cell.condition not in env.observation_conditions:
            raise SimulationError(f"{cell.environment} has no condition {cell.condition!r}")
        rng = make_rng(derive_seed(seed, "cell-spec"))
        low, high = self.settings.severity.bin_bounds(cell.severity_bin)
        physical = self.random_physical_state(cell.environment, rng, defect_type=cell.defect_type)
        conditions = [self.random_condition(cell.environment, cell.condition, rng, (max(low, 0.05), high))]
        if rng.random() < secondary_probability:  # mild background condition, never forming a held-out pair
            others = [n for n in env.observation_conditions
                      if n != cell.condition and not env.is_held_out({n, cell.condition})]
            if others:
                name = others[int(rng.integers(len(others)))]
                conditions.append(self.random_condition(cell.environment, name, rng, (0.05, 0.3)))
        return self._spec(cell.environment, physical, ObservationState(conditions=tuple(conditions)), seed, split)
