"""Phase 2: the world model — determinism, state/observation independence, observability-aware ground truth."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.physical_state.core.config import load_config
from src.physical_state.core.exceptions import SimulationError
from src.physical_state.core.schemas import (
    DefectType,
    ObservationCondition,
    ObservationState,
    PhysicalState,
    Progression,
    ScenarioSpec,
    Split,
)
from src.physical_state.simulation.registry import create_simulators
from src.physical_state.simulation.sampler import SPLIT_DISTRIBUTIONS, Cell, ScenarioSampler

CONFIG = load_config()
SIMULATORS = create_simulators(CONFIG)
ENVIRONMENTS = list(SIMULATORS)


def make_spec(environment: str, *, defect: DefectType | None = DefectType.LINEAR, conditions=(), seed: int = 5,
              onset: int = 2) -> ScenarioSpec:
    env = CONFIG.environment(environment)
    physical = PhysicalState() if defect is None else PhysicalState(
        defect_type=defect, severity=0.8, progression=Progression.SUDDEN, onset_frame=onset,
        location=(0.5, 0.5), orientation=0.5, shape_seed=11)
    return ScenarioSpec(environment=environment, physical_state=physical,
                        observation=ObservationState(conditions=tuple(conditions)),
                        sequence_length=env.sequence_length, image_size=env.image_size, seed=seed,
                        split=Split.TRAIN, generator_version=CONFIG.settings.generator_version)


@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_rendering_is_deterministic(environment):
    spec = make_spec(environment, conditions=[ObservationCondition(name=list(
        CONFIG.environment(environment).observation_conditions)[0], severity=0.6)])
    first, second = SIMULATORS[environment].render(spec), SIMULATORS[environment].render(spec)
    assert first.content_sha256 == second.content_sha256
    assert np.array_equal(first.frames, second.frames) and first.ground_truth == second.ground_truth
    other = SIMULATORS[environment].render(spec.model_copy(update={"seed": 6}))
    assert other.content_sha256 != first.content_sha256


@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_output_shapes_and_record(environment):
    sample = SIMULATORS[environment].render(make_spec(environment))
    env = CONFIG.environment(environment)
    t, s = env.sequence_length, env.image_size
    assert sample.frames.shape == (t, s, s, 3) and sample.frames.dtype == np.uint8
    assert sample.reference.shape == (s, s, 3) and sample.masks.shape == (t, s, s)
    record = sample.record()
    assert record.sample_id == sample.spec.sample_id() and record.content_sha256 == sample.content_sha256
    assert all(sorted(c) == sorted(env.context_features) for c in record.context)


@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_physical_ground_truth_is_independent_of_observation(environment):
    names = list(CONFIG.environment(environment).observation_conditions)
    plain = SIMULATORS[environment].render(make_spec(environment))
    shifted = SIMULATORS[environment].render(make_spec(
        environment, conditions=[ObservationCondition(name=names[1], severity=0.7)]))
    assert [f.defect_severity for f in plain.ground_truth.frames] == [
        f.defect_severity for f in shifted.ground_truth.frames]
    assert plain.ground_truth.state_changed and shifted.ground_truth.state_changed
    assert plain.ground_truth.onset_frame == shifted.ground_truth.onset_frame == 2
    assert np.array_equal(plain.reference, shifted.reference), "reference is a nominal capture"
    assert not np.array_equal(plain.frames, shifted.frames)


@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_defect_changes_pixels_only_where_the_defect_is(environment):
    """With identical observation, adding a defect alters only the defect region."""
    without = SIMULATORS[environment].render(make_spec(environment, defect=None))
    with_defect = SIMULATORS[environment].render(make_spec(environment))
    for t in range(2):  # before onset the frames must be identical
        assert np.array_equal(without.frames[t], with_defect.frames[t])
    last = -1
    difference = np.abs(with_defect.frames[last].astype(int) - without.frames[last].astype(int)).max(axis=2)
    region = cv2.dilate((with_defect.masks[last] > 0.01).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert difference[region].max() > 10, "defect must be visible"
    assert difference[~region].max() <= 3, "pixels away from the defect must not change"


@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_observation_only_change_is_labelled_unchanged(environment):
    conditions = [ObservationCondition(name=n, severity=0.9)
                  for n in list(CONFIG.environment(environment).observation_conditions)[:1]]
    sample = SIMULATORS[environment].render(make_spec(environment, defect=None, conditions=conditions))
    truth = sample.ground_truth
    assert not truth.state_changed and truth.defect_type is DefectType.NONE and truth.final_severity == 0
    assert all(f.defect_visibility is None for f in truth.frames)
    assert float(sample.masks.max()) == 0.0


def test_dense_fog_makes_scene_unobservable_and_expected_decision_ambiguous():
    sample = SIMULATORS["outdoor"].render(make_spec("outdoor", conditions=[ObservationCondition(name="fog", severity=1.0)]))
    assert sample.ground_truth.state_changed
    assert not sample.ground_truth.observable
    assert sample.ground_truth.expected_decision.value == "ambiguous"
    clear = SIMULATORS["outdoor"].render(make_spec("outdoor"))
    assert clear.ground_truth.observable and clear.ground_truth.expected_decision.value == "changed"


def test_visibility_decreases_with_condition_severity():
    visibilities = []
    for severity in (0.0, 0.4, 0.8):
        conditions = [ObservationCondition(name="fog", severity=severity)] if severity else []
        sample = SIMULATORS["outdoor"].render(make_spec("outdoor", conditions=conditions))
        visibilities.append(sample.ground_truth.frames[-1].defect_visibility)
    assert visibilities[0] > visibilities[1] > visibilities[2]


def test_geometry_flag_follows_configuration():
    rotating = SIMULATORS["rotating"]
    assert rotating.render(make_spec("rotating", conditions=[ObservationCondition(name="viewpoint", severity=0.5)])
                           ).geometry_modified
    assert not rotating.render(make_spec("rotating", conditions=[ObservationCondition(name="illumination",
                                                                                      severity=0.5)])).geometry_modified


def test_geometric_conditions_move_the_mask_with_the_image():
    """Labels are regenerated, never inherited: the mask must follow the warp."""
    plain = SIMULATORS["rotating"].render(make_spec("rotating", defect=DefectType.AREA))
    warped = SIMULATORS["rotating"].render(make_spec("rotating", defect=DefectType.AREA, conditions=[
        ObservationCondition(name="viewpoint", severity=1.0)]))
    assert not np.allclose(plain.masks[-1], warped.masks[-1])
    assert warped.masks[-1].sum() > 0


def test_invalid_specs_are_rejected():
    spec = make_spec("surface")
    with pytest.raises(SimulationError):
        SIMULATORS["rotating"].render(spec)
    with pytest.raises(SimulationError):
        SIMULATORS["surface"].render(spec.model_copy(update={"observation": ObservationState(
            conditions=(ObservationCondition(name="fog", severity=0.5),))}))


# --------------------------------------------------------------------------- sampler


SAMPLER = ScenarioSampler(CONFIG)


def test_split_specs_are_reproducible_and_disjoint():
    a = SAMPLER.spec_for_split("surface", Split.TRAIN, 3)
    assert a == SAMPLER.spec_for_split("surface", Split.TRAIN, 3)
    train_ids = {SAMPLER.spec_for_split("surface", Split.TRAIN, i).sample_id() for i in range(200)}
    test_ids = {SAMPLER.spec_for_split("surface", Split.TEST_HARD, i).sample_id() for i in range(200)}
    assert not train_ids & test_ids


@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_split_distributions_are_respected(environment):
    env = CONFIG.environment(environment)
    for split, distribution in SPLIT_DISTRIBUTIONS.items():
        for index in range(40):
            spec = SAMPLER.spec_for_split(environment, split, index)
            names = set(spec.observation.names)
            assert distribution.min_conditions <= len(names) or spec.observation.is_nominal
            assert len(names) <= distribution.max_conditions
            if spec.observation.conditions:
                assert spec.observation.max_severity <= distribution.severity_range[1] + 1e-9
            assert env.is_held_out(names) == distribution.held_out_only, (split, names)


def test_cells_cover_conditions_bins_and_states_and_respect_filters():
    cells = SAMPLER.cells(["surface"])
    env = CONFIG.environment("surface")
    assert len(cells) == len(env.observation_conditions) * 5 * (len(env.defect_types) + 1)
    filtered = SAMPLER.cells(["surface"], conditions=["reflections"], defect_types=["none", "linear"],
                             severity_range=(0.5, 1.0))
    assert {c.condition for c in filtered} == {"reflections"}
    assert {c.severity_bin for c in filtered} == {2, 3, 4}
    assert Cell.from_key(filtered[0].key) == filtered[0]


def test_cell_specs_match_the_cell_and_never_form_held_out_pairs():
    scale = CONFIG.settings.severity
    for index, cell in enumerate(SAMPLER.cells(["surface", "outdoor"], severity_range=(0.6, 1.0))[:80]):
        spec = SAMPLER.spec_for_cell(cell, seed=1000 + index)
        condition = spec.observation.get(cell.condition)
        low, high = scale.bin_bounds(cell.severity_bin)
        assert condition is not None and low <= condition.severity <= high
        assert spec.physical_state.defect_type.value == cell.defect_type
        assert not CONFIG.environment(cell.environment).is_held_out(set(spec.observation.names))
        assert spec.split is Split.LOOP
