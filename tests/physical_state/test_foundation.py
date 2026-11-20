"""Phase 1: configuration, schemas, seeding and logging."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from src.physical_state.core.config import DEFAULT_CONFIG_DIR, load_config
from src.physical_state.core.exceptions import ConfigurationError
from src.physical_state.core.logging_setup import configure_logging, get_logger
from src.physical_state.core.schemas import (
    DEFECT_TYPES,
    Decision,
    DefectType,
    FrameGroundTruth,
    ObservationCondition,
    ObservationState,
    PhysicalState,
    Progression,
    SampleRecord,
    ScenarioSpec,
    SequenceGroundTruth,
    Split,
    TemporalProfile,
    defect_index,
)
from src.physical_state.core.seeding import derive_seed, make_rng, seed_everything, sha256_array, split_seed


# --------------------------------------------------------------------------- helpers


def defect_state(**overrides) -> PhysicalState:
    values = dict(defect_type=DefectType.LINEAR, severity=0.6, progression=Progression.GRADUAL,
                  onset_frame=2, ramp_frames=3)
    values.update(overrides)
    return PhysicalState(**values)


def spec(**overrides) -> ScenarioSpec:
    values = dict(
        environment="surface",
        physical_state=defect_state(),
        observation=ObservationState(conditions=(ObservationCondition(name="reflections", severity=0.5),)),
        sequence_length=8,
        image_size=64,
        seed=123,
        split=Split.TRAIN,
        generator_version="sim-test",
    )
    values.update(overrides)
    return ScenarioSpec(**values)


def ground_truth_for(scenario: ScenarioSpec) -> SequenceGroundTruth:
    frames = []
    for index in range(scenario.sequence_length):
        severity = scenario.physical_state.severity_at(index)
        frames.append(FrameGroundTruth(
            frame_index=index, defect_severity=severity, defect_present=severity > 0,
            defect_visibility=0.8 if severity > 0 else None, scene_visibility=1.0, observable=True,
        ))
    state = scenario.physical_state
    return SequenceGroundTruth(
        state_changed=state.is_changed, defect_type=state.defect_type,
        final_severity=frames[-1].defect_severity, onset_frame=state.onset_frame,
        observable=True, frames=tuple(frames),
    )


def copy_config(tmp_path: Path) -> Path:
    target = tmp_path / "config"
    shutil.copytree(DEFAULT_CONFIG_DIR, target)
    return target


# --------------------------------------------------------------------------- configuration


def test_default_config_loads_all_three_environments():
    config = load_config()
    assert config.enabled_environments == ["surface", "rotating", "outdoor"]
    for name in config.enabled_environments:
        environment = config.environment(name)
        assert DefectType.NONE not in environment.defect_types
        assert environment.observation_conditions
    assert config.split_sizes.train == config.settings.split_sizes["dev"].train


def test_profile_override_selects_final_sizes():
    config = load_config(run_profile="final")
    assert config.split_sizes == config.settings.split_sizes["final"]


def test_geometry_conditions_are_flagged():
    config = load_config()
    assert config.environment("rotating").observation_conditions["viewpoint"].modifies_geometry
    assert not config.environment("surface").observation_conditions["reflections"].modifies_geometry


def test_held_out_combinations_detected():
    environment = load_config().environment("surface")
    assert environment.is_held_out({"reflections", "surface_speed", "exposure"})
    assert not environment.is_held_out({"reflections"})


def test_unknown_environment_raises_configuration_error():
    with pytest.raises(ConfigurationError, match="Unknown environment"):
        load_config().environment("underwater")


def test_severity_bins():
    scale = load_config().settings.severity
    assert scale.num_bins == 5
    assert scale.bin_index(0.0) == 0
    assert scale.bin_index(0.19) == 0
    assert scale.bin_index(0.2) == 1
    assert scale.bin_index(1.0) == 4
    assert scale.bin_bounds(2) == (0.4, 0.6)
    assert scale.nearest_level(0.32) == "moderate"
    with pytest.raises(ValueError):
        scale.bin_index(1.2)


@pytest.mark.parametrize(
    ("filename", "mutate", "message"),
    [
        ("settings.yaml", lambda d: d["severity"].update(bin_edges=[0.0, 0.5]), "bin_edges"),
        ("settings.yaml", lambda d: d["severity"].update(levels={"a": 0.5, "b": 0.3}), "increasing"),
        ("settings.yaml", lambda d: d.update(unexpected_key=1), "unexpected_key"),
        ("scenarios.yaml", lambda d: d["environments"]["surface"].update(defect_types=["none"]), "implicit"),
        ("scenarios.yaml",
         lambda d: d["environments"]["surface"].update(held_out_combinations=[["fog", "rain"]]), "unknown condition"),
        ("scenarios.yaml",
         lambda d: d["environments"]["surface"]["observation_conditions"]["exposure"].update(
             context_feature="lux_meter"), "unknown context feature"),
        ("model.yaml", lambda d: d["temporal"].update(type="transformer_xl"), "temporal.type"),
        ("training.yaml", lambda d: d["inference"].update(change_threshold=1.5), "change_threshold"),
    ],
)
def test_invalid_configuration_is_rejected_with_location(tmp_path, filename, mutate, message):
    directory = copy_config(tmp_path)
    path = directory / filename
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigurationError, match=message):
        load_config(directory)


def test_missing_and_malformed_files(tmp_path):
    directory = copy_config(tmp_path)
    (directory / "model.yaml").unlink()
    with pytest.raises(ConfigurationError, match="Missing configuration file"):
        load_config(directory)
    (directory / "model.yaml").write_text("encoder: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Could not parse"):
        load_config(directory)


# --------------------------------------------------------------------------- physical state


def test_defect_taxonomy_order_is_stable():
    assert DEFECT_TYPES[0] is DefectType.NONE
    assert defect_index("none") == 0
    assert [defect_index(t) for t in DEFECT_TYPES] == list(range(len(DEFECT_TYPES)))


def test_normal_state_rejects_defect_fields():
    PhysicalState()  # valid
    with pytest.raises(ValidationError):
        PhysicalState(severity=0.3)
    with pytest.raises(ValidationError):
        PhysicalState(onset_frame=1)


def test_defect_state_requires_onset_and_progression():
    with pytest.raises(ValidationError):
        PhysicalState(defect_type=DefectType.AREA, severity=0.5, progression=Progression.SUDDEN)
    with pytest.raises(ValidationError):
        PhysicalState(defect_type=DefectType.AREA, severity=0.0, progression=Progression.SUDDEN, onset_frame=0)
    with pytest.raises(ValidationError):
        PhysicalState(defect_type=DefectType.AREA, severity=0.5, progression=Progression.SUDDEN,
                      onset_frame=0, ramp_frames=3)
    with pytest.raises(ValidationError):
        defect_state(location=(1.2, 0.5))


def test_severity_progression_over_time():
    gradual = defect_state(severity=0.6, onset_frame=2, ramp_frames=3)
    assert [round(gradual.severity_at(f), 3) for f in range(7)] == [0.0, 0.0, 0.2, 0.4, 0.6, 0.6, 0.6]
    sudden = defect_state(progression=Progression.SUDDEN, ramp_frames=1, onset_frame=4, severity=0.9)
    assert [sudden.severity_at(f) for f in range(6)] == [0.0, 0.0, 0.0, 0.0, 0.9, 0.9]
    assert PhysicalState().severity_at(5) == 0.0


# --------------------------------------------------------------------------- observation state


def test_observation_temporal_profiles():
    length = 8
    constant = ObservationCondition(name="fog", severity=0.5, start_frame=2)
    assert [constant.intensity_at(f, length) for f in range(4)] == [0.0, 0.0, 0.5, 0.5]
    transient = ObservationCondition(name="fog", severity=0.8, profile=TemporalProfile.TRANSIENT,
                                     start_frame=3, duration=2)
    assert [transient.intensity_at(f, length) for f in range(7)] == [0, 0, 0, 0.8, 0.8, 0, 0]
    ramp = ObservationCondition(name="fog", severity=1.0, profile=TemporalProfile.RAMP)
    assert ramp.intensity_at(0, length) == 0.0 and ramp.intensity_at(7, length) == 1.0
    flicker = ObservationCondition(name="fog", severity=0.4, profile=TemporalProfile.FLICKER)
    assert [flicker.intensity_at(f, length) for f in range(4)] == [0.4, 0.0, 0.4, 0.0]


def test_transient_requires_duration_and_only_transient_has_one():
    with pytest.raises(ValidationError):
        ObservationCondition(name="fog", severity=0.5, profile=TemporalProfile.TRANSIENT)
    with pytest.raises(ValidationError):
        ObservationCondition(name="fog", severity=0.5, duration=3)


def test_observation_state_is_canonical_and_unique():
    a = ObservationCondition(name="rain", severity=0.3)
    b = ObservationCondition(name="fog", severity=0.7)
    state = ObservationState(conditions=(a, b))
    assert state.names == ("fog", "rain")
    assert state.max_severity == 0.7 and not state.is_nominal
    assert ObservationState().is_nominal
    with pytest.raises(ValidationError):
        ObservationState(conditions=(a, a))


# --------------------------------------------------------------------------- identity / leakage


def test_scenario_and_sample_ids():
    base = spec()
    assert base.scenario_id() == spec(seed=999).scenario_id(), "scenario id must ignore the seed"
    assert base.sample_id() != spec(seed=999).sample_id(), "sample id must depend on the seed"
    assert base.sample_id() == spec(split=Split.TEST_HARD).sample_id(), (
        "sample id must ignore the split so cross-split duplicates are detectable"
    )
    a = ObservationCondition(name="reflections", severity=0.5)
    b = ObservationCondition(name="exposure", severity=0.2)
    forward = spec(observation=ObservationState(conditions=(a, b)))
    backward = spec(observation=ObservationState(conditions=(b, a)))
    assert forward.sample_id() == backward.sample_id(), "condition order must not change identity"
    assert spec(physical_state=defect_state(severity=0.61)).scenario_id() != base.scenario_id()


def test_spec_rejects_out_of_range_frames():
    with pytest.raises(ValidationError):
        spec(physical_state=defect_state(onset_frame=8))
    with pytest.raises(ValidationError):
        spec(observation=ObservationState(conditions=(ObservationCondition(name="fog", severity=0.2, start_frame=9),)))


def test_sample_record_consistency():
    scenario = spec()
    gt = ground_truth_for(scenario)
    context = tuple({"surface_speed": 0.5} for _ in range(scenario.sequence_length))
    record = SampleRecord.build(scenario, gt, context=context, geometry_modified=False)
    assert record.sample_id == scenario.sample_id()
    assert record.observation_severity == 0.5 and record.physical_severity == 0.6
    assert SampleRecord.model_validate_json(record.model_dump_json()) == record
    with pytest.raises(ValidationError):
        SampleRecord.build(scenario, gt, context=context[:-1], geometry_modified=False)
    with pytest.raises(ValidationError, match="seed does not match"):
        SampleRecord.model_validate(record.model_dump() | {"seed": 1})


def test_ground_truth_consistency_and_expected_decision():
    scenario = spec()
    gt = ground_truth_for(scenario)
    assert gt.expected_decision is Decision.CHANGED
    unobservable_frames = list(gt.frames)
    unobservable_frames[-1] = unobservable_frames[-1].model_copy(update={"observable": False})
    hidden = gt.model_copy(update={"frames": tuple(unobservable_frames), "observable": False})
    assert hidden.expected_decision is Decision.AMBIGUOUS
    with pytest.raises(ValidationError):
        SequenceGroundTruth(state_changed=True, defect_type=DefectType.NONE, final_severity=0.5,
                            onset_frame=0, observable=True, frames=gt.frames)
    with pytest.raises(ValidationError):
        FrameGroundTruth(frame_index=0, defect_severity=0.5, defect_present=True, scene_visibility=1.0,
                         observable=True)


# --------------------------------------------------------------------------- seeding


def test_derived_seeds_are_deterministic_and_namespaced():
    assert derive_seed(1, "train", "surface", 0) == derive_seed(1, "train", "surface", 0)
    seeds = {split_seed(7, split.value, "surface", 0) for split in Split}
    assert len(seeds) == len(Split), "each split must get its own seed namespace"
    train = {split_seed(7, "train", "surface", i) for i in range(2000)}
    test = {split_seed(7, "test_hard", "surface", i) for i in range(2000)}
    assert not train & test
    with pytest.raises(ValueError):
        split_seed(7, "train", "surface", -1)


def test_rng_and_seed_everything_reproduce_draws():
    assert np.array_equal(make_rng(5).random(10), make_rng(5).random(10))
    torch = pytest.importorskip("torch")
    seed_everything(11)
    first = (np.random.rand(3), torch.rand(3))
    seed_everything(11)
    second = (np.random.rand(3), torch.rand(3))
    assert np.array_equal(first[0], second[0]) and torch.equal(first[1], second[1])


def test_array_hash_includes_shape_and_dtype():
    values = np.arange(12, dtype=np.uint8)
    assert sha256_array(values) == sha256_array(values.copy())
    assert sha256_array(values) != sha256_array(values.reshape(3, 4))
    assert sha256_array(values) != sha256_array(values.astype(np.int16))


# --------------------------------------------------------------------------- logging


def test_json_log_file_records_structured_fields(tmp_path):
    log_file = tmp_path / "logs" / "run.jsonl"
    configure_logging("INFO", log_file)
    configure_logging("INFO", log_file)  # idempotent: must not duplicate handlers
    get_logger("test").info("sample generated", extra={"fields": {"sample_id": "smp-1"}})
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["message"] == "sample generated" and entry["fields"] == {"sample_id": "smp-1"}
    configure_logging("INFO", None)  # release the file handle
