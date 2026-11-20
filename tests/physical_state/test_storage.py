"""Phase 1: SQLite store contract."""
from __future__ import annotations

import sqlite3

import pytest

from src.physical_state.core.exceptions import ReproducibilityError, StorageError
from src.physical_state.core.schemas import SampleRecord, Split
from src.physical_state.storage.database import DB_SCHEMA_VERSION, PerceptronDatabase
from tests.physical_state.test_foundation import ground_truth_for, spec


def make_record(split: Split = Split.TRAIN, seed: int = 123, content: str = "a" * 64) -> SampleRecord:
    scenario = spec(split=split, seed=seed)
    return SampleRecord.build(
        scenario, ground_truth_for(scenario),
        context=tuple({"surface_speed": 0.5} for _ in range(scenario.sequence_length)),
        geometry_modified=False, content_sha256=content,
    )


@pytest.fixture()
def db(tmp_path) -> PerceptronDatabase:
    return PerceptronDatabase(tmp_path / "perceptron.db")


def test_initialisation_is_idempotent(tmp_path):
    path = tmp_path / "perceptron.db"
    PerceptronDatabase(path)
    database = PerceptronDatabase(path)
    assert database.schema_version == DB_SCHEMA_VERSION
    assert set(database.table_counts().values()) == {0}


def test_schema_version_mismatch_is_refused(tmp_path):
    path = tmp_path / "perceptron.db"
    PerceptronDatabase(path)
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE schema_info SET value = '999' WHERE key = 'schema_version'")
    with pytest.raises(StorageError, match="schema version"):
        PerceptronDatabase(path)


def test_campaign_lifecycle(db):
    db.create_campaign("c1", environment="surface", objective="improve_robustness", config={"max_iterations": 3})
    with pytest.raises(StorageError, match="already exists"):
        db.create_campaign("c1", environment="surface", objective="x", config={})
    db.update_campaign_status("c1", "running")
    campaign = db.get_campaign("c1")
    assert campaign["status"] == "running" and campaign["config"] == {"max_iterations": 3}
    with pytest.raises(StorageError, match="Invalid campaign status"):
        db.update_campaign_status("c1", "finished-ish")
    with pytest.raises(StorageError, match="Unknown campaign"):
        db.update_campaign_status("missing", "running")
    assert [c["campaign_id"] for c in db.list_campaigns()] == ["c1"]


def test_events_are_ordered_and_filterable(db):
    first = db.record_event("campaign_started", {"a": 1}, campaign_id="c1", iteration=1)
    db.record_event("other", {"b": 2}, campaign_id="c2")
    third = db.record_event("iteration_completed", {"c": 3}, campaign_id="c1", iteration=1)
    events = db.list_events(campaign_id="c1")
    assert [e["event_id"] for e in events] == [first, third]
    assert events[0]["payload"] == {"a": 1}
    assert [e["event_id"] for e in db.list_events(campaign_id="c1", after_event_id=first)] == [third]


def test_sample_insert_dedupe_and_round_trip(db):
    record = make_record()
    assert db.insert_sample(record) is True
    assert db.insert_sample(record) is False
    assert db.get_sample(record.sample_id) == record
    assert db.count_samples(environment="surface", split="train") == 1


def test_nondeterministic_regeneration_is_detected(db):
    db.insert_sample(make_record(content="a" * 64))
    with pytest.raises(ReproducibilityError):
        db.insert_sample(make_record(content="b" * 64))


def test_same_rendering_cannot_enter_two_splits(db):
    db.insert_sample(make_record(split=Split.TRAIN))
    with pytest.raises(StorageError, match="leakage"):
        db.insert_sample(make_record(split=Split.TEST_HARD))


def test_identical_content_under_different_ids_is_reported(db):
    db.insert_sample(make_record(seed=1, split=Split.TRAIN, content="c" * 64))
    db.insert_sample(make_record(seed=2, split=Split.TEST_CLEAN, content="c" * 64))
    groups = db.samples_sharing_content()
    assert len(groups) == 1 and sorted(groups[0]["splits"]) == ["test_clean", "train"]


def test_model_registry_keeps_single_production_model(db):
    db.register_model_version("v1", checkpoint_path="v1.pt", checkpoint_sha256="1" * 64)
    db.register_model_version("v2", checkpoint_path="v2.pt", checkpoint_sha256="2" * 64, parent_version="v1")
    assert db.promote_to_production("v1") is None
    assert db.promote_to_production("v2") == "v1"
    assert db.get_production_model()["version"] == "v2"
    assert db.get_model_version("v1")["status"] == "archived"
    with pytest.raises(StorageError, match="promote_to_production"):
        db.set_model_status("v1", "production")
    db.register_model_version("v3", checkpoint_path="v3.pt", checkpoint_sha256="3" * 64)
    db.set_model_status("v3", "rejected")
    with pytest.raises(StorageError, match="rejected"):
        db.promote_to_production("v3")
    with pytest.raises(StorageError):
        db.register_model_version("v1", checkpoint_path="x.pt", checkpoint_sha256="4" * 64)


def test_check_constraints_block_invalid_states(db):
    with db.connect() as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO regression_results (candidate_version, status, report_json, created_at) "
                "VALUES ('v1', 'MAYBE', '{}', 'now')"
            )
    with db.connect() as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO hard_cases (case_id, sample_id, content_sha256, model_version, failure_category, "
                "details_json, label_status, created_at) VALUES ('h1', 'no-such-sample', 'x', 'v1', "
                "'missed_state_change', '{}', 'auto_verified_simulator', 'now')"
            )
