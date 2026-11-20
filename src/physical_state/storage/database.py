"""SQLite store for campaigns, samples, predictions, hard cases, models and regressions.

Design rules
------------
* One connection per operation, so the store is safe to use from Streamlit
  reruns and background threads.
* Foreign keys are enforced; status columns carry CHECK constraints, so an
  impossible state (e.g. regression status "MAYBE") cannot be written.
* ``samples.sample_id`` is content-addressed (see ``ScenarioSpec.sample_id``).
  Re-inserting a sample with the same ID but different pixel content raises
  ``ReproducibilityError``, which catches non-deterministic rendering.
* At most one model version can have status 'production' (partial unique index).
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from src.physical_state.core.exceptions import ReproducibilityError, StorageError
from src.physical_state.core.schemas import SampleRecord, utc_now

DB_SCHEMA_VERSION = 1

CAMPAIGN_STATUSES = ("created", "running", "paused", "awaiting_approval", "completed", "failed", "stopped")
MODEL_STATUSES = ("candidate", "production", "rejected", "archived")
TRAINING_STATUSES = ("proposed", "approved", "rejected", "running", "completed", "failed")

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS schema_info (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id   TEXT PRIMARY KEY,
    environment   TEXT NOT NULL,
    objective     TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN {CAMPAIGN_STATUSES}),
    control_request TEXT NOT NULL DEFAULT 'none' CHECK (control_request IN ('none', 'pause', 'stop')),
    model_version TEXT,
    summary_json  TEXT,
    config_json   TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS iterations (
    campaign_id   TEXT NOT NULL REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
    iteration     INTEGER NOT NULL CHECK (iteration >= 1),
    status        TEXT NOT NULL,
    model_version TEXT,
    metrics_json  TEXT,
    started_at    TEXT NOT NULL,
    completed_at  TEXT,
    PRIMARY KEY (campaign_id, iteration)
);

CREATE TABLE IF NOT EXISTS samples (
    sample_id            TEXT PRIMARY KEY,
    scenario_id          TEXT NOT NULL,
    environment          TEXT NOT NULL,
    split                TEXT NOT NULL,
    seed                 INTEGER NOT NULL,
    generator_version    TEXT NOT NULL,
    state_changed        INTEGER NOT NULL CHECK (state_changed IN (0, 1)),
    defect_type          TEXT NOT NULL,
    physical_severity    REAL NOT NULL,
    observation_severity REAL NOT NULL,
    observable           INTEGER NOT NULL CHECK (observable IN (0, 1)),
    geometry_modified    INTEGER NOT NULL CHECK (geometry_modified IN (0, 1)),
    campaign_id          TEXT REFERENCES campaigns(campaign_id) ON DELETE SET NULL,
    iteration            INTEGER,
    artifact_path        TEXT,
    content_sha256       TEXT,
    record_json          TEXT NOT NULL,
    created_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples_split ON samples(environment, split);
CREATE INDEX IF NOT EXISTS idx_samples_content ON samples(content_sha256);
CREATE INDEX IF NOT EXISTS idx_samples_campaign ON samples(campaign_id, iteration);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id         TEXT NOT NULL REFERENCES samples(sample_id) ON DELETE CASCADE,
    model_version     TEXT NOT NULL,
    campaign_id       TEXT REFERENCES campaigns(campaign_id) ON DELETE SET NULL,
    iteration         INTEGER,
    decision          TEXT NOT NULL CHECK (decision IN ('normal', 'changed', 'ambiguous')),
    change_probability REAL NOT NULL CHECK (change_probability BETWEEN 0 AND 1),
    predicted_type    TEXT NOT NULL,
    predicted_severity REAL,
    uncertainty       REAL NOT NULL,
    prediction_json   TEXT NOT NULL,
    created_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_sample ON predictions(sample_id, model_version);

CREATE TABLE IF NOT EXISTS hard_cases (
    case_id          TEXT PRIMARY KEY,
    sample_id        TEXT NOT NULL REFERENCES samples(sample_id) ON DELETE CASCADE,
    content_sha256   TEXT NOT NULL UNIQUE,
    campaign_id      TEXT REFERENCES campaigns(campaign_id) ON DELETE SET NULL,
    iteration        INTEGER,
    model_version    TEXT NOT NULL,
    failure_category TEXT NOT NULL,
    details_json     TEXT NOT NULL,
    label_status     TEXT NOT NULL CHECK (label_status IN
                        ('auto_verified_simulator', 'human_approved', 'human_rejected')),
    reviewer         TEXT,
    review_note      TEXT,
    reviewed_at      TEXT,
    created_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hard_cases_status ON hard_cases(label_status, failure_category);

CREATE TABLE IF NOT EXISTS decisions (
    decision_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id   TEXT NOT NULL REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
    iteration     INTEGER NOT NULL,
    decision_json TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    version           TEXT PRIMARY KEY,
    parent_version    TEXT REFERENCES model_versions(version),
    checkpoint_path   TEXT NOT NULL,
    checkpoint_sha256 TEXT NOT NULL,
    training_run_id   TEXT,
    status            TEXT NOT NULL CHECK (status IN {MODEL_STATUSES}),
    metrics_json      TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_single_production
    ON model_versions(status) WHERE status = 'production';

CREATE TABLE IF NOT EXISTS training_runs (
    run_id            TEXT PRIMARY KEY,
    parent_version    TEXT REFERENCES model_versions(version),
    candidate_version TEXT,
    status            TEXT NOT NULL CHECK (status IN {TRAINING_STATUSES}),
    manifest_json     TEXT NOT NULL,
    approval_json     TEXT,
    config_json       TEXT NOT NULL,
    error             TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS regression_results (
    regression_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_version TEXT NOT NULL,
    baseline_version  TEXT,
    status            TEXT NOT NULL CHECK (status IN ('PASS', 'FAIL', 'INVALID')),
    report_json       TEXT NOT NULL,
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version TEXT NOT NULL,
    eval_set      TEXT NOT NULL,
    fingerprint   TEXT NOT NULL,
    report_json   TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evaluations_model ON evaluations(model_version, eval_set);

CREATE TABLE IF NOT EXISTS events (
    event_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id  TEXT,
    iteration    INTEGER,
    event_type   TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_campaign ON events(campaign_id, event_id);
"""


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _loads(value: str | None) -> Any:
    return None if value is None else json.loads(value)


class PerceptronDatabase:
    """Typed access to the physical-state SQLite database."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    # ----------------------------------------------------------------- plumbing

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialise(self) -> None:
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(_SCHEMA)
            row = connection.execute("SELECT value FROM schema_info WHERE key = 'schema_version'").fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO schema_info (key, value) VALUES ('schema_version', ?)", (str(DB_SCHEMA_VERSION),)
                )
            elif int(row["value"]) != DB_SCHEMA_VERSION:
                raise StorageError(
                    f"Database {self.path} has schema version {row['value']}, expected {DB_SCHEMA_VERSION}"
                )

    @property
    def schema_version(self) -> int:
        with self.connect() as connection:
            row = connection.execute("SELECT value FROM schema_info WHERE key = 'schema_version'").fetchone()
        return int(row["value"])

    def table_counts(self) -> dict[str, int]:
        tables = ("campaigns", "iterations", "samples", "predictions", "hard_cases", "decisions",
                  "model_versions", "training_runs", "regression_results", "evaluations", "events")
        with self.connect() as connection:
            return {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in tables}

    # ----------------------------------------------------------------- campaigns

    def create_campaign(
        self, campaign_id: str, *, environment: str, objective: str, config: dict[str, Any],
        model_version: str | None = None,
    ) -> None:
        now = utc_now()
        try:
            with self.connect() as connection:
                connection.execute(
                    "INSERT INTO campaigns (campaign_id, environment, objective, status, model_version, "
                    "config_json, created_at, updated_at) VALUES (?, ?, ?, 'created', ?, ?, ?, ?)",
                    (campaign_id, environment, objective, model_version, _dumps(config), now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise StorageError(f"Campaign {campaign_id!r} already exists") from exc

    def update_campaign_status(self, campaign_id: str, status: str) -> None:
        if status not in CAMPAIGN_STATUSES:
            raise StorageError(f"Invalid campaign status {status!r}; expected one of {CAMPAIGN_STATUSES}")
        with self.connect() as connection:
            cursor = connection.execute(
                "UPDATE campaigns SET status = ?, updated_at = ? WHERE campaign_id = ?",
                (status, utc_now(), campaign_id),
            )
            if cursor.rowcount == 0:
                raise StorageError(f"Unknown campaign {campaign_id!r}")

    def get_campaign(self, campaign_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM campaigns WHERE campaign_id = ?", (campaign_id,)).fetchone()
        return None if row is None else self._campaign_row(row)

    def list_campaigns(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM campaigns ORDER BY created_at DESC").fetchall()
        return [self._campaign_row(row) for row in rows]

    @staticmethod
    def _campaign_row(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["config"] = _loads(result.pop("config_json"))
        result["summary"] = _loads(result.pop("summary_json"))
        return result

    def set_campaign_control(self, campaign_id: str, request: str) -> None:
        """Ask a running campaign to pause or stop at its next iteration boundary."""
        if request not in ("none", "pause", "stop"):
            raise StorageError(f"Invalid control request {request!r}")
        with self.connect() as connection:
            cursor = connection.execute(
                "UPDATE campaigns SET control_request = ?, updated_at = ? WHERE campaign_id = ?",
                (request, utc_now(), campaign_id),
            )
            if cursor.rowcount == 0:
                raise StorageError(f"Unknown campaign {campaign_id!r}")

    def set_campaign_summary(self, campaign_id: str, summary: dict[str, Any], model_version: str | None) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE campaigns SET summary_json = ?, model_version = COALESCE(?, model_version), updated_at = ? "
                "WHERE campaign_id = ?",
                (_dumps(summary), model_version, utc_now(), campaign_id),
            )

    # ----------------------------------------------------------------- iterations / decisions

    def upsert_iteration(
        self, campaign_id: str, iteration: int, *, status: str, model_version: str | None,
        metrics: dict[str, Any] | None = None, completed: bool = False,
    ) -> None:
        now = utc_now()
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO iterations (campaign_id, iteration, status, model_version, metrics_json, started_at, "
                "completed_at) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(campaign_id, iteration) DO UPDATE SET "
                "status = excluded.status, model_version = excluded.model_version, "
                "metrics_json = COALESCE(excluded.metrics_json, iterations.metrics_json), "
                "completed_at = excluded.completed_at",
                (campaign_id, iteration, status, model_version, None if metrics is None else _dumps(metrics), now,
                 now if completed else None),
            )

    def list_iterations(self, campaign_id: str | None = None) -> list[dict[str, Any]]:
        query, params = "SELECT * FROM iterations", []
        if campaign_id is not None:
            query += " WHERE campaign_id = ?"
            params.append(campaign_id)
        with self.connect() as connection:
            rows = connection.execute(query + " ORDER BY campaign_id, iteration", params).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["metrics"] = _loads(item.pop("metrics_json"))
            result.append(item)
        return result

    def record_decision(self, campaign_id: str, iteration: int, decision: dict[str, Any]) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO decisions (campaign_id, iteration, decision_json, created_at) VALUES (?, ?, ?, ?)",
                (campaign_id, iteration, _dumps(decision), utc_now()),
            )

    def list_decisions(self, campaign_id: str) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM decisions WHERE campaign_id = ? ORDER BY decision_id", (campaign_id,)
            ).fetchall()
        return [{**dict(row), "decision": _loads(row["decision_json"])} for row in rows]

    # ----------------------------------------------------------------- predictions

    def insert_predictions(self, rows: list[dict[str, Any]]) -> None:
        with self.connect() as connection:
            connection.executemany(
                "INSERT INTO predictions (sample_id, model_version, campaign_id, iteration, decision, "
                "change_probability, predicted_type, predicted_severity, uncertainty, prediction_json, created_at) "
                "VALUES (:sample_id, :model_version, :campaign_id, :iteration, :decision, :change_probability, "
                ":predicted_type, :predicted_severity, :uncertainty, :prediction_json, :created_at)",
                [{**row, "prediction_json": _dumps(row["prediction"]), "created_at": utc_now()} for row in rows],
            )

    def latest_prediction(self, sample_id: str, model_version: str | None = None) -> dict[str, Any] | None:
        query, params = "SELECT * FROM predictions WHERE sample_id = ?", [sample_id]
        if model_version is not None:
            query += " AND model_version = ?"
            params.append(model_version)
        with self.connect() as connection:
            row = connection.execute(query + " ORDER BY prediction_id DESC LIMIT 1", params).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["prediction"] = _loads(result.pop("prediction_json"))
        return result

    def campaign_prediction_table(self, campaign_id: str | None = None) -> list[dict[str, Any]]:
        """Flat join of predictions with sample ground truth, for charts and the scenario explorer."""
        query = (
            "SELECT p.prediction_id, p.sample_id, p.model_version, p.campaign_id, p.iteration, p.decision, "
            "p.change_probability, p.predicted_type, p.predicted_severity, p.uncertainty, "
            "s.environment, s.split, s.state_changed, s.defect_type, s.physical_severity, s.observation_severity, "
            "s.observable, s.scenario_id, s.record_json FROM predictions p JOIN samples s ON s.sample_id = p.sample_id"
        )
        params: list[Any] = []
        if campaign_id is not None:
            query += " WHERE p.campaign_id = ?"
            params.append(campaign_id)
        with self.connect() as connection:
            rows = connection.execute(query + " ORDER BY p.prediction_id", params).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            record = json.loads(item.pop("record_json"))
            item["conditions"] = ",".join(c["name"] for c in record["spec"]["observation"]["conditions"]) or "nominal"
            result.append(item)
        return result

    # ----------------------------------------------------------------- hard cases

    def insert_hard_case(
        self, *, case_id: str, sample_id: str, content_sha256: str, model_version: str,
        failure_category: str, details: dict[str, Any], campaign_id: str | None, iteration: int | None,
    ) -> tuple[str, bool]:
        """Insert a hard case; return (case_id, inserted). Duplicates (same content) return the existing id."""
        with self.connect() as connection:
            existing = connection.execute(
                "SELECT case_id FROM hard_cases WHERE content_sha256 = ?", (content_sha256,)
            ).fetchone()
            if existing is not None:
                return existing["case_id"], False
            connection.execute(
                "INSERT INTO hard_cases (case_id, sample_id, content_sha256, campaign_id, iteration, model_version, "
                "failure_category, details_json, label_status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'auto_verified_simulator', ?)",
                (case_id, sample_id, content_sha256, campaign_id, iteration, model_version, failure_category,
                 _dumps(details), utc_now()),
            )
        return case_id, True

    def list_hard_cases(
        self, *, campaign_id: str | None = None, label_status: str | None = None,
        failure_category: str | None = None, case_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        query = (
            "SELECT h.*, s.environment, s.state_changed, s.defect_type, s.observation_severity, s.scenario_id "
            "FROM hard_cases h JOIN samples s ON s.sample_id = h.sample_id WHERE 1 = 1"
        )
        params: list[Any] = []
        for column, value in (("h.campaign_id", campaign_id), ("h.label_status", label_status),
                              ("h.failure_category", failure_category)):
            if value is not None:
                query += f" AND {column} = ?"
                params.append(value)
        if case_ids is not None:
            if not case_ids:
                return []
            query += f" AND h.case_id IN ({','.join('?' * len(case_ids))})"
            params.extend(case_ids)
        with self.connect() as connection:
            rows = connection.execute(query + " ORDER BY h.created_at", params).fetchall()
        return [{**{k: row[k] for k in row.keys() if k != "details_json"}, "details": _loads(row["details_json"])}
                for row in rows]

    def review_hard_cases(self, case_ids: list[str], *, status: str, reviewer: str, note: str = "") -> int:
        if status not in ("human_approved", "human_rejected", "auto_verified_simulator"):
            raise StorageError(f"Invalid review status {status!r}")
        if status != "auto_verified_simulator" and not reviewer.strip():
            raise StorageError("A reviewer name is required for human review")
        with self.connect() as connection:
            cursor = connection.executemany(
                "UPDATE hard_cases SET label_status = ?, reviewer = ?, review_note = ?, reviewed_at = ? "
                "WHERE case_id = ?",
                [(status, reviewer or None, note or None, utc_now(), case_id) for case_id in case_ids],
            )
            return cursor.rowcount

    # ----------------------------------------------------------------- training runs

    def create_training_run(
        self, run_id: str, *, parent_version: str, manifest: dict[str, Any], config: dict[str, Any]
    ) -> None:
        now = utc_now()
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO training_runs (run_id, parent_version, status, manifest_json, config_json, created_at, "
                "updated_at) VALUES (?, ?, 'proposed', ?, ?, ?, ?)",
                (run_id, parent_version, _dumps(manifest), _dumps(config), now, now),
            )

    def update_training_run(
        self, run_id: str, *, status: str, approval: dict[str, Any] | None = None,
        candidate_version: str | None = None, error: str | None = None,
    ) -> None:
        if status not in TRAINING_STATUSES:
            raise StorageError(f"Invalid training status {status!r}")
        with self.connect() as connection:
            cursor = connection.execute(
                "UPDATE training_runs SET status = ?, approval_json = COALESCE(?, approval_json), "
                "candidate_version = COALESCE(?, candidate_version), error = ?, updated_at = ? WHERE run_id = ?",
                (status, None if approval is None else _dumps(approval), candidate_version, error, utc_now(), run_id),
            )
            if cursor.rowcount == 0:
                raise StorageError(f"Unknown training run {run_id!r}")

    def get_training_run(self, run_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM training_runs WHERE run_id = ?", (run_id,)).fetchone()
        return None if row is None else self._training_row(row)

    def list_training_runs(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM training_runs ORDER BY created_at DESC").fetchall()
        return [self._training_row(row) for row in rows]

    @staticmethod
    def _training_row(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        for key in ("manifest", "approval", "config"):
            result[key] = _loads(result.pop(f"{key}_json"))
        return result

    # ----------------------------------------------------------------- regression / evaluation

    def record_regression(
        self, *, candidate_version: str, baseline_version: str | None, status: str, report: dict[str, Any]
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO regression_results (candidate_version, baseline_version, status, report_json, "
                "created_at) VALUES (?, ?, ?, ?, ?)",
                (candidate_version, baseline_version, status, _dumps(report), utc_now()),
            )
            return int(cursor.lastrowid)

    def list_regressions(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM regression_results ORDER BY regression_id DESC").fetchall()
        return [{**{k: row[k] for k in row.keys() if k != "report_json"}, "report": _loads(row["report_json"])}
                for row in rows]

    def record_evaluation(self, *, model_version: str, eval_set: str, fingerprint: str,
                          report: dict[str, Any]) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO evaluations (model_version, eval_set, fingerprint, report_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (model_version, eval_set, fingerprint, _dumps(report), utc_now()),
            )
            return int(cursor.lastrowid)

    def latest_evaluations(self) -> list[dict[str, Any]]:
        """Most recent evaluation report per (model_version, eval_set)."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT e.* FROM evaluations e JOIN (SELECT model_version, eval_set, MAX(evaluation_id) AS id "
                "FROM evaluations GROUP BY model_version, eval_set) latest ON latest.id = e.evaluation_id "
                "ORDER BY e.model_version, e.eval_set"
            ).fetchall()
        return [{**{k: row[k] for k in row.keys() if k != "report_json"}, "report": _loads(row["report_json"])}
                for row in rows]

    # ----------------------------------------------------------------- events

    def record_event(
        self, event_type: str, payload: dict[str, Any], *, campaign_id: str | None = None,
        iteration: int | None = None,
    ) -> int:
        if not event_type:
            raise StorageError("event_type must be non-empty")
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO events (campaign_id, iteration, event_type, payload_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (campaign_id, iteration, event_type, _dumps(payload), utc_now()),
            )
            return int(cursor.lastrowid)

    def list_events(
        self, *, campaign_id: str | None = None, after_event_id: int = 0, limit: int = 200
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM events WHERE event_id > ?"
        params: list[Any] = [after_event_id]
        if campaign_id is not None:
            query += " AND campaign_id = ?"
            params.append(campaign_id)
        query += " ORDER BY event_id ASC LIMIT ?"
        params.append(limit)
        with self.connect() as connection:
            rows = connection.execute(query, params).fetchall()
        events = []
        for row in rows:
            event = dict(row)
            event["payload"] = _loads(event.pop("payload_json"))
            events.append(event)
        return events

    # ----------------------------------------------------------------- samples

    def insert_sample(
        self, record: SampleRecord, *, campaign_id: str | None = None, iteration: int | None = None
    ) -> bool:
        """Insert a sample; return False if an identical sample already exists.

        Raises ``ReproducibilityError`` if a sample with the same ID was stored
        with different content (the generator is not deterministic), and
        ``StorageError`` if the same rendering is being reassigned to another split.
        """
        with self.connect() as connection:
            existing = connection.execute(
                "SELECT split, content_sha256 FROM samples WHERE sample_id = ?", (record.sample_id,)
            ).fetchone()
            if existing is not None:
                if (
                    existing["content_sha256"] and record.content_sha256
                    and existing["content_sha256"] != record.content_sha256
                ):
                    raise ReproducibilityError(
                        f"Sample {record.sample_id} was regenerated with different content "
                        f"({existing['content_sha256'][:12]} vs {record.content_sha256[:12]})"
                    )
                if existing["split"] != record.split.value:
                    raise StorageError(
                        f"Sample {record.sample_id} already belongs to split {existing['split']!r}; "
                        f"refusing to also place it in {record.split.value!r} (data leakage)"
                    )
                return False
            ground_truth = record.ground_truth
            connection.execute(
                "INSERT INTO samples (sample_id, scenario_id, environment, split, seed, generator_version, "
                "state_changed, defect_type, physical_severity, observation_severity, observable, "
                "geometry_modified, campaign_id, iteration, artifact_path, content_sha256, record_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.sample_id, record.scenario_id, record.environment, record.split.value, record.seed,
                    record.generator_version, int(ground_truth.state_changed), ground_truth.defect_type.value,
                    record.physical_severity, record.observation_severity, int(ground_truth.observable),
                    int(record.geometry_modified), campaign_id, iteration, record.artifact_path,
                    record.content_sha256, record.model_dump_json(), record.created_at,
                ),
            )
            return True

    def get_sample(self, sample_id: str) -> SampleRecord | None:
        with self.connect() as connection:
            row = connection.execute("SELECT record_json FROM samples WHERE sample_id = ?", (sample_id,)).fetchone()
        return None if row is None else SampleRecord.model_validate_json(row["record_json"])

    def count_samples(self, *, environment: str | None = None, split: str | None = None) -> int:
        query, params = "SELECT COUNT(*) FROM samples WHERE 1 = 1", []
        if environment is not None:
            query += " AND environment = ?"
            params.append(environment)
        if split is not None:
            query += " AND split = ?"
            params.append(split)
        with self.connect() as connection:
            return int(connection.execute(query, params).fetchone()[0])

    def list_samples(
        self, *, environment: str | None = None, split: str | None = None, campaign_id: str | None = None,
        state_changed: bool | None = None, observable: bool | None = None, condition: str | None = None,
        limit: int = 200, offset: int = 0,
    ) -> list[dict[str, Any]]:
        query = ("SELECT sample_id, scenario_id, environment, split, seed, state_changed, defect_type, "
                 "physical_severity, observation_severity, observable, geometry_modified, campaign_id, iteration, "
                 "content_sha256, record_json FROM samples WHERE 1 = 1")
        params: list[Any] = []
        for column, value in (("environment", environment), ("split", split), ("campaign_id", campaign_id)):
            if value is not None:
                query += f" AND {column} = ?"
                params.append(value)
        if state_changed is not None:
            query += " AND state_changed = ?"
            params.append(int(state_changed))
        if observable is not None:
            query += " AND observable = ?"
            params.append(int(observable))
        if condition:
            query += " AND record_json LIKE ?"
            params.append(f'%"name":"{condition}"%')
        query += " ORDER BY created_at, sample_id LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self.connect() as connection:
            rows = connection.execute(query, params).fetchall()
        result = []
        for row in rows:
            item = {k: row[k] for k in row.keys() if k != "record_json"}
            record = json.loads(row["record_json"])
            item["conditions"] = ", ".join(
                f"{c['name']}={c['severity']:.2f}" for c in record["spec"]["observation"]["conditions"]) or "nominal"
            result.append(item)
        return result

    def samples_sharing_content(self) -> list[dict[str, Any]]:
        """Groups of distinct samples whose pixel content is identical (leakage / duplicate check)."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT content_sha256, GROUP_CONCAT(sample_id) AS sample_ids, GROUP_CONCAT(DISTINCT split) AS splits "
                "FROM samples WHERE content_sha256 IS NOT NULL GROUP BY content_sha256 HAVING COUNT(*) > 1"
            ).fetchall()
        return [
            {"content_sha256": row["content_sha256"], "sample_ids": row["sample_ids"].split(","),
             "splits": row["splits"].split(",")}
            for row in rows
        ]

    # ----------------------------------------------------------------- model registry

    def register_model_version(
        self, version: str, *, checkpoint_path: str, checkpoint_sha256: str,
        parent_version: str | None = None, training_run_id: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now()
        try:
            with self.connect() as connection:
                connection.execute(
                    "INSERT INTO model_versions (version, parent_version, checkpoint_path, checkpoint_sha256, "
                    "training_run_id, status, metrics_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 'candidate', ?, ?, ?)",
                    (version, parent_version, checkpoint_path, checkpoint_sha256, training_run_id,
                     None if metrics is None else _dumps(metrics), now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise StorageError(f"Could not register model {version!r}: {exc}") from exc

    def set_model_status(self, version: str, status: str) -> None:
        if status not in MODEL_STATUSES:
            raise StorageError(f"Invalid model status {status!r}; expected one of {MODEL_STATUSES}")
        if status == "production":
            raise StorageError("Use promote_to_production() so the previous production model is archived")
        with self.connect() as connection:
            cursor = connection.execute(
                "UPDATE model_versions SET status = ?, updated_at = ? WHERE version = ?",
                (status, utc_now(), version),
            )
            if cursor.rowcount == 0:
                raise StorageError(f"Unknown model version {version!r}")

    def promote_to_production(self, version: str) -> str | None:
        """Make ``version`` the production model atomically; return the version it replaced."""
        now = utc_now()
        with self.connect() as connection:
            target = connection.execute("SELECT status FROM model_versions WHERE version = ?", (version,)).fetchone()
            if target is None:
                raise StorageError(f"Unknown model version {version!r}")
            if target["status"] == "rejected":
                raise StorageError(f"Model {version!r} was rejected and cannot be promoted")
            previous = connection.execute(
                "SELECT version FROM model_versions WHERE status = 'production'"
            ).fetchone()
            if previous is not None and previous["version"] == version:
                return None
            if previous is not None:
                connection.execute(
                    "UPDATE model_versions SET status = 'archived', updated_at = ? WHERE version = ?",
                    (now, previous["version"]),
                )
            connection.execute(
                "UPDATE model_versions SET status = 'production', updated_at = ? WHERE version = ?", (now, version)
            )
        return None if previous is None else previous["version"]

    def get_model_version(self, version: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM model_versions WHERE version = ?", (version,)).fetchone()
        return None if row is None else self._model_row(row)

    def get_production_model(self) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM model_versions WHERE status = 'production'").fetchone()
        return None if row is None else self._model_row(row)

    def list_model_versions(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM model_versions ORDER BY created_at ASC").fetchall()
        return [self._model_row(row) for row in rows]

    @staticmethod
    def _model_row(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["metrics"] = _loads(result.pop("metrics_json"))
        return result
