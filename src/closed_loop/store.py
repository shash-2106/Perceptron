"""SQLite persistence for closed-loop runs, live events, hard cases, models and evaluations.

Everything the website shows is read from here (or from files referenced here), so all
history survives restarts. Concurrent access: WAL mode, one writer process at a time.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.closed_loop.domains import PROJECT_ROOT, get_domain, relpath

ROOT = PROJECT_ROOT / "artifacts" / "closed_loop"
DB_PATH = ROOT / "perceptron.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, domain TEXT NOT NULL, image TEXT NOT NULL, status TEXT NOT NULL,
  stage TEXT, config TEXT NOT NULL, parent_model TEXT, candidate_model TEXT, summary TEXT,
  error TEXT, pid INTEGER, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, ts TEXT NOT NULL, kind TEXT NOT NULL,
  stage TEXT, message TEXT, payload TEXT);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id, id);
CREATE TABLE IF NOT EXISTS hard_cases (
  case_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, domain TEXT NOT NULL, origin TEXT NOT NULL,
  source_image TEXT NOT NULL, condition TEXT NOT NULL, severity REAL NOT NULL, seed INTEGER NOT NULL,
  image_path TEXT NOT NULL, sha256 TEXT NOT NULL, status TEXT NOT NULL, approval TEXT NOT NULL,
  failure_types TEXT NOT NULL, n_objects INTEGER NOT NULL, n_failed INTEGER NOT NULL,
  ground_truth TEXT NOT NULL, pred_before TEXT NOT NULL, pred_after TEXT, model_before TEXT NOT NULL,
  model_after TEXT, reviewer TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS hard_cases_run ON hard_cases(run_id);
CREATE TABLE IF NOT EXISTS models (
  version TEXT PRIMARY KEY, domain TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL,
  parent TEXT, run_id TEXT, status TEXT NOT NULL, is_current INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evaluations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, domain TEXT NOT NULL, model_version TEXT NOT NULL,
  eval_set TEXT NOT NULL, summary TEXT NOT NULL, objects TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS heldout_sets (
  run_id TEXT PRIMARY KEY, domain TEXT NOT NULL, items TEXT NOT NULL, created_at TEXT NOT NULL);
"""

JSON_FIELDS = {"config", "summary", "payload", "failure_types", "ground_truth", "pred_before", "pred_after",
               "objects", "items"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    out = dict(row)
    for key in JSON_FIELDS & out.keys():
        if out[key] is not None:
            out[key] = json.loads(out[key])
    return out


class Store:
    def __init__(self, path: Path = DB_PATH) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    # ------------------------------------------------------------------ runs
    def create_run(self, run_id: str, domain: str, image: str, config: dict, parent_model: str) -> None:
        with self.connect() as c:
            c.execute("INSERT INTO runs (run_id, domain, image, status, stage, config, parent_model, summary, "
                      "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (run_id, domain, image, "queued", None, json.dumps(config), parent_model, json.dumps({}),
                       now(), now()))

    def update_run(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = now()
        sets = ", ".join(f"{k} = ?" for k in fields)
        values = [json.dumps(v) if k in JSON_FIELDS else v for k, v in fields.items()]
        with self.connect() as c:
            c.execute(f"UPDATE runs SET {sets} WHERE run_id = ?", (*values, run_id))

    def merge_summary(self, run_id: str, **updates: Any) -> dict:
        summary = (self.get_run(run_id) or {}).get("summary") or {}
        summary.update(updates)
        self.update_run(run_id, summary=summary)
        return summary

    def get_run(self, run_id: str) -> dict | None:
        with self.connect() as c:
            return _row(c.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone())

    def list_runs(self, domain: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM runs", ()
        if domain:
            sql, args = sql + " WHERE domain = ?", (domain,)
        with self.connect() as c:
            return [_row(r) for r in c.execute(sql + " ORDER BY created_at DESC", args)]

    def active_runs(self) -> list[dict]:
        with self.connect() as c:
            return [_row(r) for r in c.execute(
                "SELECT * FROM runs WHERE status IN ('queued','running') ORDER BY created_at")]

    # ------------------------------------------------------------------ events
    def add_event(self, run_id: str, kind: str, stage: str | None = None, message: str = "",
                  payload: dict | None = None) -> int:
        with self.connect() as c:
            cursor = c.execute("INSERT INTO events (run_id, ts, kind, stage, message, payload) VALUES (?,?,?,?,?,?)",
                               (run_id, now(), kind, stage, message, json.dumps(payload or {})))
            return int(cursor.lastrowid)

    def events(self, run_id: str, after: int = 0, limit: int = 2000) -> list[dict]:
        with self.connect() as c:
            return [_row(r) for r in c.execute(
                "SELECT * FROM events WHERE run_id = ? AND id > ? ORDER BY id LIMIT ?", (run_id, after, limit))]

    # ------------------------------------------------------------------ hard cases
    def add_hard_case(self, case: dict) -> None:
        columns = list(case)
        values = [json.dumps(case[k]) if k in JSON_FIELDS else case[k] for k in columns]
        with self.connect() as c:
            c.execute(f"INSERT OR REPLACE INTO hard_cases ({', '.join(columns)}) VALUES "
                      f"({', '.join('?' * len(columns))})", values)

    def update_hard_case(self, case_id: str, **fields: Any) -> None:
        sets = ", ".join(f"{k} = ?" for k in fields)
        values = [json.dumps(v) if k in JSON_FIELDS else v for k, v in fields.items()]
        with self.connect() as c:
            c.execute(f"UPDATE hard_cases SET {sets} WHERE case_id = ?", (*values, case_id))

    def hard_cases(self, **filters: Any) -> list[dict]:
        clauses, args = [], []
        for key in ("run_id", "domain", "condition", "approval", "status", "origin"):
            if filters.get(key):
                clauses.append(f"{key} = ?")
                args.append(filters[key])
        if filters.get("failure_type"):
            clauses.append("failure_types LIKE ?")
            args.append(f'%"{filters["failure_type"]}"%')
        if filters.get("severity_min") is not None:
            clauses.append("severity >= ?")
            args.append(float(filters["severity_min"]))
        if filters.get("severity_max") is not None:
            clauses.append("severity <= ?")
            args.append(float(filters["severity_max"]))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as c:
            return [_row(r) for r in c.execute(f"SELECT * FROM hard_cases{where} ORDER BY created_at DESC, case_id",
                                               args)]

    # ------------------------------------------------------------------ models
    def ensure_base_model(self, domain: str) -> dict:
        version = f"{domain}-base"
        existing = self.get_model(version)
        if existing:
            return existing
        dom = get_domain(domain)
        path = PROJECT_ROOT / dom.base_checkpoint
        with self.connect() as c:
            current = c.execute("SELECT 1 FROM models WHERE domain = ? AND is_current = 1", (domain,)).fetchone()
            c.execute("INSERT INTO models (version, domain, path, sha256, parent, run_id, status, is_current, "
                      "created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                      (version, domain, relpath(path), sha256_file(path), None, None, "base",
                       0 if current else 1, now()))
        return self.get_model(version)

    def register_model(self, version: str, domain: str, path: Path, parent: str, run_id: str, status: str) -> dict:
        with self.connect() as c:
            c.execute("INSERT OR REPLACE INTO models (version, domain, path, sha256, parent, run_id, status, "
                      "is_current, created_at) VALUES (?,?,?,?,?,?,?,0,?)",
                      (version, domain, relpath(path), sha256_file(path), parent, run_id, status, now()))
        return self.get_model(version)

    def set_model_status(self, version: str, status: str) -> None:
        with self.connect() as c:
            c.execute("UPDATE models SET status = ? WHERE version = ?", (status, version))

    def promote(self, version: str) -> None:
        model = self.get_model(version)
        with self.connect() as c:
            c.execute("UPDATE models SET is_current = 0 WHERE domain = ?", (model["domain"],))
            c.execute("UPDATE models SET is_current = 1, status = CASE WHEN status = 'base' THEN 'base' "
                      "ELSE 'promoted' END WHERE version = ?", (version,))

    def get_model(self, version: str) -> dict | None:
        with self.connect() as c:
            return _row(c.execute("SELECT * FROM models WHERE version = ?", (version,)).fetchone())

    def current_model(self, domain: str) -> dict:
        self.ensure_base_model(domain)
        with self.connect() as c:
            return _row(c.execute("SELECT * FROM models WHERE domain = ? AND is_current = 1", (domain,)).fetchone())

    def models(self, domain: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM models", ()
        if domain:
            sql, args = sql + " WHERE domain = ?", (domain,)
        with self.connect() as c:
            return [_row(r) for r in c.execute(sql + " ORDER BY created_at", args)]

    # ------------------------------------------------------------------ evaluations
    def add_evaluation(self, run_id: str | None, domain: str, model_version: str, eval_set: str, summary: dict,
                       objects: list[dict]) -> None:
        with self.connect() as c:
            c.execute("INSERT INTO evaluations (run_id, domain, model_version, eval_set, summary, objects, "
                      "created_at) VALUES (?,?,?,?,?,?,?)",
                      (run_id, domain, model_version, eval_set, json.dumps(summary), json.dumps(objects), now()))

    def evaluation(self, run_id: str | None, model_version: str, eval_set: str) -> dict | None:
        sql = "SELECT * FROM evaluations WHERE model_version = ? AND eval_set = ?"
        args: tuple = (model_version, eval_set)
        if run_id is not None:
            sql, args = sql + " AND run_id = ?", (*args, run_id)
        with self.connect() as c:
            return _row(c.execute(sql + " ORDER BY id DESC LIMIT 1", args).fetchone())

    def save_heldout(self, run_id: str, domain: str, items: list[dict]) -> None:
        with self.connect() as c:
            c.execute("INSERT OR REPLACE INTO heldout_sets (run_id, domain, items, created_at) VALUES (?,?,?,?)",
                      (run_id, domain, json.dumps(items), now()))

    def heldout(self, run_id: str) -> list[dict]:
        with self.connect() as c:
            row = _row(c.execute("SELECT * FROM heldout_sets WHERE run_id = ?", (run_id,)).fetchone())
        return row["items"] if row else []
