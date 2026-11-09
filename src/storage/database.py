"""Small SQLite event store for campaign and agent history."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ExperimentStore:
    def __init__(self, db_path: str | Path = "database/experiments.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialise(self) -> None:
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS campaigns (
                campaign_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                objective TEXT NOT NULL,
                max_iterations INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'running'
            )""")
            conn.execute("""CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                campaign_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(campaign_id) REFERENCES campaigns(campaign_id)
            )""")

    def create_campaign(self, campaign_id: str, domain: str, objective: str, max_iterations: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO campaigns VALUES (?, ?, ?, ?, ?, 'running')",
                (campaign_id, domain, objective, max_iterations, datetime.now(timezone.utc).isoformat()),
            )

    def set_status(self, campaign_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE campaigns SET status=? WHERE campaign_id=?", (status, campaign_id))

    def record_event(self, campaign_id: str, event_type: str, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO events(campaign_id,event_type,payload_json,created_at) VALUES(?,?,?,?)",
                (campaign_id, event_type, json.dumps(payload, default=str), datetime.now(timezone.utc).isoformat()),
            )

    def recent_events(self, campaign_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT event_type,payload_json,created_at FROM events WHERE campaign_id=? ORDER BY event_id DESC LIMIT ?",
                (campaign_id, limit),
            ).fetchall()
        return [
            {"event_type": row["event_type"], "payload": json.loads(row["payload_json"]), "created_at": row["created_at"]}
            for row in reversed(rows)
        ]

    def campaign_summary(self, campaign_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            campaign = conn.execute("SELECT * FROM campaigns WHERE campaign_id=?", (campaign_id,)).fetchone()
        if campaign is None:
            return {"campaign": None, "events": []}
        return {"campaign": dict(campaign), "events": self.recent_events(campaign_id)}
