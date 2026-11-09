from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = 1


class HardCaseRepository:
    """
    SQLite repository for hard-case metadata.

    Image and annotation files are managed separately by HardCaseStore.
    This class is responsible only for database operations.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._initialize()

    # -----------------------------------------------------------------
    # Connection management
    # -----------------------------------------------------------------

    def connect(self) -> sqlite3.Connection:
        """
        Create a new SQLite connection.

        Each operation gets its own connection to avoid sharing
        connection state across callers.
        """

        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30
        )

        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")

        return conn

    # -----------------------------------------------------------------
    # Schema initialization
    # -----------------------------------------------------------------

    def _initialize(self) -> None:
        """
        Initialize the database schema and indexes.

        The schema version allows future migrations without silently
        accepting incompatible database structures.
        """

        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_info (
                    singleton INTEGER PRIMARY KEY
                        CHECK (singleton = 1),

                    version INTEGER NOT NULL
                );

                INSERT OR IGNORE INTO schema_info (
                    singleton,
                    version
                )
                VALUES (1, 1);


                CREATE TABLE IF NOT EXISTS hard_cases (
                    case_id TEXT PRIMARY KEY,

                    image_id TEXT NOT NULL,

                    domain TEXT NOT NULL,

                    status TEXT NOT NULL
                        CHECK (status = 'verified_failure'),

                    failure_types_json TEXT NOT NULL,

                    image_path TEXT NOT NULL,

                    annotation_path TEXT NOT NULL,

                    image_sha256 TEXT NOT NULL,

                    created_at TEXT NOT NULL,

                    model_version TEXT,

                    tags_json TEXT NOT NULL,

                    metadata_json TEXT NOT NULL,

                    UNIQUE(domain, image_sha256)
                );


                CREATE INDEX IF NOT EXISTS idx_hard_cases_domain
                    ON hard_cases(domain);

                CREATE INDEX IF NOT EXISTS idx_hard_cases_created
                    ON hard_cases(created_at);

                CREATE INDEX IF NOT EXISTS idx_hard_cases_hash
                    ON hard_cases(image_sha256);


                CREATE TABLE IF NOT EXISTS hard_case_classes (
                    case_id TEXT NOT NULL,

                    class_id TEXT NOT NULL,

                    role TEXT NOT NULL
                        CHECK (
                            role IN (
                                'prediction',
                                'ground_truth'
                            )
                        ),

                    PRIMARY KEY (
                        case_id,
                        class_id,
                        role
                    ),

                    FOREIGN KEY(case_id)
                        REFERENCES hard_cases(case_id)
                        ON DELETE CASCADE
                );


                CREATE INDEX IF NOT EXISTS idx_hard_case_classes_lookup
                    ON hard_case_classes(class_id, role);
                """
            )

            row = conn.execute(
                """
                SELECT version
                FROM schema_info
                WHERE singleton = 1
                """
            ).fetchone()

            if row is None:
                raise RuntimeError(
                    "Database schema version could not be read."
                )

            if row["version"] != SCHEMA_VERSION:
                raise RuntimeError(
                    f"Unsupported database schema version "
                    f"{row['version']}. "
                    f"Expected {SCHEMA_VERSION}."
                )

    # -----------------------------------------------------------------
    # Duplicate lookup
    # -----------------------------------------------------------------

    def find_duplicate(
        self,
        domain: str,
        image_sha256: str
    ) -> Optional[str]:
        """
        Find an existing case with the same image hash in a domain.

        Returns:
            Existing case_id if found, otherwise None.
        """

        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT case_id
                FROM hard_cases
                WHERE domain = ?
                  AND image_sha256 = ?
                """,
                (domain, image_sha256)
            ).fetchone()

            return row["case_id"] if row else None

    # -----------------------------------------------------------------
    # Insert
    # -----------------------------------------------------------------

    def insert_case(
        self,
        row: Dict[str, Any],
        class_rows: List[tuple]
    ) -> None:
        """
        Insert a hard-case record and its associated class IDs.

        Both operations execute within the same SQLite transaction.
        """

        with self.connect() as conn:

            conn.execute(
                """
                INSERT INTO hard_cases (
                    case_id,
                    image_id,
                    domain,
                    status,
                    failure_types_json,
                    image_path,
                    annotation_path,
                    image_sha256,
                    created_at,
                    model_version,
                    tags_json,
                    metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["case_id"],
                    row["image_id"],
                    row["domain"],
                    row["status"],
                    json.dumps(
                        row["failure_types"],
                        sort_keys=True
                    ),
                    row["image_path"],
                    row["annotation_path"],
                    row["image_sha256"],
                    row["created_at"],
                    row["model_version"],
                    json.dumps(
                        row["tags"],
                        sort_keys=True
                    ),
                    json.dumps(
                        row["metadata"],
                        sort_keys=True
                    ),
                )
            )

            conn.executemany(
                """
                INSERT INTO hard_case_classes (
                    case_id,
                    class_id,
                    role
                )
                VALUES (?, ?, ?)
                """,
                [
                    (
                        row["case_id"],
                        str(class_id),
                        role
                    )
                    for class_id, role in class_rows
                ]
            )

    # -----------------------------------------------------------------
    # Retrieve
    # -----------------------------------------------------------------

    def get_row(
        self,
        case_id: str
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a single case's database metadata."""

        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM hard_cases
                WHERE case_id = ?
                """,
                (case_id,)
            ).fetchone()

            return dict(row) if row else None

    # -----------------------------------------------------------------
    # List and filter
    # -----------------------------------------------------------------

    def list_rows(
        self,
        domain: Optional[str] = None,
        failure_type: Optional[str] = None,
        class_id: Optional[Any] = None,
        tag: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """
        Retrieve cases using optional filters.

        Supported filters:
            domain
            failure_type
            class_id
            tag

        Results are ordered by creation time, newest first.
        """

        clauses = []
        params = []

        if domain is not None:
            clauses.append("h.domain = ?")
            params.append(domain)

        if failure_type is not None:
            clauses.append(
                """
                EXISTS (
                    SELECT 1
                    FROM json_each(h.failure_types_json)
                    WHERE json_each.value = ?
                )
                """
            )
            params.append(failure_type)

        if class_id is not None:
            clauses.append(
                """
                EXISTS (
                    SELECT 1
                    FROM hard_case_classes c
                    WHERE c.case_id = h.case_id
                      AND c.class_id = ?
                )
                """
            )
            params.append(str(class_id))

        if tag is not None:
            clauses.append(
                """
                EXISTS (
                    SELECT 1
                    FROM json_each(h.tags_json)
                    WHERE json_each.value = ?
                )
                """
            )
            params.append(tag)

        where_clause = ""

        if clauses:
            where_clause = " WHERE " + " AND ".join(clauses)

        query = f"""
            SELECT h.*
            FROM hard_cases h
            {where_clause}
            ORDER BY h.created_at DESC
            LIMIT ?
            OFFSET ?
        """

        params.extend([limit, offset])

        with self.connect() as conn:
            rows = conn.execute(
                query,
                params
            ).fetchall()

            return [
                dict(row)
                for row in rows
            ]

    # -----------------------------------------------------------------
    # Delete
    # -----------------------------------------------------------------

    def delete_row(
        self,
        case_id: str
    ) -> bool:
        """
        Delete a case's database record.

        Associated class entries are deleted automatically through
        the foreign-key ON DELETE CASCADE constraint.

        Returns:
            True if a record was deleted, otherwise False.
        """

        with self.connect() as conn:
            cursor = conn.execute(
                """
                DELETE FROM hard_cases
                WHERE case_id = ?
                """,
                (case_id,)
            )

            return cursor.rowcount > 0

    # -----------------------------------------------------------------
    # Integrity support
    # -----------------------------------------------------------------

    def all_rows(self) -> List[Dict[str, Any]]:
        """Retrieve all case metadata for integrity verification."""

        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM hard_cases
                """
            ).fetchall()

            return [
                dict(row)
                for row in rows
            ]