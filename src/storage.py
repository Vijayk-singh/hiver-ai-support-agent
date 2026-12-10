"""Small SQLite persistence layer for support interactions and reviewer feedback.

SQLite keeps the demo self-contained. The schema and repository methods use
plain SQL so the persistence boundary can later be adapted to another RDBMS.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "support_agent.db"


def _db_path(db_path: str | Path | None = None) -> Path:
    configured = db_path or os.getenv("SUPPORT_DB_PATH") or DEFAULT_DB_PATH
    return Path(configured).expanduser()


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = _db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _connection(db_path: str | Path | None = None):
    """Close connections reliably while preserving sqlite transaction handling."""
    connection = _connect(db_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_db(db_path: str | Path | None = None) -> None:
    """Create the interaction and feedback tables if they do not exist."""
    with _connection(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS support_cases (
                case_id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_text TEXT NOT NULL,
                primary_intent TEXT,
                secondary_intent TEXT,
                decision TEXT NOT NULL,
                confidence REAL,
                risk_level TEXT,
                priority TEXT,
                suggested_team TEXT,
                drafted_reply TEXT,
                reply_method TEXT,
                target_channel TEXT,
                verifier_audit_json TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_support_cases_created
                ON support_cases(created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_support_cases_decision
                ON support_cases(decision, created_at DESC);

            CREATE TABLE IF NOT EXISTS case_feedback (
                feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id INTEGER NOT NULL,
                outcome TEXT NOT NULL CHECK (
                    outcome IN ('CORRECT', 'INCORRECT', 'NEEDS_HUMAN')
                ),
                reviewer TEXT NOT NULL,
                notes TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(case_id) REFERENCES support_cases(case_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_case_feedback_case
                ON case_feedback(case_id, created_at DESC);
            """
        )


def save_case(result: Mapping[str, Any], db_path: str | Path | None = None) -> int:
    """Persist one inference result and return its generated case ID."""
    initialize_db(db_path)

    escalation = result.get("escalation") or {}
    if hasattr(escalation, "model_dump"):
        escalation = escalation.model_dump()
    if not isinstance(escalation, Mapping):
        escalation = {}

    verifier_audit = result.get("verifier_audit")
    audit_json = (
        json.dumps(verifier_audit, ensure_ascii=False, default=str)
        if verifier_audit is not None
        else None
    )

    with _connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO support_cases (
                customer_text, primary_intent, secondary_intent,
                decision, confidence, risk_level, priority, suggested_team,
                drafted_reply, reply_method, target_channel, verifier_audit_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(result.get("customer_text", "")),
                result.get("intent"),
                result.get("secondary_intent"),
                escalation.get("decision", "AUTO_HANDLE"),
                escalation.get("confidence"),
                escalation.get("risk_level"),
                escalation.get("priority"),
                escalation.get("suggested_team"),
                result.get("drafted_reply"),
                result.get("reply_method"),
                result.get("target_channel"),
                audit_json,
            ),
        )
        return int(cursor.lastrowid)


def list_recent_cases(
    limit: int = 20, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Return recent cases with their latest reviewer outcome, if available."""
    safe_limit = max(1, min(int(limit), 100))
    initialize_db(db_path)

    with _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT c.case_id, c.customer_text, c.primary_intent,
                   c.decision, c.confidence, c.risk_level, c.priority,
                   c.suggested_team, c.created_at,
                   (
                       SELECT f.outcome
                       FROM case_feedback AS f
                       WHERE f.case_id = c.case_id
                       ORDER BY f.created_at DESC, f.feedback_id DESC
                       LIMIT 1
                   ) AS latest_feedback
            FROM support_cases AS c
            ORDER BY c.created_at DESC, c.case_id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
        return [dict(row) for row in rows]


def record_feedback(
    case_id: int,
    outcome: str,
    reviewer: str = "demo-reviewer",
    notes: str = "",
    db_path: str | Path | None = None,
) -> int:
    """Record a human review. Raises ValueError for invalid input or case ID."""
    allowed_outcomes = {"CORRECT", "INCORRECT", "NEEDS_HUMAN"}
    if outcome not in allowed_outcomes:
        raise ValueError(f"outcome must be one of: {', '.join(sorted(allowed_outcomes))}")
    if not reviewer or not reviewer.strip():
        raise ValueError("reviewer is required")
    if len(notes) > 2000:
        raise ValueError("notes must be 2000 characters or fewer")

    initialize_db(db_path)
    with _connect(db_path) as connection:
        exists = connection.execute(
            "SELECT 1 FROM support_cases WHERE case_id = ?", (case_id,)
        ).fetchone()
        if exists is None:
            raise ValueError("case_id does not exist")

        cursor = connection.execute(
            """
            INSERT INTO case_feedback (case_id, outcome, reviewer, notes)
            VALUES (?, ?, ?, ?)
            """,
            (case_id, outcome, reviewer.strip(), notes.strip()),
        )
        return int(cursor.lastrowid)
