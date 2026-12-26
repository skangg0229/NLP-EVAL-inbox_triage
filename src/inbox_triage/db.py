"""SQLite storage for emails.

Plain ``sqlite3`` with hand-written SQL. Label logic lives in ``labels.py``.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inbox_triage.parsing import PARSER_VERSION, ParsedEmail

SCHEMA = """
CREATE TABLE IF NOT EXISTS emails (
    id             TEXT PRIMARY KEY,   -- Gmail message id
    thread_id      TEXT NOT NULL,
    sender         TEXT NOT NULL,      -- "Name <addr>"
    sender_email   TEXT NOT NULL,      -- lowercased address only
    recipients     TEXT NOT NULL,      -- JSON list of "Name <addr>" (To + Cc)
    subject        TEXT NOT NULL,
    date           TEXT NOT NULL,      -- ISO 8601 UTC (Gmail internalDate)
    body_text      TEXT NOT NULL,      -- cleaned: no HTML, quoted replies or signatures
    snippet        TEXT NOT NULL,      -- Gmail's own short preview
    gmail_labels   TEXT NOT NULL,      -- JSON list, e.g. ["INBOX", "CATEGORY_PROMOTIONS"]
    raw_json       TEXT NOT NULL,      -- full Gmail API message, so we can re-parse offline
    parser_version TEXT NOT NULL,
    fetched_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_emails_thread ON emails(thread_id);
CREATE INDEX IF NOT EXISTS idx_emails_date   ON emails(date);

-- One row per (email, predictor). Re-running the same predictor replaces its row.
CREATE TABLE IF NOT EXISTS predictions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    email_id       TEXT NOT NULL REFERENCES emails(id) ON DELETE CASCADE,
    source         TEXT NOT NULL CHECK (source IN ('llm', 'classifier', 'teacher', 'hybrid')),
    model_name     TEXT NOT NULL,
    prompt_version TEXT NOT NULL DEFAULT '',  -- '' for non-LLM predictors
    category       TEXT NOT NULL,
    confidence     REAL,
    reason         TEXT,
    functions_json TEXT NOT NULL,             -- display-function calls, see schemas.py
    valid          INTEGER NOT NULL,          -- 0 = output failed validation; fell back
    attempts       INTEGER NOT NULL DEFAULT 1,
    latency_ms     INTEGER,
    prompt_tokens  INTEGER,
    output_tokens  INTEGER,
    error          TEXT,
    extra_json     TEXT NOT NULL DEFAULT '{}',  -- predictor-specific details (e.g. hybrid route)
    created_at     TEXT NOT NULL,
    UNIQUE (email_id, source, model_name, prompt_version)
);
CREATE INDEX IF NOT EXISTS idx_predictions_email ON predictions(email_id);

CREATE TABLE IF NOT EXISTS events (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id  INTEGER NOT NULL REFERENCES predictions(id) ON DELETE CASCADE,
    email_id       TEXT NOT NULL REFERENCES emails(id) ON DELETE CASCADE,
    title          TEXT NOT NULL,
    start          TEXT NOT NULL,
    "end"          TEXT,
    location       TEXT
);

CREATE TABLE IF NOT EXISTS action_items (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id  INTEGER NOT NULL REFERENCES predictions(id) ON DELETE CASCADE,
    email_id       TEXT NOT NULL REFERENCES emails(id) ON DELETE CASCADE,
    task           TEXT NOT NULL,
    due_date       TEXT,
    done           INTEGER NOT NULL DEFAULT 0
);

-- My ground truth: the current label per email. ``split`` comes from a hash of the thread id.
CREATE TABLE IF NOT EXISTS labels (
    email_id       TEXT PRIMARY KEY REFERENCES emails(id) ON DELETE CASCADE,
    category       TEXT NOT NULL,
    split          TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
    labeled_at     TEXT NOT NULL,
    source         TEXT NOT NULL            -- labeling | dashboard
);

-- Small key/value store, e.g. which Gmail account this database belongs to.
CREATE TABLE IF NOT EXISTS meta (
    key            TEXT PRIMARY KEY,
    value          TEXT NOT NULL
);

-- Every label ever saved, including later re-labels (for self-agreement and auditing).
CREATE TABLE IF NOT EXISTS label_history (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    email_id       TEXT NOT NULL REFERENCES emails(id) ON DELETE CASCADE,
    category       TEXT NOT NULL,
    labeled_at     TEXT NOT NULL,
    source         TEXT NOT NULL,           -- labeling | dashboard | relabel
    seconds_spent  REAL                     -- time on the email in labeling mode
);
"""


def connect(db_path: Path | str) -> sqlite3.Connection:
    """Open (and create if needed) the database, with rows accessible by column name."""
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if str(db_path) != ":memory:":
        # Lets the web app read while a sync writes. Persistent once set.
        conn.execute("PRAGMA journal_mode = WAL")
    init_db(conn)
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create tables and indexes if they don't exist, and add columns newer code expects."""
    conn.executescript(SCHEMA)
    columns = {r[1] for r in conn.execute("PRAGMA table_info(predictions)")}
    if "extra_json" not in columns:  # databases created before Phase 6
        conn.execute("ALTER TABLE predictions ADD COLUMN extra_json TEXT NOT NULL DEFAULT '{}'")
        conn.commit()


def _now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def upsert_email(conn: sqlite3.Connection, email: ParsedEmail, raw: dict[str, Any]) -> bool:
    """Insert ``email``, or update it if its id already exists. Returns True if it was new.

    Updating (instead of skipping) keeps Gmail labels current, e.g. after you archive or star
    a message, and lets a newer parser overwrite older cleaned text.
    """
    is_new = conn.execute("SELECT 1 FROM emails WHERE id = ?", (email.id,)).fetchone() is None
    conn.execute(
        """
        INSERT INTO emails (id, thread_id, sender, sender_email, recipients, subject, date,
                            body_text, snippet, gmail_labels, raw_json, parser_version, fetched_at)
        VALUES (:id, :thread_id, :sender, :sender_email, :recipients, :subject, :date,
                :body_text, :snippet, :gmail_labels, :raw_json, :parser_version, :fetched_at)
        ON CONFLICT(id) DO UPDATE SET
            thread_id = excluded.thread_id, sender = excluded.sender,
            sender_email = excluded.sender_email, recipients = excluded.recipients,
            subject = excluded.subject, date = excluded.date, body_text = excluded.body_text,
            snippet = excluded.snippet, gmail_labels = excluded.gmail_labels,
            raw_json = excluded.raw_json, parser_version = excluded.parser_version,
            fetched_at = excluded.fetched_at
        """,
        {
            "id": email.id,
            "thread_id": email.thread_id,
            "sender": email.sender,
            "sender_email": email.sender_email,
            "recipients": json.dumps(email.recipients),
            "subject": email.subject,
            "date": email.date,
            "body_text": email.body_text,
            "snippet": email.snippet,
            "gmail_labels": json.dumps(email.gmail_labels),
            "raw_json": json.dumps(raw),
            "parser_version": PARSER_VERSION,
            "fetched_at": _now(),
        },
    )
    return is_new


def count_emails(conn: sqlite3.Connection) -> int:
    """Total number of stored messages."""
    return conn.execute("SELECT COUNT(*) FROM emails").fetchone()[0]


def existing_ids(conn: sqlite3.Connection, ids: list[str]) -> set[str]:
    """The subset of ``ids`` already stored."""
    found: set[str] = set()
    for start in range(0, len(ids), 500):  # stay under SQLite's bound-parameter limit
        chunk = ids[start : start + 500]
        marks = ",".join("?" * len(chunk))
        rows = conn.execute(f"SELECT id FROM emails WHERE id IN ({marks})", chunk)
        found.update(r[0] for r in rows)
    return found


def get_email(conn: sqlite3.Connection, email_id: str) -> sqlite3.Row | None:
    """One message by id, or None."""
    return conn.execute("SELECT * FROM emails WHERE id = ?", (email_id,)).fetchone()


def get_thread(conn: sqlite3.Connection, thread_id: str) -> list[sqlite3.Row]:
    """All stored messages in a thread, oldest first."""
    return conn.execute(
        "SELECT * FROM emails WHERE thread_id = ? ORDER BY date, id", (thread_id,)
    ).fetchall()


def iter_raw_messages(conn: sqlite3.Connection) -> Iterator[dict[str, Any]]:
    """Yield every stored raw Gmail message, for re-parsing without hitting the API."""
    for (raw_json,) in conn.execute("SELECT raw_json FROM emails ORDER BY date"):
        yield json.loads(raw_json)


# ------------------------------------------------------------------------------ predictions


@dataclass
class Prediction:
    """One predictor's output for one email."""

    email_id: str
    source: str  # llm | classifier | teacher | hybrid
    model_name: str
    category: str
    functions: list[dict[str, Any]]
    valid: bool = True
    prompt_version: str = ""
    confidence: float | None = None
    reason: str | None = None
    attempts: int = 1
    latency_ms: int | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def save_prediction(conn: sqlite3.Connection, p: Prediction) -> int:
    """Store ``p`` (replacing the same predictor's earlier row) plus its events and to-dos."""
    conn.execute(
        "DELETE FROM predictions WHERE email_id = ? AND source = ? AND model_name = ? "
        "AND prompt_version = ?",
        (p.email_id, p.source, p.model_name, p.prompt_version),
    )
    cur = conn.execute(
        """
        INSERT INTO predictions (email_id, source, model_name, prompt_version, category,
            confidence, reason, functions_json, valid, attempts, latency_ms, prompt_tokens,
            output_tokens, error, extra_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            p.email_id, p.source, p.model_name, p.prompt_version, p.category, p.confidence,
            p.reason, json.dumps(p.functions, ensure_ascii=False), int(p.valid), p.attempts,
            p.latency_ms, p.prompt_tokens, p.output_tokens, p.error,
            json.dumps(p.extra, ensure_ascii=False), _now(),
        ),
    )  # fmt: skip
    prediction_id = cur.lastrowid
    assert prediction_id is not None
    for call in p.functions:
        args = call["args"]
        if call["name"] == "add_to_schedule":
            conn.execute(
                'INSERT INTO events (prediction_id, email_id, title, start, "end", location) '
                "VALUES (?, ?, ?, ?, ?, ?)",
                (prediction_id, p.email_id, args["title"], args["start"], args.get("end"),
                 args.get("location")),
            )  # fmt: skip
        elif call["name"] == "create_action_item":
            conn.execute(
                "INSERT INTO action_items (prediction_id, email_id, task, due_date) "
                "VALUES (?, ?, ?, ?)",
                (prediction_id, p.email_id, args["task"], args.get("due_date")),
            )
    return prediction_id


def emails_without_prediction(
    conn: sqlite3.Connection, source: str, model_name: str, prompt_version: str = ""
) -> list[sqlite3.Row]:
    """Received emails (not sent by the owner) this predictor hasn't processed, newest first."""
    return conn.execute(
        """
        SELECT e.* FROM emails e
        WHERE e.gmail_labels NOT LIKE '%"SENT"%'
          AND NOT EXISTS (
            SELECT 1 FROM predictions p
            WHERE p.email_id = e.id AND p.source = ? AND p.model_name = ?
              AND p.prompt_version = ?)
        ORDER BY e.date DESC
        """,
        (source, model_name, prompt_version),
    ).fetchall()


def get_predictions(
    conn: sqlite3.Connection, source: str, model_name: str, prompt_version: str = ""
) -> list[sqlite3.Row]:
    """All predictions from one predictor, joined with their email, newest email first."""
    return conn.execute(
        """
        SELECT p.*, e.thread_id, e.sender, e.subject, e.date, e.body_text, e.snippet,
               e.gmail_labels
        FROM predictions p JOIN emails e ON e.id = p.email_id
        WHERE p.source = ? AND p.model_name = ? AND p.prompt_version = ?
        ORDER BY e.date DESC
        """,
        (source, model_name, prompt_version),
    ).fetchall()


def get_events(
    conn: sqlite3.Connection, source: str, model_name: str, prompt_version: str = ""
) -> list[sqlite3.Row]:
    """Events extracted by one predictor, with their email's subject/sender, by start date."""
    return conn.execute(
        """
        SELECT ev.*, e.subject, e.sender, p.category
        FROM events ev
        JOIN predictions p ON p.id = ev.prediction_id
        JOIN emails e ON e.id = ev.email_id
        WHERE p.source = ? AND p.model_name = ? AND p.prompt_version = ?
        ORDER BY ev.start
        """,
        (source, model_name, prompt_version),
    ).fetchall()


def get_action_items(
    conn: sqlite3.Connection, source: str, model_name: str, prompt_version: str = ""
) -> list[sqlite3.Row]:
    """Action items extracted by one predictor: open first, then by due date (undated last)."""
    return conn.execute(
        """
        SELECT a.*, e.subject, e.sender, p.category
        FROM action_items a
        JOIN predictions p ON p.id = a.prediction_id
        JOIN emails e ON e.id = a.email_id
        WHERE p.source = ? AND p.model_name = ? AND p.prompt_version = ?
        ORDER BY a.done, a.due_date IS NULL, a.due_date
        """,
        (source, model_name, prompt_version),
    ).fetchall()


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    conn.commit()
