"""SQLite storage for emails.

Plain ``sqlite3`` with hand-written SQL. Tables for predictions, labels, events and action items
are added in the phases that first need them.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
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
"""


def connect(db_path: Path | str) -> sqlite3.Connection:
    """Open (and create if needed) the database, with rows accessible by column name."""
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    init_db(conn)
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create tables and indexes if they don't exist."""
    conn.executescript(SCHEMA)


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
