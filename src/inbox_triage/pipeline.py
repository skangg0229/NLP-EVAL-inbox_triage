"""End-to-end steps: fetch → parse → store (Phase 1). Classification is added in Phase 2."""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from googleapiclient.errors import HttpError

from inbox_triage import db, gmail_client
from inbox_triage.parsing import parse_message

log = logging.getLogger(__name__)


@dataclass
class FetchStats:
    """Counts from one fetch run."""

    listed: int = 0  # messages matching the query (the "most recent N")
    threads: int = 0  # distinct threads those messages belong to
    stored: int = 0  # all messages stored from those threads (includes your replies)
    new: int = 0
    updated: int = 0
    parse_errors: int = 0
    missing_threads: int = 0  # deleted between listing and fetching
    skipped_threads: int = 0  # already stored, not re-fetched (see ``refresh``)
    empty_bodies: int = 0
    seconds: float = 0.0


def store_message(conn: sqlite3.Connection, raw: dict[str, Any], stats: FetchStats) -> None:
    """Parse one raw message and upsert it, updating ``stats``. Parse failures are logged."""
    try:
        email = parse_message(raw)
    except Exception as exc:  # one bad message must not stop the run
        stats.parse_errors += 1
        log.warning("Could not parse message %s: %s", raw.get("id"), type(exc).__name__)
        return
    if db.upsert_email(conn, email, raw):
        stats.new += 1
    else:
        stats.updated += 1
    stats.stored += 1
    if not email.body_text:
        stats.empty_bodies += 1


def fetch_and_store(
    service: Any,
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    on_progress: Callable[[int, int], None] | None = None,
    refresh: bool = False,
) -> FetchStats:
    """Fetch the ``limit`` most recent messages matching ``query`` plus their whole threads.

    Re-running is safe: messages are keyed by Gmail id and updated in place, never duplicated.
    By default a thread is skipped when all of its listed messages are already stored, which
    saves API quota; a new message in a thread changes its listing, so it is fetched again.
    ``refresh=True`` re-fetches every thread (e.g. to update Gmail labels).
    """
    start = time.perf_counter()
    stats = FetchStats()
    refs = gmail_client.list_message_refs(service, query, limit)
    stats.listed = len(refs)
    listed_by_thread: dict[str, list[str]] = {}
    for ref in refs:  # dict keeps first-seen order: newest thread first
        listed_by_thread.setdefault(ref["threadId"], []).append(ref["id"])
    stats.threads = len(listed_by_thread)
    stored_ids = db.existing_ids(conn, [ref["id"] for ref in refs])
    thread_ids = [
        tid
        for tid, ids in listed_by_thread.items()
        if refresh or not all(mid in stored_ids for mid in ids)
    ]
    stats.skipped_threads = stats.threads - len(thread_ids)

    for i, thread_id in enumerate(thread_ids, start=1):
        try:
            thread = gmail_client.get_thread(service, thread_id)
        except HttpError as exc:
            if exc.resp.status == 404:
                stats.missing_threads += 1
                continue
            raise
        for raw in thread.get("messages", []):
            store_message(conn, raw, stats)
        conn.commit()  # commit per thread so an interrupted run keeps its progress
        if on_progress:
            on_progress(i, len(thread_ids))

    stats.seconds = time.perf_counter() - start
    return stats


def reparse_all(conn: sqlite3.Connection) -> FetchStats:
    """Re-run the parser over every stored raw message (no network). Use after parser changes."""
    start = time.perf_counter()
    stats = FetchStats()
    for raw in list(db.iter_raw_messages(conn)):
        store_message(conn, raw, stats)
    conn.commit()
    stats.seconds = time.perf_counter() - start
    return stats
