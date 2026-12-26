"""End-to-end steps: fetch → parse → store (Phase 1), then classify → extract → store (Phase 2)."""

from __future__ import annotations

import json
import logging
import sqlite3
import statistics
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from googleapiclient.errors import HttpError

from inbox_triage import db, gmail_client
from inbox_triage.config import Config
from inbox_triage.llm import EmailInput, LLMResult, Triager
from inbox_triage.parsing import parse_message
from inbox_triage.schemas import fallback_calls, to_function_calls

log = logging.getLogger(__name__)

MAX_CONSECUTIVE_FAILURES = 3  # LLM calls failing in a row → stop: the server is likely down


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


# ------------------------------------------------------------------------- classification


def email_input_from_row(conn: sqlite3.Connection, row: sqlite3.Row) -> tuple[EmailInput, int]:
    """Build the LLM input for a stored email, with earlier thread messages as context."""
    thread = db.get_thread(conn, row["thread_id"])
    position = next((i for i, r in enumerate(thread) if r["id"] == row["id"]), 0) + 1
    previous = [
        ("me" if '"SENT"' in r["gmail_labels"] else r["sender"], r["body_text"])
        for r in thread[: position - 1]
    ]
    email = EmailInput(
        sender=row["sender"],
        recipients=json.loads(row["recipients"]),
        subject=row["subject"],
        date=datetime.fromisoformat(row["date"]).astimezone(),  # owner's local time zone
        body=row["body_text"],
        position=position,
        thread_size=len(thread),
        previous=previous,
    )
    return email, len(thread)


def prediction_from_result(
    cfg: Config, triager: Triager, row: sqlite3.Row, result: LLMResult, thread_size: int
) -> db.Prediction:
    """Turn an LLM result into a stored prediction, falling back to show_plain if invalid."""
    common = {
        "email_id": row["id"],
        "source": "llm",
        "model_name": cfg.llm.model,
        "prompt_version": triager.prompt_id,
        "attempts": result.attempts,
        "latency_ms": result.latency_ms,
        "prompt_tokens": result.prompt_tokens,
        "output_tokens": result.output_tokens,
    }
    if result.output is None:
        return db.Prediction(
            **common,
            category=cfg.llm.fallback_category,
            functions=fallback_calls(row["id"]),
            valid=False,
            error=result.error,
        )
    out = result.output
    return db.Prediction(
        **common,
        category=out.category,
        confidence=out.confidence,
        reason=out.reason,
        functions=to_function_calls(out, row["id"], row["thread_id"], thread_size),
    )


def classify_pending(
    conn: sqlite3.Connection,
    cfg: Config,
    triager: Triager,
    limit: int | None = None,
    on_result: Callable[[int, int, db.Prediction], None] | None = None,
) -> int:
    """Run the LLM over every email it hasn't processed yet (for this model + prompt).

    Each prediction is committed as it's made, so an interrupted run resumes where it stopped.
    Returns the number of emails processed.
    """
    rows = db.emails_without_prediction(conn, "llm", cfg.llm.model, triager.prompt_id)
    rows = rows[:limit] if limit is not None else rows
    failures = 0
    for i, row in enumerate(rows, start=1):
        email, thread_size = email_input_from_row(conn, row)
        try:
            result = triager.triage(email)
        except Exception as exc:  # timeouts, server restarts: skip; the next run retries
            failures += 1
            log.warning("Email %s: LLM call failed (%s: %s); skipped, will retry next run",
                        row["id"], type(exc).__name__, exc)  # fmt: skip
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError(
                    f"{failures} LLM calls failed in a row; is Ollama running and responsive?"
                ) from exc
            continue
        failures = 0
        prediction = prediction_from_result(cfg, triager, row, result, thread_size)
        if not prediction.valid:
            log.warning("Email %s: invalid output after %d attempts (%s); fell back to show_plain",
                        row["id"], result.attempts, result.error)  # fmt: skip
        db.save_prediction(conn, prediction)
        conn.commit()
        if on_result:
            on_result(i, len(rows), prediction)
    return len(rows)


@dataclass
class PredictionSummary:
    """Aggregate stats for one predictor's stored predictions."""

    n: int
    first_try_valid: int  # valid on the first attempt
    final_invalid: int  # still invalid after retries (fell back)
    latency_mean_ms: float
    latency_median_ms: float
    latency_p90_ms: float
    mean_prompt_tokens: float
    mean_output_tokens: float
    categories: Counter[str]
    functions: Counter[str]

    def format(self) -> str:
        """Human-readable report."""
        if not self.n:
            return "No predictions yet."
        first_try_fail = 100 * (self.n - self.first_try_valid) / self.n
        lines = [
            f"Emails:                 {self.n}",
            f"Valid on first try:     {self.first_try_valid} ({100 - first_try_fail:.1f}%)",
            f"JSON failure rate:      {first_try_fail:.1f}% first try, "
            f"{100 * self.final_invalid / self.n:.1f}% after retry",
            f"Latency per email:      mean {self.latency_mean_ms / 1000:.1f}s, "
            f"median {self.latency_median_ms / 1000:.1f}s, p90 {self.latency_p90_ms / 1000:.1f}s",
            f"Tokens per email:       {self.mean_prompt_tokens:.0f} prompt, "
            f"{self.mean_output_tokens:.0f} output",
            "Categories:             "
            + ", ".join(f"{c} {k}" for c, k in self.categories.most_common()),
            "Display functions:      "
            + ", ".join(f"{f} {k}" for f, k in self.functions.most_common()),
        ]
        return "\n".join(lines)


def summarize_predictions(
    conn: sqlite3.Connection, source: str, model_name: str, prompt_version: str = ""
) -> PredictionSummary:
    """Compute latency, failure-rate and distribution stats for one predictor."""
    rows = db.get_predictions(conn, source, model_name, prompt_version)
    latencies = sorted(r["latency_ms"] for r in rows if r["latency_ms"] is not None) or [0]
    functions: Counter[str] = Counter()
    for r in rows:
        functions.update(call["name"] for call in json.loads(r["functions_json"]))
    n = len(rows)
    return PredictionSummary(
        n=n,
        first_try_valid=sum(r["valid"] and r["attempts"] == 1 for r in rows),
        final_invalid=sum(not r["valid"] for r in rows),
        latency_mean_ms=statistics.fmean(latencies),
        latency_median_ms=statistics.median(latencies),
        latency_p90_ms=latencies[int(0.9 * (len(latencies) - 1))],
        mean_prompt_tokens=statistics.fmean([r["prompt_tokens"] or 0 for r in rows] or [0]),
        mean_output_tokens=statistics.fmean([r["output_tokens"] or 0 for r in rows] or [0]),
        categories=Counter(r["category"] for r in rows),
        functions=functions,
    )
