"""Fetch new mail and triage it: shared by ``scripts/sync.py`` and the web app's Sync button."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass

from inbox_triage import db, gmail_client
from inbox_triage.classifier import registry
from inbox_triage.config import Config
from inbox_triage.llm import Triager
from inbox_triage.pipeline import FetchStats, classify_pending, fetch_and_store

Progress = Callable[[str], None]


@dataclass
class SyncResult:
    fetch: FetchStats | None
    triaged: int
    predictor: str  # e.g. "hybrid · <classifier>+qwen3:8b" or "llm · qwen3:8b"
    seconds: float


def run_sync(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    limit: int | None = None,
    fetch: bool = True,
    llm_only: bool = False,
    interactive: bool = True,
    progress: Progress | None = None,
) -> SyncResult:
    """Fetch the most recent ``limit`` messages (new ones only), then triage untriaged emails
    with the hybrid pipeline if a classifier is trained, else with the LLM alone."""
    say = progress or (lambda _msg: None)
    start = time.perf_counter()
    stats = None
    if fetch:
        service = gmail_client.build_service(cfg, interactive=interactive)
        limit = limit or cfg.gmail.fetch_limit
        say(f"Fetching up to {limit} recent messages…")
        stats = fetch_and_store(
            service,
            conn,
            cfg.gmail.query,
            limit,
            on_progress=lambda i, n: say(f"Fetching threads {i}/{n}…"),
        )
        say(f"{stats.new} new, {stats.updated} updated")

    triager = Triager(cfg)
    model_dir = None if llm_only else registry.current_model(cfg)

    def on_result(i: int, total: int, _p: db.Prediction) -> None:
        say(f"Triaging {i}/{total}…")

    if model_dir is None:
        say(f"Triaging with the LLM ({cfg.llm.model})…")
        n = classify_pending(conn, cfg, triager, on_result=on_result)
        predictor = f"llm · {cfg.llm.model}"
    else:
        from inbox_triage.classifier.predict import TrainedClassifier
        from inbox_triage.hybrid import hybrid_model_name, hybrid_pending

        say(f"Triaging with classifier {model_dir.name} + {cfg.llm.model}…")
        clf = TrainedClassifier(model_dir, cfg.classifier.device)
        n = hybrid_pending(conn, cfg, clf, triager, on_result=on_result)
        predictor = f"hybrid · {hybrid_model_name(clf.name, cfg)}"
    return SyncResult(stats, n, predictor, time.perf_counter() - start)
