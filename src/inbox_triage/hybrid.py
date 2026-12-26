"""Phase 6: hybrid pipeline. The fast classifier picks the category; the LLM is called only when
its extra work is worth the ~7 s per email.

Routes (stored in ``extra_json["route"]``):

* ``classifier`` – confident prediction, category doesn't need extraction, short thread:
  no LLM call; the email is shown plainly (or as a thread).
* ``llm_extract`` – category is in ``hybrid.llm_categories`` (events / to-dos to extract) or the
  thread is long: the LLM picks display functions and extracts details; the classifier's
  category stands.
* ``llm_decide`` – classifier confidence below ``hybrid.confidence_threshold``: the LLM's
  category is used (and its functions), falling back to the classifier's category if the LLM
  output is invalid.
* ``llm_protect`` – the classifier picked a non-important category, but the email might be
  important: the classifier gives an important category at least ``hybrid.protect_threshold``
  probability, Gmail put it in the Primary tab, or it has no unsubscribe header. Missing an
  important email is the costliest error, and the classifier sees few of them, so the LLM
  decides the category (as in ``llm_decide``).

The hybrid's model name includes a hash of these routing settings, so changing them starts a
new run instead of mixing results.

Because the LLM runs at temperature 0, an LLM prediction already stored for the same model and
prompt is reused instead of calling the model again (``reuse_llm``). Its original latency is still
counted, so speed comparisons stay honest.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from inbox_triage import db
from inbox_triage.classifier.dataset import email_text
from inbox_triage.config import Config
from inbox_triage.llm import Triager
from inbox_triage.pipeline import (
    MAX_CONSECUTIVE_FAILURES,
    email_input_from_row,
    prediction_from_result,
)
from inbox_triage.schemas import fallback_calls
from inbox_triage.signals import gmail_tab, has_unsubscribe

log = logging.getLogger(__name__)

ROUTES = ("classifier", "llm_extract", "llm_decide", "llm_protect")
LLM_CATEGORY_ROUTES = ("llm_decide", "llm_protect")  # routes where the LLM picks the category


class Classifier(Protocol):
    """Anything that predicts ``({label: probability}, latency_ms)`` per text."""

    @property
    def name(self) -> str: ...

    def predict_proba(
        self, texts: list[str], batch_size: int = 32
    ) -> list[tuple[dict[str, float], float]]: ...


def routing_id(cfg: Config) -> str:
    """Short hash of everything that affects routing."""
    settings = {"hybrid": cfg.hybrid.model_dump(), "important": cfg.eval.important_categories}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:6]


def hybrid_model_name(classifier_name: str, cfg: Config) -> str:
    """Model name stored for hybrid predictions: classifier, LLM and routing settings."""
    return f"{classifier_name}+{cfg.llm.model}+routing-{routing_id(cfg)}"


def choose_route(
    cfg: Config,
    probs: dict[str, float],
    thread_size: int,
    *,
    primary: bool = False,
    unsubscribe: bool = True,
) -> str:
    """Decide whether (and why) to call the LLM for one email, from the classifier's class
    probabilities and Gmail metadata."""
    h = cfg.hybrid
    category = max(probs, key=probs.__getitem__)
    if probs[category] < h.confidence_threshold:
        return "llm_decide"
    important = cfg.eval.important_categories
    if category not in important and (
        sum(probs.get(c, 0.0) for c in important) >= h.protect_threshold
        or (h.primary_tab and primary)
        or (h.no_unsubscribe and not unsubscribe)
    ):
        return "llm_protect"
    if category in h.llm_categories or thread_size >= h.long_thread:
        return "llm_extract"
    return "classifier"


def plain_calls(email_id: str, thread_id: str, thread_size: int) -> list[dict[str, Any]]:
    """Display functions when the LLM isn't called."""
    if thread_size > 1:
        return [{"name": "show_as_thread", "args": {"thread_id": thread_id}}]
    return fallback_calls(email_id)


@dataclass
class _LLMAnswer:
    category: str
    confidence: float | None
    reason: str | None
    functions: list[dict[str, Any]]
    valid: bool
    attempts: int
    latency_ms: int
    prompt_tokens: int | None
    output_tokens: int | None
    error: str | None
    reused: bool


def _stored_llm(
    conn: sqlite3.Connection, email_id: str, model: str, prompt_id: str
) -> _LLMAnswer | None:
    row = conn.execute(
        "SELECT * FROM predictions WHERE email_id = ? AND source = 'llm' AND model_name = ? "
        "AND prompt_version = ?",
        (email_id, model, prompt_id),
    ).fetchone()
    if row is None:
        return None
    return _LLMAnswer(
        category=row["category"],
        confidence=row["confidence"],
        reason=row["reason"],
        functions=json.loads(row["functions_json"]),
        valid=bool(row["valid"]),
        attempts=row["attempts"],
        latency_ms=row["latency_ms"] or 0,
        prompt_tokens=row["prompt_tokens"],
        output_tokens=row["output_tokens"],
        error=row["error"],
        reused=True,
    )


def _run_llm(
    conn: sqlite3.Connection, cfg: Config, triager: Triager, row: sqlite3.Row, reuse: bool
) -> _LLMAnswer:
    if reuse and (stored := _stored_llm(conn, row["id"], cfg.llm.model, triager.prompt_id)):
        return stored
    email, thread_size = email_input_from_row(conn, row)
    result = triager.triage(email)
    p = prediction_from_result(cfg, triager, row, result, thread_size)
    # Keep the plain LLM prediction too, so later runs (and LLM-only evals) can reuse it.
    db.save_prediction(conn, p)
    return _LLMAnswer(
        category=p.category,
        confidence=p.confidence,
        reason=p.reason,
        functions=p.functions,
        valid=p.valid,
        attempts=p.attempts,
        latency_ms=p.latency_ms or 0,
        prompt_tokens=p.prompt_tokens,
        output_tokens=p.output_tokens,
        error=p.error,
        reused=False,
    )


def hybrid_pending(
    conn: sqlite3.Connection,
    cfg: Config,
    classifier: Classifier,
    triager: Triager,
    *,
    limit: int | None = None,
    reuse_llm: bool = True,
    on_result: Callable[[int, int, db.Prediction], None] | None = None,
) -> int:
    """Run the hybrid pipeline over every email it hasn't processed yet. Returns the count.

    Predictions are committed one by one, so an interrupted run resumes where it stopped.
    """
    model_name = hybrid_model_name(classifier.name, cfg)
    rows = db.emails_without_prediction(conn, "hybrid", model_name, triager.prompt_id)
    rows = rows[:limit] if limit is not None else rows
    if not rows:
        return 0
    texts = [email_text(r["sender"], r["subject"], r["body_text"], cfg.classifier.max_body_chars)
             for r in rows]  # fmt: skip
    clf_out = classifier.predict_proba(texts, cfg.classifier.batch_size)
    failures = 0
    important = cfg.eval.important_categories

    for i, (row, (probs, clf_ms)) in enumerate(zip(rows, clf_out, strict=True), 1):
        start = time.perf_counter()
        clf_cat = max(probs, key=probs.__getitem__)
        clf_prob = probs[clf_cat]
        thread_size = len(db.get_thread(conn, row["thread_id"]))
        primary = gmail_tab(row["gmail_labels"]) == "CATEGORY_PERSONAL"
        unsubscribe = has_unsubscribe(row["raw_json"])
        route = choose_route(cfg, probs, thread_size, primary=primary, unsubscribe=unsubscribe)
        extra: dict[str, Any] = {
            "route": route,
            "classifier_category": clf_cat,
            "classifier_confidence": round(clf_prob, 4),
            "classifier_p_important": round(sum(probs.get(c, 0.0) for c in important), 4),
            "primary_tab": primary,
            "unsubscribe": unsubscribe,
        }
        common = {"email_id": row["id"], "source": "hybrid", "model_name": model_name,
                  "prompt_version": triager.prompt_id}  # fmt: skip
        if route == "classifier":
            prediction = db.Prediction(
                **common,
                category=clf_cat,
                confidence=clf_prob,
                functions=plain_calls(row["id"], row["thread_id"], thread_size),
                latency_ms=round(clf_ms + (time.perf_counter() - start) * 1000),
                extra=extra,
            )
        else:
            try:
                llm = _run_llm(conn, cfg, triager, row, reuse_llm)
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
            use_llm_category = route in LLM_CATEGORY_ROUTES and llm.valid
            extra |= {"llm_category": llm.category, "llm_valid": llm.valid,
                      "llm_reused": llm.reused}  # fmt: skip
            prediction = db.Prediction(
                **common,
                category=llm.category if use_llm_category else clf_cat,
                confidence=llm.confidence if use_llm_category else clf_prob,
                reason=llm.reason,
                functions=llm.functions,
                valid=llm.valid,
                attempts=llm.attempts,
                latency_ms=round(clf_ms + llm.latency_ms),
                prompt_tokens=llm.prompt_tokens,
                output_tokens=llm.output_tokens,
                error=llm.error,
                extra=extra,
            )
        db.save_prediction(conn, prediction)
        conn.commit()
        if on_result:
            on_result(i, len(rows), prediction)
    return len(rows)


def route_counts(conn: sqlite3.Connection, model_name: str, prompt_version: str) -> dict[str, int]:
    """How many stored hybrid predictions took each route."""
    counts = dict.fromkeys(ROUTES, 0)
    for r in db.get_predictions(conn, "hybrid", model_name, prompt_version):
        route = json.loads(r["extra_json"] or "{}").get("route")
        if route in counts:
            counts[route] += 1
    return counts
