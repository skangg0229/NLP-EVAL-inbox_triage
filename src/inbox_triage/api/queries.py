"""Read queries for the web app: one predictor's view of the inbox, with the owner's labels on top.

"Effective category" = the owner's label if there is one, else the predictor's category. Lists
show one row per thread (its newest received message).
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import UTC, datetime, timedelta
from email.utils import parseaddr
from typing import Any

from inbox_triage.config import Config
from inbox_triage.labels import list_predictors

Predictor = tuple[str, str, str]  # (source, model_name, prompt_version)

ROUTE_NOTES = {
    "classifier": "Classifier",
    "llm_extract": "Classifier category, LLM details",
    "llm_decide": "Classifier unsure, LLM decided",
    "llm_protect": "Might be important, LLM decided",
}


def sender_name(sender: str) -> str:
    """``Jamie Lee <jamie@x.com>`` → ``Jamie Lee`` (or the address if there's no name)."""
    name, addr = parseaddr(sender)
    return name.strip().strip('"') or addr or sender


def predictor_spec(p: Predictor) -> str:
    source, model, prompt = p
    return f"{source}:{model}@{prompt}" if prompt else f"{source}:{model}"


def parse_spec(spec: str) -> Predictor:
    source, rest = spec.split(":", 1)
    model, _, prompt = rest.partition("@")
    return source, model, prompt


def predictor_label(p: Predictor) -> str:
    source, model, prompt = p
    if source == "hybrid":
        parts = model.split("+")
        routing = next((x for x in parts if x.startswith("routing-")), "routing-original")
        return f"Hybrid · {parts[0]} · {routing} · {prompt}"
    if source == "llm":
        return f"LLM · {model} · {prompt}"
    return f"{source.title()} · {model}"


def predictors(conn: sqlite3.Connection, cfg: Config) -> list[dict[str, Any]]:
    """Stored predictor runs whose categories all exist in the current config, newest first."""
    categories = set(cfg.categories)
    out = []
    for r in list_predictors(conn):
        p: Predictor = (r["source"], r["model_name"], r["prompt_version"])
        used = {row[0] for row in conn.execute(
            "SELECT DISTINCT category FROM predictions WHERE source = ? AND model_name = ? "
            "AND prompt_version = ?", p)}  # fmt: skip
        if used <= categories:
            out.append({"spec": predictor_spec(p), "label": predictor_label(p), "source": p[0],
                        "count": r["n"], "last_run": r["last_run"]})  # fmt: skip
    return out


def default_predictor(conn: sqlite3.Connection, cfg: Config) -> Predictor | None:
    """The newest hybrid run if there is one (what Sync uses), else the newest run."""
    runs = predictors(conn, cfg)
    if not runs:
        return None
    hybrid = [r for r in runs if r["source"] == "hybrid"]
    return parse_spec((hybrid or runs)[0]["spec"])


def _since(days: int) -> str:
    if days <= 0:
        return ""
    return (datetime.now(tz=UTC) - timedelta(days=days)).isoformat(timespec="seconds")


_THREAD_ROWS = """
WITH latest AS (
    SELECT e.*, ROW_NUMBER() OVER (PARTITION BY e.thread_id ORDER BY e.date DESC) AS rn,
           COUNT(*) OVER (PARTITION BY e.thread_id) AS thread_size
    FROM emails e WHERE e.gmail_labels NOT LIKE '%"SENT"%'
)
SELECT e.id, e.thread_id, e.sender, e.sender_email, e.subject, e.date, e.snippet,
       e.thread_size, p.id AS prediction_id, p.category AS predicted, p.confidence,
       p.functions_json, p.extra_json, l.category AS label,
       COALESCE(l.category, p.category) AS category,
       EXISTS (SELECT 1 FROM events ev WHERE ev.prediction_id = p.id) AS has_event,
       EXISTS (SELECT 1 FROM action_items a WHERE a.prediction_id = p.id AND a.done = 0)
           AS has_todo
FROM latest e
JOIN predictions p ON p.email_id = e.id AND p.source = ? AND p.model_name = ?
     AND p.prompt_version = ?
LEFT JOIN labels l ON l.email_id = e.id
WHERE e.rn = 1 AND e.date >= ?
"""


def _summary(functions_json: str) -> str | None:
    for call in json.loads(functions_json):
        if call["name"] == "summarize":
            return call["args"].get("summary")
    return None


def _row(r: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": r["id"],
        "thread_id": r["thread_id"],
        "sender": sender_name(r["sender"]),
        "sender_email": r["sender_email"],
        "subject": r["subject"] or "(no subject)",
        "date": r["date"],
        "snippet": r["snippet"],
        "summary": _summary(r["functions_json"]),
        "category": r["category"],
        "predicted": r["predicted"],
        "labeled": r["label"] is not None,
        "has_event": bool(r["has_event"]),
        "has_todo": bool(r["has_todo"]),
        "thread_size": r["thread_size"],
    }


def list_emails(
    conn: sqlite3.Connection,
    p: Predictor,
    *,
    days: int,
    category: str | None = None,
    q: str = "",
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    sql = _THREAD_ROWS
    params: list[Any] = [*p, _since(days)]
    if category:
        sql += " AND COALESCE(l.category, p.category) = ?"
        params.append(category)
    if q.strip():
        like = f"%{q.strip()}%"
        sql += " AND (e.subject LIKE ? OR e.sender LIKE ? OR e.snippet LIKE ?)"
        params += [like, like, like]
    total = conn.execute(f"SELECT COUNT(*) FROM ({sql})", params).fetchone()[0]
    rows = conn.execute(sql + " ORDER BY e.date DESC LIMIT ? OFFSET ?", [*params, limit, offset])
    return {"total": total, "items": [_row(r) for r in rows]}


def category_counts(conn: sqlite3.Connection, p: Predictor, days: int) -> dict[str, int]:
    rows = conn.execute(
        f"SELECT category, COUNT(*) AS n FROM ({_THREAD_ROWS}) GROUP BY category",
        [*p, _since(days)],
    )
    return {r["category"]: r["n"] for r in rows}


def top_senders(conn: sqlite3.Connection, p: Predictor, days: int, category: str, n: int = 4):
    """The most frequent senders (by display name) in one category."""
    rows = conn.execute(
        f"SELECT sender FROM ({_THREAD_ROWS}) WHERE category = ?", [*p, _since(days), category]
    )
    counts = Counter(sender_name(r["sender"]) for r in rows)
    return [{"sender": name, "count": k} for name, k in counts.most_common(n)]


def events(
    conn: sqlite3.Connection, p: Predictor, *, upcoming_only: bool, hide: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    today = datetime.now().date().isoformat()
    rows = conn.execute(
        """
        SELECT ev.id, ev.email_id, ev.title, ev.start, ev."end", ev.location, e.subject,
               e.sender, COALESCE(l.category, p.category) AS category
        FROM events ev
        JOIN predictions p ON p.id = ev.prediction_id
        JOIN emails e ON e.id = ev.email_id
        LEFT JOIN labels l ON l.email_id = e.id
        WHERE p.source = ? AND p.model_name = ? AND p.prompt_version = ?
        ORDER BY ev.start
        """,
        p,
    )
    out = []
    for r in rows:
        if r["category"] in hide or (upcoming_only and r["start"][:10] < today):
            continue
        out.append({**dict(r), "sender": sender_name(r["sender"])})
    return out


def current_todos(conn: sqlite3.Connection, p: Predictor, days: int) -> list[dict[str, Any]]:
    """Open to-dos worth showing now: due today or later, or undated from recent mail.
    Long-overdue tasks from old marketing-ish mail would otherwise crowd the overview."""
    today = datetime.now().date().isoformat()
    since = _since(days)
    recent = {r["id"] for r in conn.execute("SELECT id FROM emails WHERE date >= ?", (since,))}
    return [t for t in todos(conn, p, open_only=True)
            if (t["due_date"] and t["due_date"] >= today)
            or (not t["due_date"] and t["email_id"] in recent)]  # fmt: skip


def todos(conn: sqlite3.Connection, p: Predictor, *, open_only: bool) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT a.id, a.email_id, a.task, a.due_date, a.done, e.subject, e.sender,
               COALESCE(l.category, p.category) AS category
        FROM action_items a
        JOIN predictions p ON p.id = a.prediction_id
        JOIN emails e ON e.id = a.email_id
        LEFT JOIN labels l ON l.email_id = e.id
        WHERE p.source = ? AND p.model_name = ? AND p.prompt_version = ?
        ORDER BY a.done, a.due_date IS NULL, a.due_date
        """,
        p,
    )
    return [{**dict(r), "done": bool(r["done"]), "sender": sender_name(r["sender"])}
            for r in rows if not (open_only and r["done"])]  # fmt: skip


def attachments(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Named attachments of a message (filename, type, size)."""
    out, stack = [], [payload]
    while stack:
        part = stack.pop()
        stack.extend(part.get("parts", []))
        if part.get("filename"):
            out.append({"filename": part["filename"], "mime_type": part.get("mimeType", ""),
                        "size": part.get("body", {}).get("size", 0)})  # fmt: skip
    return out


def email_detail(
    conn: sqlite3.Connection, p: Predictor | None, email_id: str, account: str | None
) -> dict[str, Any] | None:
    e = conn.execute("SELECT * FROM emails WHERE id = ?", (email_id,)).fetchone()
    if e is None:
        return None
    raw = json.loads(e["raw_json"])
    label = conn.execute("SELECT category FROM labels WHERE email_id = ?", (email_id,)).fetchone()
    pred = None
    if p is not None:
        pred = conn.execute(
            "SELECT * FROM predictions WHERE email_id = ? AND source = ? AND model_name = ? "
            "AND prompt_version = ?",
            (email_id, *p),
        ).fetchone()
    thread = conn.execute(
        "SELECT id, sender, date, gmail_labels, snippet FROM emails WHERE thread_id = ? "
        "ORDER BY date",
        (e["thread_id"],),
    ).fetchall()
    prediction = None
    if pred is not None:
        extra = json.loads(pred["extra_json"] or "{}")
        prediction = {
            "category": pred["category"],
            "confidence": pred["confidence"],
            "reason": pred["reason"],
            "summary": _summary(pred["functions_json"]),
            "valid": bool(pred["valid"]),
            "source": pred["source"],
            "route": extra.get("route"),
            "route_note": ROUTE_NOTES.get(extra.get("route", ""), pred["source"].upper()),
            "events": [
                dict(r)
                for r in conn.execute(
                    'SELECT id, title, start, "end", location FROM events WHERE prediction_id = ? '
                    "ORDER BY start",
                    (pred["id"],),
                )
            ],  # fmt: skip
            "todos": [
                {**dict(r), "done": bool(r["done"])}
                for r in conn.execute(
                    "SELECT id, task, due_date, done FROM action_items WHERE prediction_id = ?",
                    (pred["id"],),
                )
            ],  # fmt: skip
        }
    authuser = f"authuser={account}&" if account else ""
    headers = {h["name"].lower(): h["value"] for h in raw.get("payload", {}).get("headers", [])}
    return {
        "id": e["id"],
        "thread_id": e["thread_id"],
        "sender": sender_name(e["sender"]),
        "sender_email": e["sender_email"],
        "sender_full": e["sender"],
        "to": json.loads(e["recipients"]),
        "subject": e["subject"] or "(no subject)",
        "date": e["date"],
        "label": label["category"] if label else None,
        "prediction": prediction,
        "attachments": attachments(raw.get("payload", {})),
        "has_unsubscribe": "list-unsubscribe" in headers,
        "gmail_url": f"https://mail.google.com/mail/?{authuser}#all/{e['id']}",
        "thread": [
            {
                "id": t["id"],
                "sender": sender_name(t["sender"]),
                "date": t["date"],
                "mine": '"SENT"' in t["gmail_labels"],
                "snippet": t["snippet"],
            }
            for t in thread
        ],  # fmt: skip
    }
