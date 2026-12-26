"""Hand labels: train/val/test split assignment, saving labels, and the labeling queue.

Split assignment is decided by a seeded hash of the **thread** id, never by the label:

* Emails in the same thread always land in the same split, so a reply can't leak its
  thread into the test set.
* Nobody chooses which emails are in the test set, so it can't be cherry-picked, and it is
  reproducible from the seed alone.

The labeling queue shows emails the LLM thinks belong to rare categories first, so rare classes
get enough labels. That changes *which* emails get labeled, but train and test are affected
equally because the split doesn't depend on the queue.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections import Counter
from datetime import UTC, datetime, timedelta

SPLITS = ("train", "val", "test")


def _unit_hash(seed: int, key: str) -> float:
    """Deterministic pseudo-random number in [0, 1) for ``key``."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_split(thread_id: str, seed: int, ratios: dict[str, float]) -> str:
    """Map a thread to train/val/test according to ``ratios``, stably."""
    u = _unit_hash(seed, thread_id)
    cumulative = 0.0
    for split in SPLITS:
        cumulative += ratios[split]
        if u < cumulative:
            return split
    return SPLITS[-1]


def _now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def save_label(
    conn: sqlite3.Connection,
    email_id: str,
    category: str,
    *,
    seed: int,
    ratios: dict[str, float],
    source: str = "labeling",
    seconds_spent: float | None = None,
) -> str:
    """Set the current label for ``email_id`` and append it to the history. Returns its split."""
    row = conn.execute("SELECT thread_id FROM emails WHERE id = ?", (email_id,)).fetchone()
    if row is None:
        raise KeyError(f"No email with id {email_id}")
    split = assign_split(row["thread_id"], seed, ratios)
    now = _now()
    conn.execute(
        """
        INSERT INTO labels (email_id, category, split, labeled_at, source)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(email_id) DO UPDATE SET
            category = excluded.category, labeled_at = excluded.labeled_at,
            source = excluded.source
        """,
        (email_id, category, split, now, source),
    )
    conn.execute(
        "INSERT INTO label_history (email_id, category, labeled_at, source, seconds_spent) "
        "VALUES (?, ?, ?, ?, ?)",
        (email_id, category, now, source, seconds_spent),
    )
    conn.commit()
    return split


def delete_label(conn: sqlite3.Connection, email_id: str) -> None:
    """Remove the current label (the history keeps the record). Used by "undo"."""
    conn.execute("DELETE FROM labels WHERE email_id = ?", (email_id,))
    conn.commit()


def get_label(conn: sqlite3.Connection, email_id: str) -> sqlite3.Row | None:
    """The current label for one email, or None."""
    return conn.execute("SELECT * FROM labels WHERE email_id = ?", (email_id,)).fetchone()


def all_labels(conn: sqlite3.Connection) -> dict[str, str]:
    """``{email_id: category}`` for every labeled email."""
    return {r["email_id"]: r["category"] for r in conn.execute("SELECT * FROM labels")}


def label_counts(conn: sqlite3.Connection) -> dict[str, Counter[str]]:
    """Per split, how many labels each category has."""
    counts: dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    for r in conn.execute("SELECT split, category, COUNT(*) AS n FROM labels GROUP BY 1, 2"):
        counts[r["split"]][r["category"]] = r["n"]
    return counts


def labeling_queue(
    conn: sqlite3.Connection,
    seed: int,
    predictor: tuple[str, str, str] | None = None,
) -> list[str]:
    """Ids of unlabeled received emails, emails predicted to be in rare categories first.

    ``predictor`` is ``(source, model_name, prompt_version)``; without one (or for emails it
    hasn't processed) the order is a seeded shuffle.
    """
    rows = conn.execute(
        """
        SELECT e.id FROM emails e
        WHERE e.gmail_labels NOT LIKE '%"SENT"%'
          AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.email_id = e.id)
        """
    ).fetchall()
    ids = [r["id"] for r in rows]
    predicted: dict[str, str] = {}
    if predictor is not None:
        predicted = {
            r["email_id"]: r["category"]
            for r in conn.execute(
                "SELECT email_id, category FROM predictions "
                "WHERE source = ? AND model_name = ? AND prompt_version = ?",
                predictor,
            )
        }
    frequency = Counter(predicted.values())
    rarest_last = len(ids) + 1  # emails without a prediction go after all predicted ones

    def key(email_id: str) -> tuple[int, float]:
        category = predicted.get(email_id)
        rank = frequency[category] if category is not None else rarest_last
        return rank, _unit_hash(seed, email_id)

    return sorted(ids, key=key)


def set_action_done(conn: sqlite3.Connection, action_id: int, done: bool) -> None:
    """Tick or untick an action item in the checklist."""
    conn.execute("UPDATE action_items SET done = ? WHERE id = ?", (int(done), action_id))
    conn.commit()


def list_predictors(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Every (source, model, prompt) that has predictions, most recently used first."""
    return conn.execute(
        """
        SELECT source, model_name, prompt_version, COUNT(*) AS n, MAX(created_at) AS last_run
        FROM predictions GROUP BY source, model_name, prompt_version
        ORDER BY last_run DESC
        """
    ).fetchall()


# --------------------------------------------------------------------- self-agreement


def relabel_candidates(
    conn: sqlite3.Connection, n: int, min_age_days: float, seed: int
) -> list[str]:
    """Up to ``n`` test-split emails labeled at least ``min_age_days`` ago and not yet
    re-labeled, in a seeded random order. Re-labeling them blind measures self-agreement."""
    cutoff = (datetime.now(tz=UTC) - timedelta(days=min_age_days)).isoformat(timespec="seconds")
    rows = conn.execute(
        """
        SELECT l.email_id FROM labels l
        WHERE l.split = 'test' AND l.labeled_at <= ?
          AND NOT EXISTS (SELECT 1 FROM label_history h
                          WHERE h.email_id = l.email_id AND h.source = 'relabel')
        """,
        (cutoff,),
    ).fetchall()
    ids = sorted((r["email_id"] for r in rows), key=lambda e: _unit_hash(seed, "relabel:" + e))
    done = conn.execute(
        "SELECT COUNT(DISTINCT email_id) FROM label_history WHERE source = 'relabel'"
    ).fetchone()[0]
    return ids[: max(0, n - done)]


def save_relabel(
    conn: sqlite3.Connection, email_id: str, category: str, seconds_spent: float | None = None
) -> None:
    """Record a blind re-label in the history only; the current label is left unchanged."""
    conn.execute(
        "INSERT INTO label_history (email_id, category, labeled_at, source, seconds_spent) "
        "VALUES (?, ?, ?, 'relabel', ?)",
        (email_id, category, _now(), seconds_spent),
    )
    conn.commit()


def relabel_pairs(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    """``(email_id, first_label, relabel)`` for every re-labeled email.

    The first label is the latest non-relabel label recorded *before* the re-label.
    """
    pairs = []
    relabels = conn.execute(
        "SELECT email_id, category, id FROM label_history WHERE source = 'relabel' ORDER BY id"
    ).fetchall()
    for r in relabels:
        first = conn.execute(
            "SELECT category FROM label_history WHERE email_id = ? AND source != 'relabel' "
            "AND id < ? ORDER BY id DESC LIMIT 1",
            (r["email_id"], r["id"]),
        ).fetchone()
        if first:
            pairs.append((r["email_id"], first["category"], r["category"]))
    return pairs
