"""Tests for split assignment, label storage and the labeling queue."""

from collections import Counter

import pytest
from synthetic import message, plain

from inbox_triage import db
from inbox_triage.labels import (
    assign_split,
    delete_label,
    get_label,
    label_counts,
    labeling_queue,
    list_predictors,
    save_label,
    set_action_done,
)
from inbox_triage.parsing import parse_message

RATIOS = {"train": 0.55, "val": 0.15, "test": 0.30}
SEED = 13


def _conn_with(emails: list[tuple[str, str, tuple[str, ...]]]):
    """emails: (msg_id, thread_id, labels)."""
    conn = db.connect(":memory:")
    for msg_id, thread_id, labels in emails:
        raw = message(plain(msg_id), msg_id=msg_id, thread_id=thread_id, labels=labels)
        db.upsert_email(conn, parse_message(raw), raw)
    return conn


def _predict(conn, email_id: str, category: str) -> None:
    db.save_prediction(
        conn,
        db.Prediction(
            email_id=email_id,
            source="llm",
            model_name="m",
            prompt_version="v1",
            category=category,
            functions=[{"name": "show_plain", "args": {"email_id": email_id}}],
        ),
    )


def test_split_is_deterministic_and_matches_ratios() -> None:
    splits = Counter(assign_split(f"thread{i}", SEED, RATIOS) for i in range(20_000))
    for name, ratio in RATIOS.items():
        assert abs(splits[name] / 20_000 - ratio) < 0.02
    assert assign_split("abc", SEED, RATIOS) == assign_split("abc", SEED, RATIOS)


def test_split_depends_on_seed() -> None:
    a = [assign_split(f"t{i}", 1, RATIOS) for i in range(200)]
    b = [assign_split(f"t{i}", 2, RATIOS) for i in range(200)]
    assert a != b


def test_same_thread_same_split_and_history_kept() -> None:
    conn = _conn_with([("a", "t1", ("INBOX",)), ("b", "t1", ("INBOX",))])
    s1 = save_label(conn, "a", "updates", seed=SEED, ratios=RATIOS)
    s2 = save_label(conn, "b", "school", seed=SEED, ratios=RATIOS)
    assert s1 == s2 == assign_split("t1", SEED, RATIOS)

    save_label(conn, "a", "important", seed=SEED, ratios=RATIOS, source="dashboard")
    assert get_label(conn, "a")["category"] == "important"
    history = conn.execute("SELECT category FROM label_history WHERE email_id='a' ORDER BY id")
    assert [r[0] for r in history] == ["updates", "important"]


def test_delete_label_keeps_history() -> None:
    conn = _conn_with([("a", "t1", ("INBOX",))])
    save_label(conn, "a", "updates", seed=SEED, ratios=RATIOS, seconds_spent=3.5)
    delete_label(conn, "a")
    assert get_label(conn, "a") is None
    row = conn.execute("SELECT seconds_spent FROM label_history").fetchone()
    assert row[0] == 3.5


def test_unknown_email_raises() -> None:
    conn = _conn_with([])
    with pytest.raises(KeyError):
        save_label(conn, "nope", "updates", seed=SEED, ratios=RATIOS)


def test_label_counts() -> None:
    conn = _conn_with([("a", "t1", ("INBOX",)), ("b", "t2", ("INBOX",))])
    save_label(conn, "a", "updates", seed=SEED, ratios=RATIOS)
    save_label(conn, "b", "updates", seed=SEED, ratios=RATIOS)
    counts = label_counts(conn)
    assert sum(c["updates"] for c in counts.values()) == 2


def test_queue_excludes_labeled_and_sent_and_puts_rare_first() -> None:
    conn = _conn_with(
        [
            ("p1", "t1", ("INBOX",)),
            ("p2", "t2", ("INBOX",)),
            ("p3", "t3", ("INBOX",)),
            ("rare", "t4", ("INBOX",)),
            ("nopred", "t5", ("INBOX",)),
            ("mine", "t6", ("SENT",)),
            ("done", "t7", ("INBOX",)),
        ]
    )
    for email_id in ("p1", "p2", "p3", "done"):
        _predict(conn, email_id, "promotions")
    _predict(conn, "rare", "important")
    save_label(conn, "done", "promotions", seed=SEED, ratios=RATIOS)

    queue = labeling_queue(conn, SEED, ("llm", "m", "v1"))
    assert queue[0] == "rare"
    assert queue[-1] == "nopred"
    assert set(queue) == {"p1", "p2", "p3", "rare", "nopred"}
    # Without a predictor: same emails, seeded order.
    assert set(labeling_queue(conn, SEED)) == set(queue)
    assert labeling_queue(conn, SEED) == labeling_queue(conn, SEED)


def test_action_done_and_predictor_list() -> None:
    conn = _conn_with([("a", "t1", ("INBOX",))])
    db.save_prediction(
        conn,
        db.Prediction(
            email_id="a",
            source="llm",
            model_name="m",
            prompt_version="v1",
            category="school",
            functions=[
                {
                    "name": "create_action_item",
                    "args": {"task": "Pay", "due_date": None, "source_email_id": "a"},
                }
            ],
        ),
    )
    (item_id,) = conn.execute("SELECT id FROM action_items").fetchone()
    set_action_done(conn, item_id, True)
    assert db.get_action_items(conn, "llm", "m", "v1")[0]["done"] == 1
    predictors = list_predictors(conn)
    assert [(p["source"], p["model_name"], p["prompt_version"], p["n"]) for p in predictors] == [
        ("llm", "m", "v1", 1)
    ]
