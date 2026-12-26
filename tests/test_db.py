"""Tests for SQLite storage: idempotent upserts and thread assembly."""

import json

from synthetic import message, plain

from inbox_triage import db
from inbox_triage.parsing import parse_message


def _store(conn, raw) -> bool:
    return db.upsert_email(conn, parse_message(raw), raw)


def test_upsert_is_idempotent() -> None:
    conn = db.connect(":memory:")
    raw = message(plain("hello"))
    assert _store(conn, raw) is True
    assert _store(conn, raw) is False
    assert db.count_emails(conn) == 1


def test_refetch_updates_labels() -> None:
    conn = db.connect(":memory:")
    _store(conn, message(plain("hello"), labels=("INBOX", "UNREAD")))
    _store(conn, message(plain("hello"), labels=("INBOX",)))
    row = db.get_email(conn, "m1")
    assert json.loads(row["gmail_labels"]) == ["INBOX"]


def test_thread_is_ordered_oldest_first() -> None:
    conn = db.connect(":memory:")
    _store(conn, message(plain("second"), msg_id="b", internal_ms=2_000_000_000_000))
    _store(conn, message(plain("first"), msg_id="a", internal_ms=1_900_000_000_000))
    _store(conn, message(plain("other"), msg_id="c", thread_id="t2"))
    assert [r["body_text"] for r in db.get_thread(conn, "t1")] == ["first", "second"]


def test_raw_message_round_trips() -> None:
    conn = db.connect(":memory:")
    raw = message(plain("hello"))
    _store(conn, raw)
    assert list(db.iter_raw_messages(conn)) == [raw]


def test_connect_creates_parent_dir(tmp_path) -> None:
    path = tmp_path / "nested" / "inbox.db"
    db.connect(path).close()
    assert path.exists()
