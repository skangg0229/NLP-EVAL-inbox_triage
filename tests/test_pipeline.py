"""Offline tests for fetch → parse → store, using a fake Gmail service."""

from __future__ import annotations

from typing import Any

import httplib2
import pytest
from googleapiclient.errors import HttpError
from synthetic import message, plain

from inbox_triage import db, gmail_client
from inbox_triage.pipeline import fetch_and_store, reparse_all


class _Call:
    """Mimics a googleapiclient request object."""

    def __init__(self, fn):
        self._fn = fn

    def execute(self, num_retries: int = 0) -> Any:
        return self._fn()


class FakeGmail:
    """Just enough of ``service.users().messages()/threads()`` for the pipeline."""

    def __init__(
        self, threads: dict[str, list[dict]], page_size: int = 2, rate_limit_failures: int = 0
    ) -> None:
        self._threads = threads
        self._page_size = page_size
        self.rate_limit_failures = rate_limit_failures  # first N thread gets fail with 403
        # Newest first, like Gmail: one ref per message.
        self.refs = [
            {"id": m["id"], "threadId": tid}
            for tid, msgs in threads.items()
            for m in msgs
            if "INBOX" in m["labelIds"]
        ]
        self.thread_calls = 0

    def users(self) -> FakeGmail:
        return self

    def messages(self) -> FakeGmail:
        return self

    def threads(self) -> FakeGmail:
        return self

    def list(self, userId: str, q: str, maxResults: int, pageToken: str | None = None) -> _Call:
        start = int(pageToken or 0)
        size = min(maxResults, self._page_size)
        page = self.refs[start : start + size]
        nxt = start + size

        def run() -> dict:
            out: dict[str, Any] = {"messages": page}
            if nxt < len(self.refs):
                out["nextPageToken"] = str(nxt)
            return out

        return _Call(run)

    def get(self, userId: str, id: str, format: str) -> _Call:
        def run() -> dict:
            self.thread_calls += 1
            if self.rate_limit_failures > 0:
                self.rate_limit_failures -= 1
                raise HttpError(
                    httplib2.Response({"status": 403}),
                    b'{"error": {"errors": [{"reason": "rateLimitExceeded"}]}}',
                )
            if id not in self._threads:
                raise HttpError(httplib2.Response({"status": 404}), b"not found")
            return {"id": id, "messages": self._threads[id]}

        return _Call(run)


def _inbox() -> dict[str, list[dict]]:
    return {
        "t1": [
            message(plain("Lunch Friday?"), msg_id="a", thread_id="t1"),
            message(plain("Yes!"), msg_id="b", thread_id="t1", labels=("SENT",)),
        ],
        "t2": [message(plain("Your receipt"), msg_id="c", thread_id="t2")],
        "t3": [message(plain("Newsletter"), msg_id="d", thread_id="t3")],
    }


def test_fetch_stores_full_threads_and_paginates() -> None:
    conn = db.connect(":memory:")
    service = FakeGmail(_inbox(), page_size=2)
    stats = fetch_and_store(service, conn, "in:inbox", limit=10)
    assert stats.listed == 3  # a, c, d are in the inbox; b is your reply
    assert stats.threads == 3
    assert stats.stored == 4  # your reply in t1 comes with the thread
    assert stats.new == 4 and stats.updated == 0
    assert db.count_emails(conn) == 4


def test_limit_is_respected() -> None:
    conn = db.connect(":memory:")
    stats = fetch_and_store(FakeGmail(_inbox()), conn, "in:inbox", limit=1)
    assert stats.listed == 1
    assert stats.threads == 1


def test_refetch_skips_stored_threads() -> None:
    conn = db.connect(":memory:")
    fetch_and_store(FakeGmail(_inbox()), conn, "in:inbox", limit=10)
    service = FakeGmail(_inbox())
    stats = fetch_and_store(service, conn, "in:inbox", limit=10)
    assert stats.skipped_threads == 3
    assert service.thread_calls == 0
    assert db.count_emails(conn) == 4


def test_refresh_refetches_without_duplicates() -> None:
    conn = db.connect(":memory:")
    fetch_and_store(FakeGmail(_inbox()), conn, "in:inbox", limit=10)
    stats = fetch_and_store(FakeGmail(_inbox()), conn, "in:inbox", limit=10, refresh=True)
    assert stats.skipped_threads == 0
    assert stats.new == 0 and stats.updated == 4
    assert db.count_emails(conn) == 4


def test_new_message_in_stored_thread_is_fetched() -> None:
    conn = db.connect(":memory:")
    fetch_and_store(FakeGmail(_inbox()), conn, "in:inbox", limit=10)
    threads = _inbox()
    threads["t2"].append(message(plain("Updated receipt"), msg_id="c2", thread_id="t2"))
    stats = fetch_and_store(FakeGmail(threads), conn, "in:inbox", limit=10)
    assert stats.skipped_threads == 2
    assert stats.new == 1
    assert db.count_emails(conn) == 5


def test_rate_limit_waits_and_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[int] = []
    monkeypatch.setattr(gmail_client, "_sleep", waits.append)
    conn = db.connect(":memory:")
    stats = fetch_and_store(FakeGmail(_inbox(), rate_limit_failures=2), conn, "in:inbox", 10)
    assert waits == list(gmail_client.RATE_LIMIT_WAITS[:2])
    assert stats.stored == 4


def test_rate_limit_gives_up_eventually(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gmail_client, "_sleep", lambda _s: None)
    service = FakeGmail(_inbox(), rate_limit_failures=99)
    with pytest.raises(HttpError):
        fetch_and_store(service, db.connect(":memory:"), "in:inbox", 10)
    assert service.thread_calls == len(gmail_client.RATE_LIMIT_WAITS) + 1


def test_missing_thread_and_bad_message_are_counted_not_fatal() -> None:
    threads = _inbox()
    bad = message(plain("broken"), msg_id="e", thread_id="t4")
    del bad["threadId"]
    threads["t4"] = [bad]
    service = FakeGmail(threads)
    service.refs.append({"id": "z", "threadId": "deleted"})
    conn = db.connect(":memory:")
    stats = fetch_and_store(service, conn, "in:inbox", limit=10)
    assert stats.parse_errors == 1
    assert stats.missing_threads == 1
    assert db.count_emails(conn) == 4


def test_reparse_uses_stored_raw_messages() -> None:
    conn = db.connect(":memory:")
    fetch_and_store(FakeGmail(_inbox()), conn, "in:inbox", limit=10)
    conn.execute("UPDATE emails SET body_text = 'stale'")
    stats = reparse_all(conn)
    assert stats.updated == 4
    assert db.get_email(conn, "a")["body_text"] == "Lunch Friday?"
