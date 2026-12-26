"""Offline tests for prompt building, retry logic and the classify pipeline (fake Ollama)."""

from __future__ import annotations

import json
from datetime import datetime
from types import SimpleNamespace

import pytest
from synthetic import message, plain

from inbox_triage import db
from inbox_triage.config import load_config
from inbox_triage.llm import (
    EmailInput,
    Triager,
    build_messages,
    build_system_prompt,
    prompt_id,
    render_email,
)
from inbox_triage.parsing import parse_message
from inbox_triage.pipeline import classify_pending, summarize_predictions

VALID = {
    "reason": "A friend needs an answer.",
    "category": "school",
    "confidence": 0.9,
    "show_as_thread": False,
    "summary": None,
    "events": [{"title": "Dinner", "start": "2027-01-08T19:00", "end": None, "location": None}],
    "action_items": [{"task": "Reply to Jamie", "due_date": "2027-01-06"}],
}


class FakeOllama:
    """Returns scripted contents in order and records every request."""

    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.requests: list[dict] = []

    def chat(self, **kwargs) -> SimpleNamespace:
        self.requests.append(kwargs)
        content = self.contents.pop(0) if self.contents else json.dumps(VALID)
        return SimpleNamespace(
            message=SimpleNamespace(content=content), prompt_eval_count=100, eval_count=20
        )


@pytest.fixture
def cfg():
    return load_config()


def _email(**kw) -> EmailInput:
    base = {
        "sender": "Jamie <jamie@example.com>",
        "recipients": ["me@example.com"],
        "subject": "dinner?",
        "date": datetime.fromisoformat("2027-01-04T09:00:00-08:00"),
        "body": "Dinner Friday?",
    }
    return EmailInput(**{**base, **kw})


# ------------------------------------------------------------------------------ prompt


def test_system_prompt_lists_categories_and_rules(cfg) -> None:
    prompt = build_system_prompt(cfg)
    for name in cfg.categories:
        assert f"- {name}:" in prompt
    assert "Selling beats topic" in prompt


def test_render_email_has_weekday_truncation_and_thread_context(cfg) -> None:
    text = render_email(
        _email(body="x" * 50, position=2, thread_size=2, previous=[("Bob", "Lunch?\n Sure")]),
        max_body_chars=10,
    )
    assert "Monday, 2027-01-04 09:00" in text
    assert "x" * 10 + "\n[…truncated]" in text
    assert "message 2 of 2" in text
    assert "- Bob: Lunch? Sure" in text


def test_prompt_id_changes_with_prompt(cfg) -> None:
    first = prompt_id(cfg)
    assert first.startswith(cfg.llm.prompt_version + "-")
    assert prompt_id(cfg) == first
    cfg.triage_rules.append("A new rule.")
    assert prompt_id(cfg) != first


def test_few_shots_skipped_if_category_removed(cfg) -> None:
    cfg.categories.pop("important")
    messages = build_messages(cfg, _email())
    assert [m["role"] for m in messages] == ["system"] + ["user", "assistant"] * 2 + ["user"]
    shown = [json.loads(m["content"])["category"] for m in messages if m["role"] == "assistant"]
    assert shown == ["promotions", "events"]  # the "important" dinner example is skipped


# ------------------------------------------------------------------------------- retry


def test_valid_first_try(cfg) -> None:
    client = FakeOllama([json.dumps(VALID)])
    result = Triager(cfg, client=client).triage(_email())
    assert result.output is not None and result.output.category == "school"
    assert result.attempts == 1
    assert result.prompt_tokens == 100 and result.output_tokens == 20
    request = client.requests[0]
    assert request["format"]["properties"]["category"]["enum"] == list(cfg.categories)
    assert request["think"] is False
    assert request["options"]["temperature"] == 0.0


def test_retry_includes_validation_error(cfg) -> None:
    bad = json.dumps({**VALID, "action_items": [{"task": "Reply", "due_date": "Wednesday"}]})
    client = FakeOllama([bad, json.dumps(VALID)])
    result = Triager(cfg, client=client).triage(_email())
    assert result.output is not None
    assert result.attempts == 2
    retry_messages = client.requests[1]["messages"]
    assert retry_messages[-2] == {"role": "assistant", "content": bad}
    assert "due_date" in retry_messages[-1]["content"]


def test_gives_up_after_max_retries(cfg) -> None:
    client = FakeOllama(["not json", '{"category": "nope"}'])
    result = Triager(cfg, client=client).triage(_email())
    assert result.output is None
    assert result.attempts == cfg.llm.max_retries + 1
    assert result.error


# ----------------------------------------------------------------------------- pipeline


def _db_with_emails() -> object:
    conn = db.connect(":memory:")
    for i, labels in enumerate([("INBOX",), ("INBOX",), ("SENT",)]):
        raw = message(plain(f"body {i}"), msg_id=f"m{i}", thread_id=f"t{i}", labels=labels)
        db.upsert_email(conn, parse_message(raw), raw)
    return conn


def test_classify_stores_predictions_events_and_fallbacks(cfg) -> None:
    conn = _db_with_emails()
    client = FakeOllama([json.dumps(VALID), "garbage", "still garbage"])
    triager = Triager(cfg, client=client)
    n = classify_pending(conn, cfg, triager)
    assert n == 2  # the SENT message is not classified

    rows = {
        r["email_id"]: r for r in db.get_predictions(conn, "llm", cfg.llm.model, triager.prompt_id)
    }
    valid = [r for r in rows.values() if r["valid"]]
    invalid = [r for r in rows.values() if not r["valid"]]
    assert len(valid) == 1 and len(invalid) == 1
    assert invalid[0]["category"] == cfg.llm.fallback_category
    assert json.loads(invalid[0]["functions_json"]) == [
        {"name": "show_plain", "args": {"email_id": invalid[0]["email_id"]}}
    ]
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM action_items").fetchone()[0] == 1

    # Re-running does nothing; the summary reflects both rows.
    assert classify_pending(conn, cfg, triager) == 0
    summary = summarize_predictions(conn, "llm", cfg.llm.model, triager.prompt_id)
    assert summary.n == 2
    assert summary.first_try_valid == 1
    assert summary.final_invalid == 1
    assert "JSON failure rate" in summary.format()


def test_reclassify_replaces_events(cfg) -> None:
    conn = _db_with_emails()
    triager = Triager(cfg, client=FakeOllama([]))
    classify_pending(conn, cfg, triager)
    conn.execute("DELETE FROM predictions WHERE email_id = 'm1'")  # cascade removes its events
    classify_pending(conn, cfg, triager)
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2


class FlakyOllama(FakeOllama):
    """Raises a timeout on the listed call numbers (1-based)."""

    def __init__(self, fail_on: set[int]) -> None:
        super().__init__([])
        self.fail_on = fail_on

    def chat(self, **kwargs) -> SimpleNamespace:
        if len(self.requests) + 1 in self.fail_on:
            self.requests.append(kwargs)
            raise TimeoutError("timed out")
        return super().chat(**kwargs)


def _store_emails(conn, n: int) -> None:
    for i in range(n):
        raw = message(plain(f"body {i}"), msg_id=f"m{i}", thread_id=f"t{i}")
        db.upsert_email(conn, parse_message(raw), raw)


def test_classify_skips_failed_calls_and_retries_later(cfg) -> None:
    conn = db.connect(":memory:")
    _store_emails(conn, 3)
    triager = Triager(cfg, client=FlakyOllama({2}))
    assert classify_pending(conn, cfg, triager) == 3
    assert len(db.get_predictions(conn, "llm", cfg.llm.model, triager.prompt_id)) == 2
    # The skipped email is still pending, so the next run picks it up.
    assert classify_pending(conn, cfg, Triager(cfg, client=FakeOllama([]))) == 1


def test_classify_stops_when_server_is_down(cfg) -> None:
    conn = db.connect(":memory:")
    _store_emails(conn, 5)
    with pytest.raises(RuntimeError, match="in a row"):
        classify_pending(conn, cfg, Triager(cfg, client=FlakyOllama({1, 2, 3, 4, 5})))
