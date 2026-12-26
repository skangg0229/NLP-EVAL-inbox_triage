"""Tests for the local web API (temporary database, no Gmail, no LLM)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from synthetic import html, message, multipart, plain

from inbox_triage import db, gmail_client
from inbox_triage.api.app import create_app
from inbox_triage.config import load_config
from inbox_triage.parsing import parse_message

HEADER = {"X-Inbox-Triage": "1"}


@pytest.fixture
def cfg(tmp_path: Path):
    base = load_config()
    paths = base.paths.model_copy(update={
        "db_path": tmp_path / "inbox.db",
        "gmail_token": tmp_path / "token.json",
        "gmail_credentials": tmp_path / "client_secret.json",
    })  # fmt: skip
    cfg = base.model_copy(update={"paths": paths})
    conn = db.connect(cfg.paths.db_path)
    emails = [
        ("e1", "t1", "important", "Dentist appointment",
         [{"name": "add_to_schedule", "args": {"title": "Dentist", "start": "2027-01-05T10:00"}},
          {"name": "create_action_item", "args": {"task": "Bring insurance card",
                                                   "due_date": "2027-01-05"}}]),
        ("e2", "t2", "promotions", "50% off everything", []),
        ("e3", "t3", "updates", "Your package shipped", []),
    ]  # fmt: skip
    for i, (msg_id, thread_id, category, subject, calls) in enumerate(emails):
        body = multipart("alternative", plain(f"{subject} body"), html(f"<p>{subject}</p>"))
        raw = message(body, msg_id=msg_id, thread_id=thread_id, subject=subject,
                      internal_ms=1_798_761_600_000 + i * 60_000)  # fmt: skip
        db.upsert_email(conn, parse_message(raw), raw)
        functions = [*calls, {"name": "show_plain", "args": {"email_id": msg_id}}]
        db.save_prediction(conn, db.Prediction(
            email_id=msg_id, source="llm", model_name="m", prompt_version="v2",
            category=category, functions=functions, reason="because",
        ))  # fmt: skip
    conn.commit()
    conn.close()
    return cfg


@pytest.fixture
def client(cfg) -> TestClient:
    return TestClient(create_app(cfg), base_url="http://localhost")


def test_rejects_other_hosts(cfg) -> None:
    other = TestClient(create_app(cfg), base_url="http://evil.example")
    assert other.get("/api/meta").status_code == 400


def test_mutations_need_app_header(client: TestClient) -> None:
    assert client.post("/api/emails/e3/label", json={"category": "updates"}).status_code == 403
    assert client.post("/api/sync").status_code == 403
    assert client.post("/api/auth/logout").status_code == 403


def test_signed_out_status(client: TestClient) -> None:
    status = client.get("/api/auth/status").json()
    assert status == {"signed_in": False, "email": None, "owner": None,
                      "credentials_file": False}  # fmt: skip
    r = client.get("/api/auth/login", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login?error=no_credentials"


def test_overview_and_lists(client: TestClient) -> None:
    ov = client.get("/api/overview").json()
    assert ov["counts"]["important"] == 1 and ov["counts"]["promotions"] == 1
    assert [e["id"] for e in ov["important"]["items"]] == ["e1"]
    assert ov["events"][0]["title"] == "Dentist"
    assert ov["todo_count"] == 1

    page = client.get("/api/emails", params={"category": "promotions"}).json()
    assert page["total"] == 1 and page["items"][0]["subject"] == "50% off everything"
    found = client.get("/api/emails", params={"q": "package"}).json()
    assert [e["id"] for e in found["items"]] == ["e3"]


def test_email_detail_and_document(client: TestClient) -> None:
    detail = client.get("/api/emails/e1").json()
    assert detail["subject"] == "Dentist appointment"
    assert detail["prediction"]["category"] == "important"
    assert client.get("/api/emails/nope").status_code == 404

    doc = client.get("/api/emails/e1/document")
    assert doc.status_code == 200
    assert "<p>Dentist appointment</p>" in doc.text
    assert "default-src 'none'" in doc.headers["content-security-policy"]
    assert doc.headers["x-blocked-images"] == "0"


def test_label_overrides_prediction_and_can_be_undone(client: TestClient) -> None:
    r = client.post("/api/emails/e2/label", json={"category": "updates"}, headers=HEADER)
    assert r.status_code == 200 and r.json()["split"] in ("train", "val", "test")
    counts = client.get("/api/overview").json()["counts"]
    assert counts.get("promotions", 0) == 0 and counts["updates"] == 2

    bad = client.post("/api/emails/e2/label", json={"category": "spam"}, headers=HEADER)
    assert bad.status_code == 422
    assert client.delete("/api/emails/e2/label", headers=HEADER).status_code == 200
    assert client.get("/api/overview").json()["counts"]["promotions"] == 1


def test_labeling_queue_skips(client: TestClient) -> None:
    first = client.get("/api/labeling/next").json()
    assert first["remaining"] == 3
    rest = client.get("/api/labeling/next", params={"skip": [first["email_id"]]}).json()
    assert rest["remaining"] == 2 and rest["email_id"] != first["email_id"]


class _FakeFlow:
    pass


def _fake_sign_in(monkeypatch: pytest.MonkeyPatch, email: str) -> list:
    saved: list = []
    monkeypatch.setattr(
        gmail_client,
        "start_web_sign_in",
        lambda cfg, uri: ("https://accounts.example/auth", "S1", _FakeFlow()),
    )
    monkeypatch.setattr(gmail_client, "finish_web_sign_in", lambda flow, code: "CREDS")
    monkeypatch.setattr(gmail_client, "service_for", lambda creds: "SERVICE")
    monkeypatch.setattr(gmail_client, "account_email", lambda service: email)
    monkeypatch.setattr(gmail_client, "save_token", lambda cfg, creds: saved.append(creds))
    return saved  # fmt: skip


def test_sign_in_sets_owner(client: TestClient, cfg, monkeypatch: pytest.MonkeyPatch) -> None:
    saved = _fake_sign_in(monkeypatch, "me@example.com")
    r = client.get("/api/auth/login", follow_redirects=False)
    assert r.headers["location"] == "https://accounts.example/auth"
    r = client.get("/api/auth/callback", params={"state": "S1", "code": "C"},
                   follow_redirects=False)  # fmt: skip
    assert r.headers["location"] == "/" and saved == ["CREDS"]
    conn = db.connect(cfg.paths.db_path)
    assert db.get_meta(conn, "account_email") == "me@example.com"
    conn.close()


def test_other_account_is_rejected(client: TestClient, cfg, monkeypatch) -> None:
    conn = db.connect(cfg.paths.db_path)
    db.set_meta(conn, "account_email", "me@example.com")
    conn.commit()
    conn.close()
    saved = _fake_sign_in(monkeypatch, "someone.else@example.com")
    client.get("/api/auth/login", follow_redirects=False)
    r = client.get("/api/auth/callback", params={"state": "S1", "code": "C"},
                   follow_redirects=False)  # fmt: skip
    assert r.headers["location"] == "/login?error=other_account"
    assert saved == []  # the other account's token is never stored


def test_callback_needs_known_state(client: TestClient, monkeypatch) -> None:
    _fake_sign_in(monkeypatch, "me@example.com")
    r = client.get("/api/auth/callback", params={"state": "forged", "code": "C"},
                   follow_redirects=False)  # fmt: skip
    assert r.headers["location"] == "/login?error=expired"
    r = client.get("/api/auth/callback", params={"error": "access_denied"},
                   follow_redirects=False)  # fmt: skip
    assert r.headers["location"] == "/login?error=access_denied"


def test_api_paths_never_fall_through_to_the_web_app(client: TestClient) -> None:
    assert client.get("/api/nope").status_code == 404
