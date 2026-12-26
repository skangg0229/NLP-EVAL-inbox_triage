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
        "data_dir": tmp_path,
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


def _fake_sign_in(monkeypatch: pytest.MonkeyPatch, email: str) -> list[Path]:
    """Stub Google: sign-in succeeds as ``email``; returns where tokens were saved."""
    saved: list[Path] = []

    def save_token(cfg, creds) -> None:
        path = cfg.resolve(cfg.paths.gmail_token)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        saved.append(path)

    monkeypatch.setattr(
        gmail_client,
        "start_web_sign_in",
        lambda cfg, uri: ("https://accounts.example/auth", "S1", _FakeFlow()),
    )
    monkeypatch.setattr(gmail_client, "finish_web_sign_in", lambda flow, code: "CREDS")
    monkeypatch.setattr(gmail_client, "service_for", lambda creds: "SERVICE")
    monkeypatch.setattr(gmail_client, "account_email", lambda service: email)
    monkeypatch.setattr(gmail_client, "save_token", save_token)
    return saved  # fmt: skip


def _sign_in(client: TestClient, monkeypatch, email: str) -> list[Path]:
    saved = _fake_sign_in(monkeypatch, email)
    r = client.get("/api/auth/login", follow_redirects=False)
    assert r.headers["location"] == "https://accounts.example/auth"
    r = client.get("/api/auth/callback", params={"state": "S1", "code": "C"},
                   follow_redirects=False)  # fmt: skip
    assert r.headers["location"] == "/"
    return saved


def _set_owner(cfg, email: str) -> None:
    conn = db.connect(cfg.paths.db_path)
    db.set_meta(conn, "account_email", email)
    conn.commit()
    conn.close()


def _tokens_are_valid(monkeypatch) -> None:
    """Treat any saved token file as valid (no real Google)."""

    def load_credentials(cfg, interactive=True):
        if not cfg.resolve(cfg.paths.gmail_token).exists():
            raise gmail_client.NotSignedIn
        return "CREDS"

    monkeypatch.setattr(gmail_client, "load_credentials", load_credentials)


def test_first_sign_in_sets_owner(client: TestClient, cfg, monkeypatch) -> None:
    saved = _sign_in(client, monkeypatch, "me@example.com")
    assert saved == [cfg.paths.gmail_token]  # the configured paths: scripts keep working
    conn = db.connect(cfg.paths.db_path)
    assert db.get_meta(conn, "account_email") == "me@example.com"
    conn.close()


def test_second_account_gets_its_own_profile(client: TestClient, cfg, monkeypatch) -> None:
    _set_owner(cfg, "me@example.com")
    saved = _sign_in(client, monkeypatch, "Dad@Example.com")
    folder = cfg.paths.data_dir / "profiles" / "dad@example.com"
    assert saved == [folder / "token.json"]
    assert not cfg.paths.gmail_token.exists()  # the owner's token is untouched
    _tokens_are_valid(monkeypatch)

    # The app now shows the new, empty profile: none of the owner's mail.
    assert client.get("/api/auth/status").json()["email"] == "Dad@Example.com"
    meta = client.get("/api/meta").json()
    assert meta["emails"] == 0 and meta["default_predictor"] is None
    assert client.get("/api/emails/e1").status_code == 404

    accounts = client.get("/api/auth/accounts").json()["accounts"]
    assert [(a["email"], a["active"], a["signed_in"]) for a in accounts] == [
        ("me@example.com", False, False),
        ("Dad@Example.com", True, True),
    ]


def test_switch_between_accounts(client: TestClient, cfg, monkeypatch) -> None:
    _sign_in(client, monkeypatch, "me@example.com")
    _sign_in(client, monkeypatch, "dad@example.com")
    _tokens_are_valid(monkeypatch)
    assert client.get("/api/meta").json()["emails"] == 0

    r = client.post("/api/auth/switch", json={"email": "ME@example.com"}, headers=HEADER)
    assert r.status_code == 200 and r.json()["email"] == "me@example.com"
    assert client.get("/api/meta").json()["emails"] == 3
    assert (cfg.paths.data_dir / "active_account").read_text().strip() == "me@example.com"

    # A restarted server opens the last active account.
    fresh = TestClient(create_app(cfg), base_url="http://localhost")
    assert fresh.get("/api/meta").json()["emails"] == 3

    unknown = client.post("/api/auth/switch", json={"email": "x@example.com"}, headers=HEADER)
    assert unknown.status_code == 404
    assert client.post("/api/auth/switch", json={"email": "me@example.com"}).status_code == 403


def test_sign_out_only_removes_the_active_token(client: TestClient, cfg, monkeypatch) -> None:
    _sign_in(client, monkeypatch, "me@example.com")
    dad = _sign_in(client, monkeypatch, "dad@example.com")[0]
    assert client.post("/api/auth/logout", headers=HEADER).status_code == 200
    assert not dad.exists() and cfg.paths.gmail_token.exists()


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
