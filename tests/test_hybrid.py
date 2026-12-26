"""Offline tests for the hybrid classifier + LLM pipeline (fake classifier, fake Ollama)."""

from __future__ import annotations

import json

import pytest
from synthetic import message, plain
from test_llm import VALID, FakeOllama

from inbox_triage import db
from inbox_triage.config import load_config
from inbox_triage.hybrid import (
    choose_route,
    hybrid_model_name,
    hybrid_pending,
    plain_calls,
    route_counts,
)
from inbox_triage.llm import Triager
from inbox_triage.parsing import parse_message

CATEGORIES = list(load_config().categories)


def _probs(label: str, prob: float, **others: float) -> dict[str, float]:
    """``label`` gets ``prob``; ``others`` are set explicitly; the rest share what's left."""
    rest = [c for c in CATEGORIES if c != label and c not in others]
    share = (1.0 - prob - sum(others.values())) / len(rest)
    return {c: prob if c == label else others.get(c, share) for c in CATEGORIES}


class FakeClassifier:
    """Predicts from a subject → (label, prob) table."""

    name = "fake-clf"

    def __init__(self, table: dict[str, tuple[str, float] | dict[str, float]]) -> None:
        self.table = table

    def predict_proba(
        self, texts: list[str], batch_size: int = 32
    ) -> list[tuple[dict[str, float], float]]:
        out = []
        for text in texts:
            entry = self.table[next(s for s in self.table if s in text)]
            out.append((entry if isinstance(entry, dict) else _probs(*entry), 2.0))
        return out


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    yield c
    c.close()


def _add(conn, msg_id: str, subject: str, thread_id: str | None = None, ms: int = 0,
         *, bulk: bool = True) -> None:  # fmt: skip
    """``bulk`` mail sits in the Updates tab with an unsubscribe header (no "might be important"
    signal); otherwise it looks personal: Primary tab, no unsubscribe header."""
    labels = ("INBOX", "CATEGORY_UPDATES") if bulk else ("INBOX", "CATEGORY_PERSONAL")
    raw = message(plain(f"Body of {subject}"), msg_id=msg_id, thread_id=thread_id or f"t-{msg_id}",
                  subject=subject, internal_ms=1_798_761_600_000 + ms, labels=labels)  # fmt: skip
    if bulk:
        raw["payload"]["headers"].append({"name": "List-Unsubscribe", "value": "<mailto:u@x>"})
    db.upsert_email(conn, parse_message(raw), raw)


def test_choose_route(cfg) -> None:
    def route(label, prob, thread=1, **kw):
        return choose_route(cfg, _probs(label, prob), thread, **kw)

    assert route("promotions", 0.95) == "classifier"
    assert route("school", 0.95) == "llm_extract"
    assert route("updates", 0.95, cfg.hybrid.long_thread) == "llm_extract"
    assert route("updates", cfg.hybrid.confidence_threshold - 0.01) == "llm_decide"


def test_choose_route_might_be_important(cfg) -> None:
    t = cfg.hybrid.protect_threshold
    sure = _probs("promotions", 0.97)
    assert choose_route(cfg, sure, 1) == "classifier"
    # Some probability of "important", although "promotions" is the confident top class.
    assert choose_route(cfg, _probs("promotions", 1 - t, important=t), 1) == "llm_protect"
    assert choose_route(cfg, sure, 1, primary=True) == "llm_protect"
    assert choose_route(cfg, sure, 1, unsubscribe=False) == "llm_protect"
    # Already predicted important: no second opinion needed (it goes to extraction instead).
    assert choose_route(cfg, _probs("important", 0.9), 1, primary=True) == "llm_extract"
    # Each check can be switched off.
    cfg.hybrid.primary_tab = False
    cfg.hybrid.no_unsubscribe = False
    cfg.hybrid.protect_threshold = 1.0
    assert choose_route(cfg, _probs("promotions", 0.8, important=0.2), 1, primary=True,
                        unsubscribe=False) == "classifier"  # fmt: skip


def test_hybrid_model_name_changes_with_routing(cfg) -> None:
    before = hybrid_model_name("clf", cfg)
    assert before.startswith(f"clf+{cfg.llm.model}+routing-")
    cfg.hybrid.protect_threshold = 0.5
    assert hybrid_model_name("clf", cfg) != before


def test_personal_looking_mail_goes_to_llm_and_llm_decides(cfg, conn) -> None:
    _add(conn, "m1", "You received money", bulk=False)
    clf = FakeClassifier({"received money": ("promotions", 0.97)})
    answer = VALID | {"category": "important"}
    triager = Triager(cfg, client=FakeOllama([json.dumps(answer)]))
    hybrid_pending(conn, cfg, clf, triager)
    row = db.get_predictions(conn, "hybrid", hybrid_model_name(clf.name, cfg),
                             triager.prompt_id)[0]  # fmt: skip
    extra = json.loads(row["extra_json"])
    assert extra["route"] == "llm_protect"
    assert extra["primary_tab"] is True and extra["unsubscribe"] is False
    assert row["category"] == "important"


def test_plain_calls() -> None:
    assert plain_calls("m1", "t1", 1) == [{"name": "show_plain", "args": {"email_id": "m1"}}]
    assert plain_calls("m1", "t1", 2)[0]["name"] == "show_as_thread"


def test_hybrid_routes_and_llm_calls(cfg, conn) -> None:
    _add(conn, "m1", "Big sale today")
    _add(conn, "m2", "Dinner Friday")
    _add(conn, "m3", "Something ambiguous")
    clf = FakeClassifier({
        "Big sale": ("promotions", 0.97),
        "Dinner": ("school", 0.9),
        "ambiguous": ("updates", 0.4),
    })  # fmt: skip
    ollama = FakeOllama([json.dumps(VALID), json.dumps(VALID)])
    triager = Triager(cfg, client=ollama)
    assert hybrid_pending(conn, cfg, clf, triager) == 3
    assert len(ollama.requests) == 2  # the confident promo never reaches the LLM

    model = hybrid_model_name(clf.name, cfg)
    rows = {r["email_id"]: r for r in db.get_predictions(conn, "hybrid", model, triager.prompt_id)}
    promo, dinner, ambiguous = rows["m1"], rows["m2"], rows["m3"]

    assert promo["category"] == "promotions"
    assert json.loads(promo["functions_json"])[0]["name"] == "show_plain"
    assert json.loads(promo["extra_json"])["route"] == "classifier"

    # Extraction route: classifier's category, LLM's events and to-dos.
    assert dinner["category"] == "school"
    names = [c["name"] for c in json.loads(dinner["functions_json"])]
    assert "add_to_schedule" in names and "create_action_item" in names
    assert dinner["latency_ms"] >= 2

    # Low confidence: the LLM's category wins.
    extra = json.loads(ambiguous["extra_json"])
    assert extra["route"] == "llm_decide" and extra["classifier_category"] == "updates"
    assert ambiguous["category"] == VALID["category"]

    assert route_counts(conn, model, triager.prompt_id) == {
        "classifier": 1, "llm_extract": 1, "llm_decide": 1, "llm_protect": 0}  # fmt: skip
    # The LLM-only predictions were stored too, for reuse.
    assert len(db.get_predictions(conn, "llm", cfg.llm.model, triager.prompt_id)) == 2


def test_hybrid_reuses_stored_llm_and_resumes(cfg, conn) -> None:
    _add(conn, "m1", "Dinner Friday")
    clf = FakeClassifier({"Dinner": ("school", 0.9)})
    triager = Triager(cfg, client=FakeOllama([json.dumps(VALID)]))
    hybrid_pending(conn, cfg, clf, triager)
    # A second run has nothing to do; a run under a new classifier name reuses the LLM answer.
    assert hybrid_pending(conn, cfg, clf, triager) == 0
    clf2 = FakeClassifier({"Dinner": ("school", 0.9)})
    clf2.name = "fake-clf-2"
    ollama2 = FakeOllama([])
    assert hybrid_pending(conn, cfg, clf2, Triager(cfg, client=ollama2)) == 1
    assert ollama2.requests == []
    row = db.get_predictions(conn, "hybrid", hybrid_model_name("fake-clf-2", cfg),
                             triager.prompt_id)[0]  # fmt: skip
    assert json.loads(row["extra_json"])["llm_reused"] is True


def test_invalid_llm_falls_back_to_classifier_category(cfg, conn) -> None:
    _add(conn, "m1", "Something ambiguous")
    clf = FakeClassifier({"ambiguous": ("events", 0.3)})
    triager = Triager(cfg, client=FakeOllama(["not json"] * (cfg.llm.max_retries + 1)))
    hybrid_pending(conn, cfg, clf, triager)
    row = db.get_predictions(conn, "hybrid", hybrid_model_name(clf.name, cfg),
                             triager.prompt_id)[0]  # fmt: skip
    assert row["category"] == "events"
    assert row["valid"] == 0


def test_long_thread_goes_to_llm(cfg, conn) -> None:
    for i in range(cfg.hybrid.long_thread):
        _add(conn, f"m{i}", f"Re: plans {i}", thread_id="t-shared", ms=i * 1000)
    clf = FakeClassifier({"plans": ("updates", 0.99)})
    ollama = FakeOllama([])
    hybrid_pending(conn, cfg, clf, Triager(cfg, client=ollama))
    assert len(ollama.requests) == cfg.hybrid.long_thread


def test_migration_adds_extra_json() -> None:
    import sqlite3

    raw = sqlite3.connect(":memory:")
    old_schema = db.SCHEMA.replace(
        "    extra_json     TEXT NOT NULL DEFAULT '{}',  -- predictor-specific details "
        "(e.g. hybrid route)\n",
        "",
    )
    assert "extra_json" not in old_schema
    raw.executescript(old_schema)
    raw.row_factory = sqlite3.Row
    db.init_db(raw)
    assert "extra_json" in {r[1] for r in raw.execute("PRAGMA table_info(predictions)")}
