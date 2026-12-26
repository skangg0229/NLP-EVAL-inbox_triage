"""Tests for evaluating stored predictors, baselines, comparisons, reports and self-agreement."""

from __future__ import annotations

import pytest
from synthetic import message, plain

from inbox_triage import db
from inbox_triage.config import load_config
from inbox_triage.evaluation.harness import (
    compare,
    data_version,
    evaluate,
    gmail_tab_baseline,
    labeled_split,
    majority_baseline,
    resolve_predictor,
)
from inbox_triage.evaluation.report import render_comparison, render_eval, save_report
from inbox_triage.labels import (
    get_label,
    relabel_candidates,
    relabel_pairs,
    save_label,
    save_relabel,
)
from inbox_triage.parsing import parse_message

ALL_TEST = {"train": 0.0, "val": 0.0, "test": 1.0}
ALL_TRAIN = {"train": 1.0, "val": 0.0, "test": 0.0}

# email id -> (gmail tab, true label, llm prediction)
DATA = {
    "e1": ("CATEGORY_PROMOTIONS", "promotions", "promotions"),
    "e2": ("CATEGORY_PROMOTIONS", "promotions", "updates"),
    "e3": ("CATEGORY_UPDATES", "updates", "updates"),
    "e4": ("CATEGORY_UPDATES", "school", "school"),
    "e5": ("CATEGORY_PERSONAL", "important", "updates"),
    "e6": ("CATEGORY_SOCIAL", "promotions", "promotions"),
}


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config()
    cfg.eval.bootstrap_samples = 200
    cfg.paths.reports_dir = tmp_path / "reports"
    return cfg


@pytest.fixture
def conn(cfg):
    conn = db.connect(":memory:")
    for i, (email_id, (tab, label, pred)) in enumerate(DATA.items()):
        raw = message(plain(email_id), msg_id=email_id, thread_id=f"t{i}", labels=("INBOX", tab),
                      subject=f"Subject {email_id}")  # fmt: skip
        db.upsert_email(conn, parse_message(raw), raw)
        save_label(conn, email_id, label, seed=1, ratios=ALL_TEST)
        db.save_prediction(
            conn,
            db.Prediction(
                email_id=email_id, source="llm", model_name="qwen3:8b", prompt_version="v1-abc",
                category=pred, reason=f"reason {email_id}", latency_ms=1000 + i,
                functions=[{"name": "show_plain", "args": {"email_id": email_id}}],
            ),
        )  # fmt: skip
    conn.commit()
    return conn


def test_evaluate_stored_llm(conn, cfg) -> None:
    predictor = resolve_predictor(conn, cfg, "llm")
    assert predictor.name == "llm · qwen3:8b · prompt v1-abc"
    result = evaluate(conn, cfg, predictor)
    assert result.n_labeled == 6 and result.coverage == 1.0
    assert result.accuracy.value == pytest.approx(4 / 6)
    assert result.latency_mean_ms == pytest.approx(1002.5)
    assert {e for e, _, _ in result.errors()} == {"e2", "e5"}
    # Missed important (cost 5) + promotions→updates (cost 1), over 6 emails.
    assert result.cost.value == pytest.approx((5 + 1) / 6)


def test_specific_spec_and_unknown_spec(conn, cfg) -> None:
    assert resolve_predictor(conn, cfg, "llm:qwen3:8b@v1-abc").predictions
    with pytest.raises(ValueError):
        resolve_predictor(conn, cfg, "llm:qwen3:8b@nope")
    with pytest.raises(ValueError):
        resolve_predictor(conn, cfg, "classifier")


def test_gmail_tab_baseline(conn, cfg) -> None:
    result = evaluate(conn, cfg, gmail_tab_baseline(conn, list(cfg.categories)))
    # Promotions → promotions (e1, e2), Updates → updates (e3), Primary → important (e5) right;
    # e4 (school) and e6 (Social tab, labeled promotions) wrong.
    assert result.accuracy.value == pytest.approx(4 / 6)


def test_majority_baseline_uses_train_labels_only(conn, cfg) -> None:
    with pytest.raises(ValueError):
        majority_baseline(conn)  # every label is in test
    raw = message(plain("x"), msg_id="tr", thread_id="ttr")
    db.upsert_email(conn, parse_message(raw), raw)
    save_label(conn, "tr", "updates", seed=1, ratios=ALL_TRAIN)
    assert majority_baseline(conn).name == "baseline · always updates"


def test_coverage_when_predictions_missing(conn, cfg) -> None:
    conn.execute("DELETE FROM predictions WHERE email_id IN ('e1', 'e2')")
    result = evaluate(conn, cfg, resolve_predictor(conn, cfg, "llm"))
    assert result.coverage == pytest.approx(4 / 6)
    assert len(result.email_ids) == 4


def test_compare_and_reports(conn, cfg) -> None:
    a = gmail_tab_baseline(conn, list(cfg.categories))
    b = resolve_predictor(conn, cfg, "llm")
    comparison = compare(conn, cfg, a, b)
    assert comparison.n == 6
    assert comparison.accuracy_diff.value == pytest.approx(0.0)

    md = render_comparison(cfg, comparison)
    assert "McNemar" in md and "B − A" in md

    single = render_eval(conn, cfg, evaluate(conn, cfg, b))
    for section in ("Headline metrics", "Per-class scores", "Confusion matrix", "Subject e5"):
        assert section in single
    assert "Only 6 labeled test emails" in single  # caveat for a tiny test set
    path = save_report(cfg, single, b.name)
    assert path.exists() and path.parent == cfg.paths.reports_dir


def test_data_version_changes_with_labels(conn) -> None:
    before = data_version(labeled_split(conn, "test"))
    conn.execute("UPDATE labels SET category = 'updates' WHERE email_id = 'e1'")
    assert data_version(labeled_split(conn, "test")) != before


def test_self_agreement_flow(conn, cfg) -> None:
    assert relabel_candidates(conn, n=30, min_age_days=7, seed=0) == []  # labels too recent
    candidates = relabel_candidates(conn, n=3, min_age_days=0, seed=0)
    assert len(candidates) == 3
    save_relabel(conn, candidates[0], "updates")
    assert get_label(conn, candidates[0])["category"] == DATA[candidates[0]][1]  # unchanged
    assert candidates[0] not in relabel_candidates(conn, n=3, min_age_days=0, seed=0)
    assert len(relabel_candidates(conn, n=3, min_age_days=0, seed=0)) == 2  # 1 of 3 done
    assert relabel_pairs(conn) == [(candidates[0], DATA[candidates[0]][1], "updates")]
