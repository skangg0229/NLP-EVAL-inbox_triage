"""Tests for the model registry and the retrain promotion gate (no real training)."""

from __future__ import annotations

import json

import pytest
from test_classifier import _add, _thread_in

from inbox_triage import db
from inbox_triage.classifier import registry
from inbox_triage.config import load_config
from inbox_triage.retrain import gate, label_pool


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c.paths.models_dir = tmp_path / "models"
    return c


def _fake_model(cfg, name: str, labels: list[str] | None = None) -> None:
    d = registry.models_dir(cfg) / name
    d.mkdir(parents=True)
    labels = list(cfg.categories) if labels is None else labels
    (d / "metadata.json").write_text(json.dumps({"name": name, "labels": labels}))


def test_registry_current_and_promote(cfg) -> None:
    assert registry.current_model(cfg) is None
    _fake_model(cfg, "a")
    assert registry.current_model(cfg).name == "a"  # newest model when nothing promoted
    _fake_model(cfg, "b")
    registry.set_current(cfg, "a", "test")
    assert registry.current_model(cfg).name == "a"
    assert {p.name for p in registry.list_models(cfg)} == {"a", "b"}
    with pytest.raises(FileNotFoundError):
        registry.set_current(cfg, "missing", "test")


def test_registry_ignores_models_with_old_categories(cfg) -> None:
    _fake_model(cfg, "old", labels=["read_first", "fyi"])
    registry.set_current(cfg, "old", "before the category change")
    assert registry.current_model(cfg) is None
    _fake_model(cfg, "new")
    assert registry.current_model(cfg).name == "new"


def _store(conn, model: str, preds: dict[str, str]) -> None:
    for email_id, cat in preds.items():
        db.save_prediction(conn, db.Prediction(
            email_id=email_id, source="classifier", model_name=model, category=cat,
            functions=[{"name": "show_plain", "args": {"email_id": email_id}}]))  # fmt: skip


def _labeled_test_set(cfg, conn, n: int) -> list[str]:
    ids, start = [], 0
    for i in range(n):
        tid = _thread_in("test", cfg, start)
        start = int(tid.removeprefix("thread")) + 1
        _add(conn, f"e{i}", tid, hand=["updates", "promotions"][i % 2], cfg=cfg)
        ids.append(f"e{i}")
    return ids


def test_gate_first_model_promoted(cfg) -> None:
    conn = db.connect(":memory:")
    assert gate(conn, cfg, "new", None).promote


def test_gate_needs_enough_test_labels(cfg) -> None:
    conn = db.connect(":memory:")
    _labeled_test_set(cfg, conn, 3)
    decision = gate(conn, cfg, "new", "old")
    assert not decision.promote and "test labels" in decision.reason


def test_gate_compares_on_test_split(cfg) -> None:
    cfg.retrain.min_test_labels = 4
    conn = db.connect(":memory:")
    ids = _labeled_test_set(cfg, conn, 6)
    truth = {e: ["updates", "promotions"][i % 2] for i, e in enumerate(ids)}
    _store(conn, "good", truth)
    _store(conn, "bad", dict.fromkeys(ids, "updates"))
    better = gate(conn, cfg, "good", "bad")
    assert better.promote and better.comparison is not None
    worse = gate(conn, cfg, "bad", "good")
    assert not worse.promote and "stays current" in worse.reason
    assert label_pool(conn) == {"labeling": 6}


def test_gate_falls_back_to_validation_without_test_labels(cfg) -> None:
    from inbox_triage.classifier.dataset import DatasetSplits, Example

    conn = db.connect(":memory:")
    start, ids = 0, []
    for i in range(4):
        tid = _thread_in("val", cfg, start)
        start = int(tid.removeprefix("thread")) + 1
        _add(conn, f"v{i}", tid, cfg=cfg)
        ids.append(f"v{i}")
    truth = {e: ["updates", "promotions"][i % 2] for i, e in enumerate(ids)}
    val = DatasetSplits(
        train=[], val=[Example(e, "", lbl, "val", "teacher") for e, lbl in truth.items()],
        val_source="teacher", data_version="x")  # fmt: skip
    _store(conn, "good", truth)
    _store(conn, "bad", dict.fromkeys(ids, "updates"))
    better = gate(conn, cfg, "good", "bad", val)
    assert better.promote and better.provisional and "validation" in better.reason
    assert not gate(conn, cfg, "bad", "good", val).promote
    assert not gate(conn, cfg, "good", "bad").promote  # no val given → keep current
