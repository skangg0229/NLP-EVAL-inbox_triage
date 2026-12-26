"""Tests for classifier data building, class weights, and a tiny offline training run."""

from __future__ import annotations

import pytest
import torch
from synthetic import message, plain

from inbox_triage import db
from inbox_triage.classifier.dataset import build_splits, email_text
from inbox_triage.classifier.train import class_weights, train_classifier
from inbox_triage.config import load_config
from inbox_triage.labels import assign_split, save_label
from inbox_triage.parsing import parse_message

TEACHER = ("llm", "m", "v1")


@pytest.fixture
def cfg():
    return load_config()


def _thread_in(split: str, cfg, start: int = 0) -> str:
    """A thread id that hashes into ``split`` under the configured seed and ratios."""
    i = start
    while True:
        tid = f"thread{i}"
        if assign_split(tid, cfg.labeling.split_seed, cfg.labeling.split_ratios) == split:
            return tid
        i += 1


def _add(conn, email_id, thread_id, *, hand=None, teacher=None, cfg=None, sent=False):
    labels = ("SENT",) if sent else ("INBOX",)
    raw = message(plain(f"body of {email_id}"), msg_id=email_id, thread_id=thread_id,
                  labels=labels, subject=f"subj {email_id}")  # fmt: skip
    db.upsert_email(conn, parse_message(raw), raw)
    if hand:
        save_label(conn, email_id, hand, seed=cfg.labeling.split_seed,
                   ratios=cfg.labeling.split_ratios)  # fmt: skip
    if teacher:
        db.save_prediction(conn, db.Prediction(
            email_id=email_id, source=TEACHER[0], model_name=TEACHER[1],
            prompt_version=TEACHER[2], category=teacher,
            functions=[{"name": "show_plain", "args": {"email_id": email_id}}],
        ))  # fmt: skip


def test_email_text() -> None:
    assert email_text("A <a@x>", "Hi", "x" * 50, 10) == "From: A <a@x>\nSubject: Hi\n\n" + "x" * 10


def test_splits_never_include_test_threads(cfg) -> None:
    conn = db.connect(":memory:")
    train_t, val_t, test_t = (_thread_in(s, cfg) for s in ("train", "val", "test"))
    _add(conn, "h_train", train_t, hand="updates", teacher="promotions", cfg=cfg)
    _add(conn, "t_train", train_t, teacher="school", cfg=cfg)
    _add(conn, "h_val", val_t, hand="important", cfg=cfg)
    _add(conn, "t_val", val_t, teacher="updates", cfg=cfg)
    _add(conn, "h_test", test_t, hand="updates", cfg=cfg)
    _add(conn, "t_test", test_t, teacher="updates", cfg=cfg)  # teacher-only, but a test thread
    _add(conn, "mine", train_t, teacher="updates", cfg=cfg, sent=True)

    supervised = build_splits(conn, cfg, "supervised")
    assert {e.email_id for e in supervised.train} == {"h_train"}
    assert supervised.train[0].label == "updates"  # hand label, not the teacher's
    assert {e.email_id for e in supervised.val} == {"h_val"}

    distilled = build_splits(conn, cfg, "distilled", TEACHER)
    ids = {e.email_id for e in distilled.train + distilled.val}
    assert "h_test" not in ids and "t_test" not in ids and "mine" not in ids
    assert {e.email_id for e in distilled.train} == {"h_train", "t_train"}
    # Fewer than min_hand_val hand-labeled val emails → teacher val examples are added.
    assert distilled.val_source == "hand+teacher"
    assert {e.email_id for e in distilled.val} == {"h_val", "t_val"}
    assert "validation labels from" in distilled.summary()


def test_distilled_needs_teacher(cfg) -> None:
    with pytest.raises(ValueError):
        build_splits(db.connect(":memory:"), cfg, "distilled")


def test_class_weights() -> None:
    labels = ["a"] * 9 + ["b"]
    inv = class_weights(labels, ["a", "b", "c"], "inverse")
    assert inv[1] / inv[0] == pytest.approx(9)
    assert inv[:2].mean() == pytest.approx(1.0)  # normalized over classes seen in training
    sqrt = class_weights(labels, ["a", "b", "c"], "sqrt_inverse")
    assert sqrt[1] / sqrt[0] == pytest.approx(3)
    assert torch.allclose(class_weights(labels, ["a", "b"], "none"), torch.ones(2))


def _tiny_model_dir(tmp_path, labels):
    """A tiny random BERT + word-level tokenizer, saved locally (no download)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    words = "from subject body of a b c x y z hi lunch sale pay rent".split()
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *words])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]")  # fmt: skip
    fast.save_pretrained(tmp_path)
    config = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
                        num_labels=len(labels))  # fmt: skip
    BertForSequenceClassification(config).save_pretrained(tmp_path)
    return tmp_path


def test_tiny_training_run_saves_best_model(cfg, tmp_path) -> None:
    from inbox_triage.classifier.dataset import DatasetSplits, Example
    from inbox_triage.classifier.predict import TrainedClassifier

    labels = list(cfg.categories)
    model_dir = _tiny_model_dir(tmp_path / "base", labels)
    train = [Example(f"e{i}", "lunch hi" if i % 2 else "sale sale", "updates" if i % 2 else
                     "promotions", "train", "hand") for i in range(16)]  # fmt: skip
    val = [Example("v1", "lunch hi", "updates", "val", "hand"),
           Example("v2", "sale sale", "promotions", "val", "hand")]  # fmt: skip
    ccfg = cfg.classifier.model_copy(update={
        "base_model": str(model_dir), "device": "cpu", "epochs": 2, "batch_size": 8,
        "max_length": 16, "learning_rate": 1e-3,
    })  # fmt: skip
    out = tmp_path / "out"
    result = train_classifier(DatasetSplits(train, val, "hand", "v"), labels, ccfg, out,
                              "tiny", "supervised", log=lambda _m: None)  # fmt: skip
    assert 1 <= result.best_epoch <= 2
    assert (out / "metadata.json").exists()
    clf = TrainedClassifier(out, "cpu")
    preds = clf.predict(["lunch hi", "sale sale"])
    assert all(label in labels and 0 <= p <= 1 for label, p, _ in preds)
