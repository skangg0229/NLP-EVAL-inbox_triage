"""Phase 7: feedback loop. Corrections made in the dashboard are saved as labels (source
``dashboard``), so they join the training pool automatically. ``retrain`` trains a new classifier
on the current pool and promotes it only if it is not worse than the current one on the frozen
test split.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from inbox_triage.classifier import registry
from inbox_triage.classifier.dataset import DatasetSplits, build_splits
from inbox_triage.classifier.predict import TrainedClassifier, classify_all
from inbox_triage.classifier.train import TrainResult, train_classifier
from inbox_triage.config import Config
from inbox_triage.evaluation.harness import (
    Comparison,
    compare,
    labeled_split,
    resolve_predictor,
    stored_predictor,
)
from inbox_triage.evaluation.metrics import macro_f1
from inbox_triage.evaluation.report import render_comparison

MIN_TRAIN = 20


@dataclass
class GateDecision:
    """Whether a newly trained model replaces the current one, and why."""

    promote: bool
    reason: str
    n_test: int
    comparison: Comparison | None = None
    provisional: bool = False  # decided on validation emails, not the test set


def label_pool(conn: sqlite3.Connection) -> dict[str, int]:
    """Hand labels by where they came from (labeling page vs dashboard corrections)."""
    return {r[0]: r[1] for r in conn.execute(
        "SELECT source, COUNT(*) FROM labels GROUP BY source ORDER BY source")}  # fmt: skip


def teacher_key(conn: sqlite3.Connection, cfg: Config, spec: str) -> tuple[str, str, str]:
    """``(source, model, prompt_version)`` of the predictor used as teacher."""
    t = resolve_predictor(conn, cfg, spec)
    return (
        t.metadata["source"],
        t.metadata["model"],
        t.metadata["prompt_version"].replace("n/a", ""),
    )


def build_training_data(
    conn: sqlite3.Connection, cfg: Config, mode: str, teacher_spec: str = "llm"
) -> DatasetSplits:
    """Train/val examples for ``mode`` (test-split threads are always excluded)."""
    teacher = teacher_key(conn, cfg, teacher_spec) if mode == "distilled" else None
    return build_splits(conn, cfg, mode, teacher)


def train_and_store(
    conn: sqlite3.Connection,
    cfg: Config,
    splits: DatasetSplits,
    name: str,
    mode: str,
    log: Callable[[str], None] = print,
) -> tuple[TrainResult, Path]:
    """Train a classifier, save it under models/<name>, and store its predictions."""
    if len(splits.train) < MIN_TRAIN:
        raise ValueError(f"Only {len(splits.train)} training examples (need ≥ {MIN_TRAIN}). "
                         "Label more emails, or use distilled mode.")  # fmt: skip
    out_dir = registry.models_dir(cfg) / name
    result = train_classifier(splits, list(cfg.categories), cfg.classifier, out_dir, name, mode,
                              log=log)  # fmt: skip
    clf = TrainedClassifier(out_dir, cfg.classifier.device)
    n = classify_all(conn, cfg, clf)
    log(f"Stored classifier predictions for {n} emails (model {name}).")
    return result, out_dir


def _val_gate(
    conn: sqlite3.Connection,
    cfg: Config,
    new_name: str,
    current_name: str,
    val: DatasetSplits,
    n_test: int,
) -> GateDecision:
    """Provisional decision on the validation emails, used until there are enough test labels.

    Fair to both models: splits come from thread hashes, so neither trained on val threads.
    """
    old_pred = stored_predictor(conn, "classifier", current_name).predictions
    new_pred = stored_predictor(conn, "classifier", new_name).predictions
    examples = [e for e in val.val if e.email_id in old_pred and e.email_id in new_pred]
    prefix = (
        f"Only {n_test} test labels (need ≥ {cfg.retrain.min_test_labels}), so compared "
        f"provisionally on {len(examples)} validation emails ({val.val_source} labels): "
    )
    if not examples:
        return GateDecision(False, prefix + f"none available, so {current_name} stays current.",
                            n_test)  # fmt: skip
    labels = list(cfg.categories)
    truth = [e.label for e in examples]
    old = macro_f1(truth, [old_pred[e.email_id] for e in examples], labels)
    new = macro_f1(truth, [new_pred[e.email_id] for e in examples], labels)
    tol = cfg.retrain.tolerance
    verdict = ("not worse, so promoted." if new >= old - tol
               else f"worse, so {current_name} stays current.")  # fmt: skip
    reason = prefix + f"macro-F1 {new:.3f} vs {old:.3f} (Δ {new - old:+.3f}); {verdict}"
    return GateDecision(new >= old - tol, reason, n_test, provisional=True)


def gate(
    conn: sqlite3.Connection,
    cfg: Config,
    new_name: str,
    current_name: str | None,
    val: DatasetSplits | None = None,
) -> GateDecision:
    """Decide whether ``new_name`` replaces ``current_name`` (both stored as classifier runs).

    The test split decides once it has ``retrain.min_test_labels`` labels. Before that, if
    ``val`` is given, the validation emails decide provisionally; otherwise nothing changes.
    """
    n_test = len(labeled_split(conn, "test"))
    if current_name is None:
        return GateDecision(True, "No current model: the first trained model becomes current.",
                            n_test)  # fmt: skip
    if n_test < cfg.retrain.min_test_labels:
        if val is not None:
            return _val_gate(conn, cfg, new_name, current_name, val, n_test)
        return GateDecision(
            False,
            f"Only {n_test} test labels (need ≥ {cfg.retrain.min_test_labels}) to compare "
            f"safely, so {current_name} stays current. Label more emails, then retrain.",
            n_test,
        )
    c = compare(conn, cfg, stored_predictor(conn, "classifier", current_name),
                stored_predictor(conn, "classifier", new_name))  # fmt: skip
    diff = c.macro_f1_diff.value
    old, new = c.a.macro_f1.value, c.b.macro_f1.value
    tol = cfg.retrain.tolerance
    if diff >= -tol:
        reason = (f"Test macro-F1 {new:.3f} vs {old:.3f} (Δ {diff:+.3f}, tolerance {tol}); "
                  "not worse, so promoted.")  # fmt: skip
        return GateDecision(True, reason, n_test, c)
    reason = (f"Test macro-F1 {new:.3f} vs {old:.3f} (Δ {diff:+.3f}, tolerance {tol}); "
              f"worse, so {current_name} stays current.")  # fmt: skip
    return GateDecision(False, reason, n_test, c)


def render_retrain(
    cfg: Config,
    name: str,
    current: str | None,
    pool: dict[str, int],
    splits: DatasetSplits,
    result: TrainResult,
    decision: GateDecision,
) -> str:
    """Markdown record of one retrain run."""
    lines = [
        f"# Retrain {name}",
        "",
        f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Mode: {result.mode}; base model {result.base_model}",
        f"- Hand labels in pool: {sum(pool.values())} "
        + (f"({', '.join(f'{s} {n}' for s, n in pool.items())})" if pool else ""),
        f"- Training data: {result.n_train} train, {result.n_val} val ({result.val_source}); "
        f"data version {result.data_version}",
        f"- Best epoch {result.best_epoch}: val macro-F1 {result.best_val_macro_f1:.3f} "
        f"({result.seconds:.0f}s on {result.device})",
        f"- Previous current model: {current or 'none'}",
        f"- Test labels: {decision.n_test}",
        f"- **Decision: {'PROMOTED' if decision.promote else 'NOT promoted'}"
        f"{' (provisional, validation set)' if decision.provisional else ''}.** {decision.reason}",
        "",
        "## Training data",
        "",
        "```",
        splits.summary(),
        "```",
    ]
    if decision.comparison is not None:
        lines += ["", render_comparison(cfg, decision.comparison)]
    return "\n".join(lines) + "\n"


def retrain(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    mode: str | None = None,
    teacher_spec: str = "llm",
    name: str | None = None,
    log: Callable[[str], None] = print,
) -> tuple[str, GateDecision]:
    """Train on the current label pool, gate on the test split, and promote if not worse."""
    mode = mode or cfg.retrain.mode
    name = name or f"{mode}-{datetime.now():%Y%m%d-%H%M%S}"
    current_dir = registry.current_model(cfg)
    current = current_dir.name if current_dir else None
    pool = label_pool(conn)
    splits = build_training_data(conn, cfg, mode, teacher_spec)
    log(splits.summary())
    result, out_dir = train_and_store(conn, cfg, splits, name, mode, log)
    if current is not None and not stored_predictor(conn, "classifier", current).predictions:
        # The current model hasn't predicted on this database (e.g. it was copied in): do it now.
        classify_all(conn, cfg, TrainedClassifier(current_dir, cfg.classifier.device))
    decision = gate(conn, cfg, name, current, splits)
    if decision.promote:
        registry.set_current(cfg, name, decision.reason)
    report = render_retrain(cfg, name, current, pool, splits, result, decision)
    (out_dir / "retrain.md").write_text(report, encoding="utf-8")
    log(decision.reason)
    return name, decision


def regate(
    conn: sqlite3.Connection, cfg: Config, name: str, teacher_spec: str = "llm"
) -> GateDecision:
    """Re-run the promotion decision for an already trained model (e.g. after labeling)."""
    current_dir = registry.current_model(cfg)
    current = current_dir.name if current_dir else None
    if current == name:
        return GateDecision(False, f"{name} is already current.", len(labeled_split(conn, "test")))
    mode = registry.model_metadata(cfg, name).get("mode", cfg.retrain.mode)
    splits = build_training_data(conn, cfg, mode, teacher_spec)
    decision = gate(conn, cfg, name, current, splits)
    if decision.promote:
        registry.set_current(cfg, name, decision.reason)
    return decision
