"""Run a predictor against hand labels and compare predictors on the same emails.

A *predictor* here is anything that produced one category per email: a stored LLM or
classifier run (from the ``predictions`` table) or a simple baseline. Evaluation only uses
emails labeled in the chosen split (``test`` by default); the test split is never used for
training, prompt tuning or few-shot examples.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import statistics
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from inbox_triage import db
from inbox_triage.config import Config
from inbox_triage.evaluation.metrics import (
    ClassScores,
    CostWeights,
    Interval,
    McNemarResult,
    accuracy,
    bootstrap_ci,
    confusion_matrix,
    cost_weighted_error,
    macro_f1,
    mcnemar_exact,
    paired_bootstrap_diff,
    per_class_scores,
)
from inbox_triage.labels import list_predictors

# Gmail's own tabs mapped onto the default categories: a free, no-ML baseline.
GMAIL_TAB_MAP = {
    "CATEGORY_PROMOTIONS": "promotions",
    "CATEGORY_SOCIAL": "social",
    "CATEGORY_FORUMS": "social",
    "CATEGORY_UPDATES": "updates",
    "CATEGORY_PERSONAL": "important",  # Gmail's Primary tab
}


@dataclass
class PredictorOutput:
    """One category per email from some predictor, plus optional latency and reasons."""

    name: str
    predictions: dict[str, str]
    latency_ms: dict[str, float] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)


# ----------------------------------------------------------------------------- labels


def labeled_split(conn: sqlite3.Connection, split: str) -> dict[str, str]:
    """``{email_id: category}`` for every labeled email in ``split``."""
    rows = conn.execute("SELECT email_id, category FROM labels WHERE split = ?", (split,))
    return {r["email_id"]: r["category"] for r in rows}


def data_version(labels: dict[str, str]) -> str:
    """Short hash of the (email, label) pairs, so reports record exactly which data was used."""
    payload = json.dumps(sorted(labels.items())).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:10]


# ------------------------------------------------------------------------- predictors


def stored_predictor(
    conn: sqlite3.Connection, source: str, model_name: str, prompt_version: str = ""
) -> PredictorOutput:
    """Predictions previously saved in the ``predictions`` table."""
    rows = db.get_predictions(conn, source, model_name, prompt_version)
    name = f"{source} · {model_name}" + (f" · prompt {prompt_version}" if prompt_version else "")
    return PredictorOutput(
        name=name,
        predictions={r["email_id"]: r["category"] for r in rows},
        latency_ms={r["email_id"]: r["latency_ms"] for r in rows if r["latency_ms"] is not None},
        reasons={r["email_id"]: r["reason"] or "" for r in rows},
        metadata={
            "source": source,
            "model": model_name,
            "prompt_version": prompt_version or "n/a",
            "invalid_outputs": str(sum(not r["valid"] for r in rows)),
        },
    )


def gmail_tab_baseline(conn: sqlite3.Connection, categories: list[str]) -> PredictorOutput:
    """Predict from Gmail's tab label alone (Promotions → promotions, Primary → important, …)."""
    missing = set(GMAIL_TAB_MAP.values()) - set(categories)
    if missing:
        raise ValueError(f"gmail_tab baseline needs categories {sorted(missing)}")
    predictions = {}
    for r in conn.execute("SELECT id, gmail_labels FROM emails"):
        labels = json.loads(r["gmail_labels"])
        tab = next((lbl for lbl in labels if lbl in GMAIL_TAB_MAP), "CATEGORY_PERSONAL")
        predictions[r["id"]] = GMAIL_TAB_MAP[tab]
    return PredictorOutput("baseline · gmail tab", predictions, metadata={"source": "baseline"})


def majority_baseline(conn: sqlite3.Connection) -> PredictorOutput:
    """Always predict the most common category among *training* labels."""
    train = labeled_split(conn, "train")
    if not train:
        raise ValueError("majority baseline needs training labels")
    top = Counter(train.values()).most_common(1)[0][0]
    ids = [r["id"] for r in conn.execute("SELECT id FROM emails")]
    return PredictorOutput(
        f"baseline · always {top}", dict.fromkeys(ids, top), metadata={"source": "baseline"}
    )


def resolve_predictor(conn: sqlite3.Connection, cfg: Config, spec: str) -> PredictorOutput:
    """Build a predictor from a spec string.

    * ``llm`` – the most recent LLM run; ``classifier`` / ``hybrid`` likewise
    * ``<source>:<model>`` or ``<source>:<model>@<prompt_version>`` – a specific stored run
      (models may contain ``:``, e.g. ``llm:qwen3:8b@v1-b352e52b``)
    * ``baseline:gmail_tab``, ``baseline:majority``
    """
    if spec == "baseline:gmail_tab":
        return gmail_tab_baseline(conn, list(cfg.categories))
    if spec == "baseline:majority":
        return majority_baseline(conn)
    if ":" not in spec:
        runs = [p for p in list_predictors(conn) if p["source"] == spec]
        if not runs:
            raise ValueError(f"No stored predictions with source {spec!r}")
        latest = runs[0]
        return stored_predictor(conn, spec, latest["model_name"], latest["prompt_version"])
    source, rest = spec.split(":", 1)
    model, _, prompt = rest.partition("@")
    output = stored_predictor(conn, source, model, prompt)
    if not output.predictions:
        raise ValueError(f"No stored predictions for {spec!r}")
    return output


# ------------------------------------------------------------------------- evaluation


@dataclass
class EvalResult:
    """Everything a report needs for one predictor on one split."""

    predictor: PredictorOutput
    split: str
    labels: list[str]  # category order for the confusion matrix
    n_labeled: int
    email_ids: list[str]  # evaluated (labeled and predicted)
    y_true: list[str]
    y_pred: list[str]
    accuracy: Interval
    macro_f1: Interval
    cost: Interval
    per_class: dict[str, ClassScores]
    confusion: np.ndarray
    latency_mean_ms: float | None
    latency_median_ms: float | None
    data_version: str

    @property
    def coverage(self) -> float:
        """Fraction of labeled emails the predictor has a prediction for."""
        return len(self.email_ids) / self.n_labeled if self.n_labeled else 0.0

    def errors(self) -> list[tuple[str, str, str]]:
        """``(email_id, true, predicted)`` for every mistake."""
        return [
            (e, t, p)
            for e, t, p in zip(self.email_ids, self.y_true, self.y_pred, strict=True)
            if t != p
        ]


def cost_weights(cfg: Config) -> CostWeights:
    """Cost weights from config."""
    e = cfg.eval
    return CostWeights(
        frozenset(e.important_categories), e.miss_cost, e.false_alarm_cost, e.other_error_cost
    )


def evaluate(
    conn: sqlite3.Connection, cfg: Config, predictor: PredictorOutput, split: str = "test"
) -> EvalResult:
    """Score ``predictor`` against the hand labels in ``split``."""
    gold = labeled_split(conn, split)
    ids = sorted(e for e in gold if e in predictor.predictions)
    y_true = [gold[e] for e in ids]
    y_pred = [predictor.predictions[e] for e in ids]
    labels = list(cfg.categories)
    extra = sorted((set(y_true) | set(y_pred)) - set(labels))
    labels += extra  # e.g. a category removed from config but still in old labels
    weights = cost_weights(cfg)
    n, seed = cfg.eval.bootstrap_samples, cfg.eval.seed
    cm = confusion_matrix(y_true, y_pred, labels)
    latencies = [predictor.latency_ms[e] for e in ids if e in predictor.latency_ms]
    return EvalResult(
        predictor=predictor,
        split=split,
        labels=labels,
        n_labeled=len(gold),
        email_ids=ids,
        y_true=y_true,
        y_pred=y_pred,
        accuracy=bootstrap_ci(y_true, y_pred, accuracy, n, seed=seed),
        macro_f1=bootstrap_ci(y_true, y_pred, lambda t, p: macro_f1(t, p, labels), n, seed=seed),
        cost=bootstrap_ci(
            y_true, y_pred, lambda t, p: cost_weighted_error(t, p, weights), n, seed=seed
        ),
        per_class=per_class_scores(cm, labels),
        confusion=cm,
        latency_mean_ms=statistics.fmean(latencies) if latencies else None,
        latency_median_ms=statistics.median(latencies) if latencies else None,
        data_version=data_version(gold),
    )


@dataclass
class Comparison:
    """A paired comparison of predictors A and B on the same labeled emails."""

    a: EvalResult
    b: EvalResult
    n: int
    mcnemar: McNemarResult
    accuracy_diff: Interval  # B − A
    macro_f1_diff: Interval  # B − A
    p_b_not_better_acc: float
    p_b_not_better_f1: float


def compare(
    conn: sqlite3.Connection,
    cfg: Config,
    a: PredictorOutput,
    b: PredictorOutput,
    split: str = "test",
) -> Comparison:
    """Compare two predictors on the emails *both* have predictions for."""
    gold = labeled_split(conn, split)
    common = {e for e in gold if e in a.predictions and e in b.predictions}
    a_only = PredictorOutput(a.name, {e: a.predictions[e] for e in common}, a.latency_ms,
                             a.reasons, a.metadata)  # fmt: skip
    b_only = PredictorOutput(b.name, {e: b.predictions[e] for e in common}, b.latency_ms,
                             b.reasons, b.metadata)  # fmt: skip
    ra, rb = evaluate(conn, cfg, a_only, split), evaluate(conn, cfg, b_only, split)
    labels = ra.labels
    n, seed = cfg.eval.bootstrap_samples, cfg.eval.seed
    acc_diff, p_acc = paired_bootstrap_diff(ra.y_true, ra.y_pred, rb.y_pred, accuracy, n, seed=seed)
    f1_diff, p_f1 = paired_bootstrap_diff(
        ra.y_true, ra.y_pred, rb.y_pred, lambda t, p: macro_f1(t, p, labels), n, seed=seed
    )
    return Comparison(
        a=ra,
        b=rb,
        n=len(common),
        mcnemar=mcnemar_exact(
            [t == p for t, p in zip(ra.y_true, ra.y_pred, strict=True)],
            [t == p for t, p in zip(rb.y_true, rb.y_pred, strict=True)],
        ),
        accuracy_diff=acc_diff,
        macro_f1_diff=f1_diff,
        p_b_not_better_acc=p_acc,
        p_b_not_better_f1=p_f1,
    )
