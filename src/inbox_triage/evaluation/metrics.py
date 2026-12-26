"""Classification metrics, bootstrap confidence intervals and paired significance tests.

Implemented with numpy only, so every formula is visible and tested against hand-computed
examples (see ``tests/test_metrics.py``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassScores:
    """Per-class precision, recall, F1 and support (number of true examples)."""

    precision: float
    recall: float
    f1: float
    support: int


def confusion_matrix(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> np.ndarray:
    """``m[i, j]`` = how many emails have true label ``labels[i]`` and prediction ``labels[j]``."""
    index = {label: i for i, label in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        m[index[t], index[p]] += 1
    return m


def per_class_scores(cm: np.ndarray, labels: Sequence[str]) -> dict[str, ClassScores]:
    """Precision, recall and F1 per class from a confusion matrix (0 when undefined)."""
    scores = {}
    for i, label in enumerate(labels):
        tp = cm[i, i]
        predicted = cm[:, i].sum()
        actual = cm[i, :].sum()
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores[label] = ClassScores(float(precision), float(recall), float(f1), int(actual))
    return scores


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Fraction of exact matches."""
    if not y_true:
        return 0.0
    return sum(t == p for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    """Unweighted mean F1 over the classes that appear in ``y_true``.

    Classes absent from the evaluated set are skipped (their F1 is undefined), so a resample
    that happens to miss a rare class isn't scored as 0 for it.
    """
    cm = confusion_matrix(y_true, y_pred, labels)
    scores = per_class_scores(cm, labels)
    present = [s.f1 for s in scores.values() if s.support > 0]
    return float(np.mean(present)) if present else 0.0


@dataclass(frozen=True)
class CostWeights:
    """How much each kind of mistake costs (see ``config.yaml`` → ``eval``)."""

    important: frozenset[str]
    miss_cost: float  # an important email predicted as something else
    false_alarm_cost: float  # an unimportant email predicted as important
    other_error_cost: float  # any other mistake

    def cost(self, true: str, pred: str) -> float:
        """Cost of predicting ``pred`` when the truth is ``true``."""
        if true == pred:
            return 0.0
        if true in self.important:
            return self.miss_cost
        if pred in self.important:
            return self.false_alarm_cost
        return self.other_error_cost


def cost_weighted_error(
    y_true: Sequence[str], y_pred: Sequence[str], weights: CostWeights
) -> float:
    """Mean cost per email (0 is perfect). Missing important mail costs more than false alarms."""
    if not y_true:
        return 0.0
    return sum(weights.cost(t, p) for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


@dataclass(frozen=True)
class Interval:
    """A point estimate with a percentile bootstrap confidence interval."""

    value: float
    low: float
    high: float

    def format(self, pct: bool = True) -> str:
        """E.g. ``81.3% [74.0, 87.3]``."""
        if pct:
            return f"{100 * self.value:.1f}% [{100 * self.low:.1f}, {100 * self.high:.1f}]"
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"


Metric = Callable[[Sequence[str], Sequence[str]], float]


def bootstrap_ci(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    metric: Metric,
    n_samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap: resample emails with replacement and recompute the metric."""
    n = len(y_true)
    value = metric(y_true, y_pred)
    if n == 0:
        return Interval(value, value, value)
    rng = np.random.default_rng(seed)
    t = np.asarray(y_true, dtype=object)
    p = np.asarray(y_pred, dtype=object)
    stats = np.empty(n_samples)
    for b in range(n_samples):
        idx = rng.integers(0, n, n)
        stats[b] = metric(list(t[idx]), list(p[idx]))
    alpha = (1 - confidence) / 2
    low, high = np.quantile(stats, [alpha, 1 - alpha])
    return Interval(value, float(low), float(high))


@dataclass(frozen=True)
class McNemarResult:
    """Exact McNemar test on paired correct/incorrect outcomes."""

    a_only_correct: int  # A right, B wrong
    b_only_correct: int  # B right, A wrong
    p_value: float


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> McNemarResult:
    """Two-sided exact McNemar test: are A's and B's error rates different on the same emails?

    Only discordant pairs matter. Under the null hypothesis each discordant pair is equally
    likely to favor A or B, so the count favoring A is Binomial(n_discordant, 0.5).
    """
    b = sum(a and not bb for a, bb in zip(correct_a, correct_b, strict=True))
    c = sum(bb and not a for a, bb in zip(correct_a, correct_b, strict=True))
    n = b + c
    if n == 0:
        return McNemarResult(b, c, 1.0)
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return McNemarResult(b, c, min(1.0, 2 * tail))


def paired_bootstrap_diff(
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    metric: Metric,
    n_samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[Interval, float]:
    """CI for ``metric(B) - metric(A)`` resampling the same emails for both, plus the fraction
    of resamples where B is not better (a one-sided bootstrap p-value for "B beats A")."""
    n = len(y_true)
    diff = metric(y_true, pred_b) - metric(y_true, pred_a)
    if n == 0:
        return Interval(diff, diff, diff), 1.0
    rng = np.random.default_rng(seed)
    t = np.asarray(y_true, dtype=object)
    a = np.asarray(pred_a, dtype=object)
    b = np.asarray(pred_b, dtype=object)
    diffs = np.empty(n_samples)
    for i in range(n_samples):
        idx = rng.integers(0, n, n)
        tt = list(t[idx])
        diffs[i] = metric(tt, list(b[idx])) - metric(tt, list(a[idx]))
    alpha = (1 - confidence) / 2
    low, high = np.quantile(diffs, [alpha, 1 - alpha])
    return Interval(diff, float(low), float(high)), float(np.mean(diffs <= 0))


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Agreement between two labelings corrected for chance (1 = perfect, 0 = chance level)."""
    n = len(labels_a)
    if n == 0:
        return 0.0
    observed = accuracy(labels_a, labels_b)
    cats = sorted(set(labels_a) | set(labels_b))
    expected = sum((list(labels_a).count(c) / n) * (list(labels_b).count(c) / n) for c in cats)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
