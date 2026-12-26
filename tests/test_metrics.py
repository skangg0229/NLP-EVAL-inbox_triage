"""Eval metrics checked against hand-computed values."""

import pytest

from inbox_triage.evaluation.metrics import (
    CostWeights,
    accuracy,
    bootstrap_ci,
    cohens_kappa,
    confusion_matrix,
    cost_weighted_error,
    macro_f1,
    mcnemar_exact,
    paired_bootstrap_diff,
    per_class_scores,
)

LABELS = ["a", "b", "c"]
Y_TRUE = ["a", "a", "a", "b", "b", "c"]
Y_PRED = ["a", "a", "b", "b", "c", "c"]


def test_confusion_matrix() -> None:
    cm = confusion_matrix(Y_TRUE, Y_PRED, LABELS)
    assert cm.tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]


def test_per_class_scores() -> None:
    scores = per_class_scores(confusion_matrix(Y_TRUE, Y_PRED, LABELS), LABELS)
    assert scores["a"].precision == 1.0
    assert scores["a"].recall == pytest.approx(2 / 3)
    assert scores["a"].f1 == pytest.approx(0.8)
    assert scores["b"].f1 == pytest.approx(0.5)
    assert scores["c"].f1 == pytest.approx(2 / 3)
    assert [scores[x].support for x in LABELS] == [3, 2, 1]


def test_accuracy_and_macro_f1() -> None:
    assert accuracy(Y_TRUE, Y_PRED) == pytest.approx(4 / 6)
    assert macro_f1(Y_TRUE, Y_PRED, LABELS) == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)


def test_macro_f1_skips_classes_absent_from_truth() -> None:
    # "c" never appears in y_true, so it shouldn't drag the average to 0.
    assert macro_f1(["a", "b"], ["a", "b"], LABELS) == 1.0


def test_undefined_scores_are_zero() -> None:
    scores = per_class_scores(confusion_matrix(["a"], ["b"], LABELS), LABELS)
    assert scores["a"].precision == 0.0 and scores["a"].f1 == 0.0
    assert accuracy([], []) == 0.0


def test_cost_weighted_error() -> None:
    w = CostWeights(frozenset({"a"}), miss_cost=5, false_alarm_cost=1, other_error_cost=2)
    assert w.cost("a", "a") == 0
    assert w.cost("a", "b") == 5  # missed an important email
    assert w.cost("b", "a") == 1  # false alarm
    assert w.cost("b", "c") == 2  # other error
    assert cost_weighted_error(["a", "b", "b", "c"], ["b", "a", "c", "c"], w) == (5 + 1 + 2) / 4


def test_bootstrap_ci() -> None:
    perfect = bootstrap_ci(Y_TRUE, Y_TRUE, accuracy, n_samples=200)
    assert (perfect.value, perfect.low, perfect.high) == (1.0, 1.0, 1.0)
    ci = bootstrap_ci(Y_TRUE * 10, Y_PRED * 10, accuracy, n_samples=500, seed=1)
    assert ci.low < ci.value < ci.high
    assert ci == bootstrap_ci(Y_TRUE * 10, Y_PRED * 10, accuracy, n_samples=500, seed=1)
    assert "%" in ci.format() and "[" in ci.format(pct=False)


def test_bootstrap_ci_narrows_with_more_data() -> None:
    small = bootstrap_ci(Y_TRUE, Y_PRED, accuracy, n_samples=500)
    large = bootstrap_ci(Y_TRUE * 20, Y_PRED * 20, accuracy, n_samples=500)
    assert (large.high - large.low) < (small.high - small.low)


@pytest.mark.parametrize(
    ("a_only", "b_only", "expected"),
    [
        (5, 0, 2 / 32),  # 2 * P(X <= 0), X ~ Bin(5, 0.5)
        (10, 2, 2 * (1 + 12 + 66) / 4096),
        (1, 1, 1.0),
        (0, 0, 1.0),
    ],
)
def test_mcnemar_exact(a_only: int, b_only: int, expected: float) -> None:
    both = 7
    correct_a = [True] * (a_only + both) + [False] * b_only
    correct_b = [False] * a_only + [True] * both + [True] * b_only
    result = mcnemar_exact(correct_a, correct_b)
    assert (result.a_only_correct, result.b_only_correct) == (a_only, b_only)
    assert result.p_value == pytest.approx(expected)


def test_paired_bootstrap() -> None:
    same, p_same = paired_bootstrap_diff(Y_TRUE, Y_PRED, Y_PRED, accuracy, n_samples=200)
    assert same.value == 0 and p_same == 1.0
    better, p_better = paired_bootstrap_diff(
        Y_TRUE * 10, Y_PRED * 10, Y_TRUE * 10, accuracy, n_samples=500
    )
    assert better.value == pytest.approx(2 / 6)
    assert better.low > 0
    assert p_better == 0.0


def test_cohens_kappa() -> None:
    assert cohens_kappa(["x", "x", "y", "y"], ["x", "y", "y", "y"]) == pytest.approx(0.5)
    assert cohens_kappa(["x", "y"], ["x", "y"]) == 1.0
    assert cohens_kappa(["x", "x"], ["x", "x"]) == 1.0
