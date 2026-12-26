"""Markdown eval reports: one predictor, or a paired comparison of two.

Reports record everything needed to reproduce a result: predictor, model, prompt version,
data version (hash of the labels used), git commit and parser version. Reports list
misclassified emails (subject + model reason), so ``evals/reports/`` is gitignored.
"""

from __future__ import annotations

import re
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path

from inbox_triage.config import PROJECT_ROOT, Config
from inbox_triage.evaluation.harness import Comparison, EvalResult
from inbox_triage.parsing import PARSER_VERSION, preview

SMALL_CLASS = 5  # warn when a class has fewer test examples than this


def git_commit() -> str:
    """Short hash of HEAD, with ``-dirty`` if there are uncommitted changes."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
            text=True, check=True,
        ).stdout.strip()  # fmt: skip
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def _cell(text: str) -> str:
    """Make text safe inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def _metrics_table(results: list[EvalResult]) -> list[str]:
    head = "| Metric | " + " | ".join(_cell(r.predictor.name) for r in results) + " |"
    lines = [head, "|---|" + "---|" * len(results)]
    lines.append("| Accuracy (95% CI) | " + " | ".join(r.accuracy.format() for r in results) + " |")
    lines.append("| Macro-F1 (95% CI) | " + " | ".join(r.macro_f1.format() for r in results) + " |")
    lines.append(
        "| Cost-weighted error ↓ (95% CI) | "
        + " | ".join(r.cost.format(pct=False) for r in results)
        + " |"
    )

    def latency(r: EvalResult) -> str:
        if r.latency_mean_ms is None:
            return "n/a"
        return (
            f"{r.latency_mean_ms / 1000:.2f}s mean, {(r.latency_median_ms or 0) / 1000:.2f}s median"
        )

    lines.append("| Latency per email | " + " | ".join(latency(r) for r in results) + " |")
    covered = [f"{len(r.email_ids)} of {r.n_labeled} ({100 * r.coverage:.0f}%)" for r in results]
    lines.append("| Emails evaluated | " + " | ".join(covered) + " |")
    return lines


def _per_class_table(r: EvalResult) -> list[str]:
    lines = ["| Category | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for label in r.labels:
        s = r.per_class[label]
        if s.support == 0 and not r.confusion[:, r.labels.index(label)].any():
            continue
        lines.append(f"| {label} | {s.precision:.2f} | {s.recall:.2f} | {s.f1:.2f} | {s.support} |")
    return lines


def _confusion_table(r: EvalResult) -> list[str]:
    lines = ["| true ↓ / predicted → | " + " | ".join(r.labels) + " |",
             "|---|" + "---|" * len(r.labels)]  # fmt: skip
    for i, label in enumerate(r.labels):
        lines.append(f"| **{label}** | " + " | ".join(str(v) for v in r.confusion[i]) + " |")
    return lines


def _warnings(cfg: Config, r: EvalResult) -> list[str]:
    notes = []
    if r.n_labeled < cfg.eval.min_test_size and r.split == "test":
        notes.append(
            f"Only {r.n_labeled} labeled {r.split} emails (plan minimum: "
            f"{cfg.eval.min_test_size}). Confidence intervals are wide."
        )
    if r.coverage < 1:
        notes.append(
            f"The predictor has no prediction for {r.n_labeled - len(r.email_ids)} labeled "
            "emails; metrics use only the emails it covered."
        )
    small = [lbl for lbl in r.labels if 0 < r.per_class[lbl].support < SMALL_CLASS]
    if small:
        notes.append(
            f"Fewer than {SMALL_CLASS} examples for: {', '.join(small)}. Their per-class "
            "scores are unreliable."
        )
    return notes


def _errors_section(conn: sqlite3.Connection, r: EvalResult, limit: int) -> list[str]:
    errors = r.errors()
    if not errors:
        return ["No misclassifications."]
    lines = [
        f"{len(errors)} misclassified; showing {min(limit, len(errors))}.",
        "",
        "| True | Predicted | Sender | Subject | Model's reason |",
        "|---|---|---|---|---|",
    ]
    for email_id, true, pred in errors[:limit]:
        row = conn.execute(
            "SELECT sender, subject FROM emails WHERE id = ?", (email_id,)
        ).fetchone()
        sender = preview(row["sender"], 40) if row else "?"
        subject = preview(row["subject"], 70) if row else "?"
        reason = preview(r.predictor.reasons.get(email_id, ""), 120)
        lines.append(f"| {true} | {pred} | {_cell(sender)} | {_cell(subject)} | {_cell(reason)} |")
    return lines


def _header(title: str, results: list[EvalResult]) -> list[str]:
    r = results[0]
    lines = [
        f"# {title}",
        "",
        f"- **Date:** {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}",
        f"- **Split:** {r.split} · **data version:** `{r.data_version}` ({r.n_labeled} labeled)",
        f"- **Code:** git `{git_commit()}` · parser v{PARSER_VERSION}",
    ]
    for res in results:
        meta = ", ".join(f"{k}={v}" for k, v in res.predictor.metadata.items())
        lines.append(f"- **{_cell(res.predictor.name)}:** {meta or 'n/a'}")
    gold = sorted({(lbl, r.y_true.count(lbl)) for lbl in set(r.y_true)}, key=lambda x: -x[1])
    lines.append("- **Label distribution:** " + ", ".join(f"{lbl} {n}" for lbl, n in gold))
    return lines


def render_eval(conn: sqlite3.Connection, cfg: Config, r: EvalResult) -> str:
    """Full Markdown report for one predictor."""
    lines = _header(f"Eval: {r.predictor.name}", [r])
    notes = _warnings(cfg, r)
    if notes:
        lines += ["", "> **Caveats**"] + [f"> - {n}" for n in notes]
    lines += ["", "## Headline metrics", "", *_metrics_table([r])]
    w = cfg.eval
    lines += [
        "",
        f"Cost weights: missing {', '.join(w.important_categories)} = {w.miss_cost}, "
        f"false alarm = {w.false_alarm_cost}, other error = {w.other_error_cost}. "
        f"CIs: percentile bootstrap, {w.bootstrap_samples} resamples.",
        "",
        "## Per-class scores",
        "",
        *_per_class_table(r),
        "",
        "## Confusion matrix",
        "",
        *_confusion_table(r),
        "",
        "## Misclassified examples",
        "",
        *_errors_section(conn, r, cfg.eval.n_error_examples),
        "",
    ]
    return "\n".join(lines)


def render_comparison(cfg: Config, c: Comparison) -> str:
    """Markdown report for a paired comparison (B − A)."""
    a, b = c.a.predictor.name, c.b.predictor.name
    lines = _header(f"Comparison: {a} vs {b}", [c.a, c.b])
    lines += [
        "",
        f"Both predictors scored on the same {c.n} labeled emails.",
        "",
        "## Metrics",
        "",
        *_metrics_table([c.a, c.b]),
        "",
        "## Is the difference real?",
        "",
        f"- **Accuracy, B − A:** {c.accuracy_diff.format()} "
        f"(paired bootstrap; P(B not better) = {c.p_b_not_better_acc:.3f})",
        f"- **Macro-F1, B − A:** {c.macro_f1_diff.format()} "
        f"(P(B not better) = {c.p_b_not_better_f1:.3f})",
        f"- **McNemar exact test:** A right & B wrong on {c.mcnemar.a_only_correct} emails, "
        f"B right & A wrong on {c.mcnemar.b_only_correct}; p = {c.mcnemar.p_value:.3f}",
        "",
        f"A = {_cell(a)}, B = {_cell(b)}. A confidence interval that excludes 0, or p < 0.05, "
        "suggests a real difference rather than noise from a small test set.",
        "",
    ]
    return "\n".join(lines)


def save_report(cfg: Config, markdown: str, name: str) -> Path:
    """Write a timestamped report into ``evals/reports/`` and return its path."""
    reports = cfg.resolve(cfg.paths.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / f"{datetime.now():%Y%m%d-%H%M%S}_{_slug(name)}.md"
    path.write_text(markdown, encoding="utf-8")
    return path
