"""Evaluate predictors against your hand labels and write Markdown reports.

Usage:
    uv run evals/run_eval.py                                  # latest LLM run on the test set
    uv run evals/run_eval.py -p llm -p baseline:gmail_tab     # several predictors
    uv run evals/run_eval.py -p "llm:qwen3:8b@v1-b352e52b"    # a specific stored run
    uv run evals/run_eval.py --compare baseline:gmail_tab llm # paired comparison (B − A)
    uv run evals/run_eval.py --split val                      # use val for prompt development
    uv run evals/run_eval.py --list                           # stored runs you can evaluate

Reports go to evals/reports/ (gitignored: they quote email subjects).
"""

from __future__ import annotations

import argparse
import sys

from inbox_triage import db
from inbox_triage.config import load_config
from inbox_triage.evaluation.harness import compare, evaluate, resolve_predictor
from inbox_triage.evaluation.report import render_comparison, render_eval, save_report
from inbox_triage.labels import list_predictors


def main() -> int:
    """Parse arguments, evaluate, and write reports."""
    parser = argparse.ArgumentParser(description="Evaluate predictors on hand labels.")
    parser.add_argument("-p", "--predictor", action="append", default=[], help="predictor spec")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired comparison")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--list", action="store_true", help="list stored predictor runs")
    args = parser.parse_args()
    cfg = load_config()

    with db.connect(cfg.resolve(cfg.paths.db_path)) as conn:
        if args.list:
            for p in list_predictors(conn):
                spec = f"{p['source']}:{p['model_name']}"
                spec += f"@{p['prompt_version']}" if p["prompt_version"] else ""
                print(f"{spec:50} {p['n']:5d} emails  last run {p['last_run']}")
            print("baseline:gmail_tab\nbaseline:majority")
            return 0

        n_labels = conn.execute(
            "SELECT COUNT(*) FROM labels WHERE split = ?", (args.split,)
        ).fetchone()[0]
        if n_labels == 0:
            print(
                f"No labeled emails in the {args.split} split yet. Label some in the app "
                "(uv run streamlit run src/inbox_triage/ui/app.py → Labeling).",
                file=sys.stderr,
            )
            return 1

        try:
            if args.compare:
                a, b = (resolve_predictor(conn, cfg, s) for s in args.compare)
                result = compare(conn, cfg, a, b, args.split)
                path = save_report(
                    cfg, render_comparison(cfg, result), f"compare {a.name} vs {b.name}"
                )
                print(f"A = {a.name}\nB = {b.name}")
                diff, p_value = result.accuracy_diff.format(), result.mcnemar.p_value
                print(f"Accuracy B−A {diff}, McNemar p = {p_value:.3f}")
                print(f"Report: {path}")
                return 0

            for spec in args.predictor or ["llm"]:
                predictor = resolve_predictor(conn, cfg, spec)
                result = evaluate(conn, cfg, predictor, args.split)
                path = save_report(cfg, render_eval(conn, cfg, result), predictor.name)
                n = len(result.email_ids)
                acc, f1 = result.accuracy.format(), result.macro_f1.format()
                print(f"{predictor.name}: accuracy {acc}, macro-F1 {f1} on {n} emails")
                print(f"  report: {path}")
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
