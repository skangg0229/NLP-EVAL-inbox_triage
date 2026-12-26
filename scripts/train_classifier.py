"""Train the encoder classifier (Phase 5), store its predictions, and evaluate it.

Usage:
    uv run scripts/train_classifier.py --mode supervised            # hand labels only (5a)
    uv run scripts/train_classifier.py --mode distilled             # + LLM teacher labels (5b)
    uv run scripts/train_classifier.py --mode distilled --teacher "llm:qwen3:8b@v1-b352e52b"
    uv run scripts/train_classifier.py --mode distilled --name my-model --dry-run

The model is saved to models/<name>/ with metadata.json (data version, epochs, val scores).
Predictions for every email are stored with source "classifier", so the dashboard and
evals/run_eval.py can use them. If test labels exist, an eval report is written too.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime

from inbox_triage import db
from inbox_triage.config import load_config
from inbox_triage.evaluation.harness import evaluate, resolve_predictor, stored_predictor
from inbox_triage.evaluation.report import render_eval, save_report
from inbox_triage.retrain import MIN_TRAIN, build_training_data, train_and_store


def main() -> int:
    """Build data, train, predict, evaluate."""
    parser = argparse.ArgumentParser(description="Train the email category classifier.")
    parser.add_argument("--mode", choices=["supervised", "distilled"], required=True)
    parser.add_argument("--teacher", default="llm", help="predictor spec for teacher labels")
    parser.add_argument("--name", help="model name (default: <mode>-<timestamp>)")
    parser.add_argument("--dry-run", action="store_true", help="only show the training data")
    args = parser.parse_args()
    cfg = load_config()
    name = args.name or f"{args.mode}-{datetime.now():%Y%m%d-%H%M}"

    with db.connect(cfg.resolve(cfg.paths.db_path)) as conn:
        if args.mode == "distilled":
            print(f"Teacher: {resolve_predictor(conn, cfg, args.teacher).name}")
        splits = build_training_data(conn, cfg, args.mode, args.teacher)
        print(splits.summary())
        if args.dry_run:
            return 0
        if len(splits.train) < MIN_TRAIN:
            print(f"\nOnly {len(splits.train)} training examples (need ≥ {MIN_TRAIN}). "
                  "Label more emails, or use --mode distilled.", file=sys.stderr)  # fmt: skip
            return 1

        print(f"\nTraining {cfg.classifier.base_model} → models/{name}")
        result, out_dir = train_and_store(conn, cfg, splits, name, args.mode)
        print(f"Best epoch {result.best_epoch}: val macro-F1 {result.best_val_macro_f1:.3f} "
              f"({result.seconds:.0f}s on {result.device})")  # fmt: skip

        n_test = conn.execute("SELECT COUNT(*) FROM labels WHERE split = 'test'").fetchone()[0]
        if n_test:
            evaluation = evaluate(conn, cfg, stored_predictor(conn, "classifier", name))
            report = render_eval(conn, cfg, evaluation)
            (out_dir / "eval.md").write_text(report, encoding="utf-8")
            path = save_report(cfg, report, f"classifier {name}")
            print(f"Test accuracy {evaluation.accuracy.format()}, "
                  f"macro-F1 {evaluation.macro_f1.format()} → {path}")  # fmt: skip
        else:
            print("No test labels yet, so no eval report. Label emails, then run "
                  f"`uv run evals/run_eval.py -p classifier:{name}`.")  # fmt: skip
        print(
            "This model is not promoted automatically; `uv run scripts/retrain.py` trains and "
            "promotes only if the test set says it's not worse."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
