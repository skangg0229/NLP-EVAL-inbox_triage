"""Phase 6: run the hybrid pipeline (classifier category + LLM only where needed).

Usage:
    uv run scripts/hybrid.py                 # all emails not yet processed by this combination
    uv run scripts/hybrid.py --limit 20
    uv run scripts/hybrid.py --no-reuse      # call the LLM even if a stored answer exists
    uv run scripts/hybrid.py --stats

Uses the current classifier (see `uv run scripts/retrain.py --status`).
"""

from __future__ import annotations

import argparse
import logging
import sys

from inbox_triage import db
from inbox_triage.classifier import registry
from inbox_triage.classifier.predict import TrainedClassifier
from inbox_triage.config import load_config
from inbox_triage.hybrid import hybrid_model_name, hybrid_pending, route_counts
from inbox_triage.llm import Triager
from inbox_triage.parsing import preview
from inbox_triage.pipeline import summarize_predictions


def main() -> int:
    """Run the hybrid pipeline and print speed / routing stats."""
    parser = argparse.ArgumentParser(description="Hybrid classifier + LLM triage.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-reuse", action="store_true", help="don't reuse stored LLM answers")
    parser.add_argument("--stats", action="store_true", help="only print stats")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()

    model_dir = registry.current_model(cfg)
    if model_dir is None:
        print("No trained classifier yet. Run `uv run scripts/retrain.py` first.", file=sys.stderr)
        return 1
    triager = Triager(cfg)
    name = hybrid_model_name(model_dir.name, cfg)
    print(f"Hybrid {name}, prompt {triager.prompt_id}")

    with db.connect(cfg.resolve(cfg.paths.db_path)) as conn:
        if not args.stats:
            clf = TrainedClassifier(model_dir, cfg.classifier.device)

            def report(i: int, total: int, p: db.Prediction) -> None:
                subject = conn.execute("SELECT subject FROM emails WHERE id = ?", (p.email_id,))
                route = p.extra.get("route", "")
                reused = " (reused)" if p.extra.get("llm_reused") else ""
                print(f"[{i:3d}/{total}] {(p.latency_ms or 0) / 1000:5.2f}s  {route:11} "
                      f"{p.category:13} {preview(subject.fetchone()[0], 45)}{reused}",
                      flush=True)  # fmt: skip

            n = hybrid_pending(conn, cfg, clf, triager, limit=args.limit,
                               reuse_llm=not args.no_reuse, on_result=report)  # fmt: skip
            print(f"\nProcessed {n} emails.\n" if n else "Nothing to do: all emails processed.\n")
        routes = route_counts(conn, name, triager.prompt_id)
        total = sum(routes.values()) or 1
        print("Routes:                 " + ", ".join(
            f"{r} {k} ({100 * k / total:.0f}%)" for r, k in routes.items()))  # fmt: skip
        print(summarize_predictions(conn, "hybrid", name, triager.prompt_id).format())
        print("\nCompare quality with: uv run evals/run_eval.py --compare llm hybrid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
