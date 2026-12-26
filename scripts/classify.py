"""Run every unprocessed email through the local LLM and store validated predictions.

Usage:
    uv run scripts/classify.py              # all emails not yet processed by this model + prompt
    uv run scripts/classify.py --limit 10
    uv run scripts/classify.py --stats      # just print stats for the current model + prompt

"Unprocessed" is per model and prompt: changing llm.model or the prompt re-processes everything,
while re-running after an interruption resumes where it stopped.
"""

from __future__ import annotations

import argparse
import logging
import sys

from inbox_triage import db
from inbox_triage.config import load_config
from inbox_triage.llm import Triager
from inbox_triage.parsing import preview
from inbox_triage.pipeline import classify_pending, summarize_predictions


def main() -> int:
    """Classify pending emails and print a summary."""
    parser = argparse.ArgumentParser(description="Classify emails with the local LLM.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--stats", action="store_true", help="only print stats")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config()
    triager = Triager(cfg)
    print(f"Model {cfg.llm.model}, prompt {triager.prompt_id}")

    with db.connect(cfg.resolve(cfg.paths.db_path)) as conn:
        if not args.stats:

            def report(i: int, total: int, p: db.Prediction) -> None:
                subject = conn.execute("SELECT subject FROM emails WHERE id = ?", (p.email_id,))
                flag = "" if p.valid else "  INVALID→fallback"
                retry = f", {p.attempts} attempts" if p.attempts > 1 else ""
                print(
                    f"[{i:3d}/{total}] {(p.latency_ms or 0) / 1000:5.1f}s  {p.category:13} "
                    f"{preview(subject.fetchone()[0], 50)}{retry}{flag}",
                    flush=True,
                )

            n = classify_pending(conn, cfg, triager, limit=args.limit, on_result=report)
            print(f"\nProcessed {n} emails.\n" if n else "Nothing to do: all emails processed.\n")
        print(summarize_predictions(conn, "llm", cfg.llm.model, triager.prompt_id).format())
    return 0


if __name__ == "__main__":
    sys.exit(main())
