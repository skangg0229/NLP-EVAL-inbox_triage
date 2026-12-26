"""Everyday command: fetch new mail, then triage it.

Usage:
    uv run scripts/sync.py              # fetch the most recent messages, triage what's new
    uv run scripts/sync.py --limit 50
    uv run scripts/sync.py --llm-only   # skip the classifier even if one is trained
    uv run scripts/sync.py --no-fetch   # only triage emails already in the database

Triage uses the hybrid pipeline (fast classifier + LLM where needed) when a classifier has been
trained, and the LLM alone otherwise. Then open the dashboard:
`uv run streamlit run src/inbox_triage/ui/app.py`.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from inbox_triage import db, gmail_client
from inbox_triage.classifier import registry
from inbox_triage.config import load_config
from inbox_triage.llm import Triager
from inbox_triage.pipeline import classify_pending, fetch_and_store


def main() -> int:
    """Fetch, then triage."""
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Fetch new mail and triage it.")
    parser.add_argument("--limit", type=int, default=cfg.gmail.fetch_limit)
    parser.add_argument("--llm-only", action="store_true", help="don't use the classifier")
    parser.add_argument("--no-fetch", action="store_true", help="skip fetching from Gmail")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("googleapiclient.http").setLevel(logging.ERROR)

    with db.connect(cfg.resolve(cfg.paths.db_path)) as conn:
        if not args.no_fetch:
            try:
                service = gmail_client.build_service(cfg)
            except FileNotFoundError as exc:
                print(exc, file=sys.stderr)
                return 1
            print(f"Fetching up to {args.limit} recent messages…", flush=True)
            stats = fetch_and_store(service, conn, cfg.gmail.query, args.limit)
            print(
                f"  {stats.new} new, {stats.updated} updated, "
                f"{stats.skipped_threads} threads already stored ({stats.seconds:.0f}s)"
            )

        triager = Triager(cfg)
        model_dir = None if args.llm_only else registry.current_model(cfg)
        start = time.perf_counter()

        def progress(i: int, total: int, p: db.Prediction) -> None:
            if i % 10 == 0 or i == total:
                print(f"  triaged {i}/{total}", flush=True)

        if model_dir is None:
            print(f"Triaging with the LLM ({cfg.llm.model})…", flush=True)
            n = classify_pending(conn, cfg, triager, on_result=progress)
        else:
            from inbox_triage.classifier.predict import TrainedClassifier
            from inbox_triage.hybrid import hybrid_pending

            print(f"Triaging with classifier {model_dir.name} + {cfg.llm.model}…", flush=True)
            clf = TrainedClassifier(model_dir, cfg.classifier.device)
            n = hybrid_pending(conn, cfg, clf, triager, on_result=progress)
        elapsed = time.perf_counter() - start
        print(f"Triaged {n} emails in {elapsed:.0f}s." if n else "Nothing new to triage.")
    print("Open the dashboard: uv run streamlit run src/inbox_triage/ui/app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
