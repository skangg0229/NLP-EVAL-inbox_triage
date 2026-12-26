"""Fetch recent Gmail messages (plus their threads), clean them, and store them in SQLite.

Usage:
    uv run scripts/fetch.py               # uses gmail.fetch_limit and gmail.query from config.yaml
    uv run scripts/fetch.py --limit 50

The first run opens a browser to sign in to Google (read-only access). Re-running is safe:
existing messages are updated, never duplicated.
"""

from __future__ import annotations

import argparse
import logging
import sys

from inbox_triage import db, gmail_client
from inbox_triage.config import load_config
from inbox_triage.pipeline import fetch_and_store


def main() -> int:
    """Run one fetch and print a summary."""
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=cfg.gmail.fetch_limit)
    parser.add_argument("--query", default=cfg.gmail.query, help="Gmail search query")
    parser.add_argument(
        "--refresh", action="store_true", help="re-fetch threads already stored (updates labels)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Our own client logs rate-limit waits; the library's per-retry warnings are just noise.
    logging.getLogger("googleapiclient.http").setLevel(logging.ERROR)

    try:
        service = gmail_client.build_service(cfg)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    def progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  threads {done}/{total}", flush=True)

    db_path = cfg.resolve(cfg.paths.db_path)
    print(f"Fetching {args.limit} most recent messages matching {args.query!r}…")
    with db.connect(db_path) as conn:
        stats = fetch_and_store(
            service, conn, args.query, args.limit, on_progress=progress, refresh=args.refresh
        )
        total = db.count_emails(conn)

    print(
        f"\nDone in {stats.seconds:.1f}s\n"
        f"  matched query:     {stats.listed} messages in {stats.threads} threads\n"
        f"  skipped threads:   {stats.skipped_threads} (already stored; --refresh to re-fetch)\n"
        f"  stored:            {stats.stored} messages incl. full threads "
        f"({stats.new} new, {stats.updated} updated)\n"
        f"  empty bodies:      {stats.empty_bodies}\n"
        f"  parse errors:      {stats.parse_errors}\n"
        f"  missing threads:   {stats.missing_threads}\n"
        f"  database total:    {total} messages in {cfg.paths.db_path}"
    )
    return 1 if stats.parse_errors else 0


if __name__ == "__main__":
    sys.exit(main())
