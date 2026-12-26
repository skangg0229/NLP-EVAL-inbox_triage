"""Everyday use: fetch new mail from Gmail and triage it in one step.

    uv run scripts/sync.py              # fetch up to gmail.fetch_limit recent messages, triage new
    uv run scripts/sync.py --no-fetch   # only triage emails that aren't triaged yet
    uv run scripts/sync.py --llm-only   # skip the classifier even if one is trained

Triage uses the hybrid pipeline (fast classifier + LLM where needed) when a classifier has been
trained, otherwise the LLM alone. The web app's Sync button does the same.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys

from inbox_triage import db, gmail_client, profiles
from inbox_triage.config import load_config
from inbox_triage.sync import run_sync


def main() -> int:
    """Fetch, then triage."""
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Fetch new mail and triage it.")
    parser.add_argument("--limit", type=int, default=cfg.gmail.fetch_limit)
    parser.add_argument("--llm-only", action="store_true", help="don't use the classifier")
    parser.add_argument("--no-fetch", action="store_true", help="skip fetching from Gmail")
    parser.add_argument(
        "--account",
        metavar="EMAIL",
        help="sync another account's profile (sign it in once in the web app)",
    )
    args = parser.parse_args()
    if args.account:
        known = {a.lower(): a for a in profiles.known_accounts(cfg)}
        if args.account.lower() not in known:
            parser.error(f"no profile for {args.account}; known: {', '.join(known.values())}")
        cfg = profiles.config_for(cfg, known[args.account.lower()])
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("googleapiclient.http").setLevel(logging.ERROR)

    def progress(msg: str) -> None:
        # "Triaging 7/40…" style messages: print every 10th and the last; print the rest.
        m = re.search(r"(\d+)/(\d+)", msg)
        if m is None or int(m[1]) % 10 == 0 or m[1] == m[2]:
            print(f"  {msg}", flush=True)

    with db.connect(cfg.resolve(cfg.paths.db_path)) as conn:
        try:
            result = run_sync(conn, cfg, limit=args.limit, fetch=not args.no_fetch,
                              llm_only=args.llm_only, progress=progress,
                              interactive=not args.account)  # fmt: skip
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            return 1
        except gmail_client.NotSignedIn:
            print(f"{args.account} is signed out: sign in again in the web app.", file=sys.stderr)
            return 1
    print(f"Triaged {result.triaged} emails with {result.predictor} in {result.seconds:.0f}s."
          if result.triaged else "Nothing new to triage.")  # fmt: skip
    print("Open the app: uv run scripts/serve.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
