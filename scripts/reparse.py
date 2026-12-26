"""Re-run the parser over all stored raw messages, without contacting Gmail.

Usage:
    uv run scripts/reparse.py

Use this after changing ``parsing.py`` (and bumping ``PARSER_VERSION``).
"""

from __future__ import annotations

import sys

from inbox_triage import db
from inbox_triage.config import load_config
from inbox_triage.parsing import PARSER_VERSION
from inbox_triage.pipeline import reparse_all


def main() -> int:
    """Re-parse everything and print a summary."""
    cfg = load_config()
    with db.connect(cfg.resolve(cfg.paths.db_path)) as conn:
        stats = reparse_all(conn)
    print(
        f"Re-parsed {stats.stored} messages with parser v{PARSER_VERSION} in {stats.seconds:.1f}s "
        f"({stats.empty_bodies} empty bodies, {stats.parse_errors} parse errors)"
    )
    return 1 if stats.parse_errors else 0


if __name__ == "__main__":
    sys.exit(main())
