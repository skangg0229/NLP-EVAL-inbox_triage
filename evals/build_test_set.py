"""Check the held-out test set and freeze a snapshot of it.

Usage:
    uv run evals/build_test_set.py           # status: labels per split and category
    uv run evals/build_test_set.py --freeze  # also write data/test_set_<version>.json

Test membership is decided by a seeded hash of each thread id (``labeling.split_seed``), so the
test set is fixed by construction: labeling more emails only adds to it. ``--freeze`` records
exactly which (email, label) pairs exist now, so later reports can be tied to that version.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from inbox_triage import db
from inbox_triage.config import load_config
from inbox_triage.evaluation.harness import data_version, labeled_split
from inbox_triage.labels import label_counts

MIN_PER_CLASS = 10  # rough minimum for a usable per-class score


def main() -> int:
    """Print test-set status; optionally write a snapshot."""
    parser = argparse.ArgumentParser(description="Check and freeze the test set.")
    parser.add_argument("--freeze", action="store_true", help="write a snapshot of the test set")
    args = parser.parse_args()
    cfg = load_config()

    with db.connect(cfg.resolve(cfg.paths.db_path)) as conn:
        counts = label_counts(conn)
        test = labeled_split(conn, "test")

    categories = list(cfg.categories)
    print(f"{'category':14}" + "".join(f"{s:>8}" for s in ("train", "val", "test")))
    for c in categories:
        print(f"{c:14}" + "".join(f"{counts[s][c]:>8}" for s in ("train", "val", "test")))
    totals = [sum(counts[s].values()) for s in ("train", "val", "test")]
    print(f"{'total':14}" + "".join(f"{n:>8}" for n in totals))

    problems = []
    if totals[2] < cfg.eval.min_test_size:
        problems.append(
            f"test set has {totals[2]} labels; the plan asks for ≥ {cfg.eval.min_test_size}"
        )
    thin = [c for c in categories if counts["test"][c] < MIN_PER_CLASS]
    if thin:
        problems.append(f"fewer than {MIN_PER_CLASS} test labels for: {', '.join(thin)}")
    print()
    for p in problems:
        print(f"⚠ {p}")
    if not problems:
        print("✓ Test set meets the size targets.")

    if args.freeze:
        version = data_version(test)
        path = cfg.resolve(cfg.paths.data_dir) / f"test_set_{version}.json"
        snapshot = {
            "version": version,
            "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "split_seed": cfg.labeling.split_seed,
            "labels": dict(sorted(test.items())),
        }
        path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        print(f"\nFroze {len(test)} test labels as version {version} → {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
