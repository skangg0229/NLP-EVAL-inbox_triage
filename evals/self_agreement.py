"""Self-agreement: how consistently do I label the same email a week apart?

Usage:
    uv run evals/self_agreement.py

Re-label emails blind in the app (Labeling → "Re-label mode"), at least
``labeling.relabel_min_age_days`` after first labeling them. This script compares the two
labelings. Your agreement with yourself is a realistic ceiling on any model's accuracy.
"""

from __future__ import annotations

import sys
from collections import Counter

from inbox_triage import db
from inbox_triage.config import load_config
from inbox_triage.evaluation.metrics import accuracy, cohens_kappa
from inbox_triage.labels import relabel_pairs


def main() -> int:
    """Print agreement statistics for every re-labeled email."""
    cfg = load_config()
    with db.connect(cfg.resolve(cfg.paths.db_path)) as conn:
        pairs = relabel_pairs(conn)
    if not pairs:
        days = cfg.labeling.relabel_min_age_days
        print(f"No re-labels yet. Use Labeling → Re-label mode in the app (after {days:g} days).")
        return 1
    first = [p[1] for p in pairs]
    second = [p[2] for p in pairs]
    print(f"Re-labeled emails: {len(pairs)} (target {cfg.labeling.relabel_count})")
    print(f"Agreement:         {100 * accuracy(first, second):.1f}%")
    print(f"Cohen's kappa:     {cohens_kappa(first, second):.3f}")
    changes = Counter((a, b) for a, b in zip(first, second, strict=True) if a != b)
    if changes:
        print("\nChanged labels (first → second):")
        for (a, b), n in changes.most_common():
            print(f"  {a} → {b}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
