"""Phase 7: retrain the classifier on all labels (including dashboard corrections) and promote
the new model only if it is not worse than the current one on the test split.

Usage:
    uv run scripts/retrain.py                    # mode from config (retrain.mode)
    uv run scripts/retrain.py --mode supervised
    uv run scripts/retrain.py --status           # show models and which one is current
    uv run scripts/retrain.py --promote NAME     # re-check an already trained model, promote if ok

Each run writes models/<name>/retrain.md with the data, scores and the decision.
"""

from __future__ import annotations

import argparse
import json
import sys

from inbox_triage import db
from inbox_triage.classifier import registry
from inbox_triage.config import load_config
from inbox_triage.retrain import label_pool, regate, retrain


def status(cfg) -> None:
    """Print trained models and the current one."""
    current = registry.current_model(cfg)
    models = registry.list_models(cfg)
    if not models:
        print("No trained models yet.")
        return
    for d in models:
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        mark = "*" if current and d == current else " "
        stale = "" if registry.matches_categories(cfg, d) else "  (old categories, unused)"
        print(
            f"{mark} {d.name:32} {meta.get('mode', '?'):10} val macro-F1 "
            f"{meta.get('best_val_macro_f1', float('nan')):.3f}  {meta.get('trained_at', '')}"
            f"{stale}"
        )
    pointer = registry.models_dir(cfg) / registry.POINTER
    if current is None:
        print("\nNo current model: none was trained on the configured categories.")
    elif pointer.exists():
        print("\nCurrent:", json.loads(pointer.read_text(encoding="utf-8"))["reason"])


def main() -> int:
    """Retrain, gate, promote."""
    parser = argparse.ArgumentParser(description="Retrain and (maybe) promote the classifier.")
    parser.add_argument("--mode", choices=["supervised", "distilled"])
    parser.add_argument("--teacher", default="llm", help="predictor spec for teacher labels")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--promote", metavar="NAME", help="re-check a trained model (no training)")
    args = parser.parse_args()
    cfg = load_config()
    if args.status:
        status(cfg)
        return 0
    with db.connect(cfg.resolve(cfg.paths.db_path)) as conn:
        if args.promote:
            decision = regate(conn, cfg, args.promote, args.teacher)
            print(decision.reason)
            return 0
        print("Hand labels in pool:", label_pool(conn) or "none")
        try:
            name, decision = retrain(conn, cfg, mode=args.mode, teacher_spec=args.teacher)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
    print(
        f"\n{'Promoted' if decision.promote else 'Kept the current model; not promoted'}: "
        f"{name}. Report: models/{name}/retrain.md"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
