"""Which trained classifier is "current" (used by the hybrid pipeline and replaced by retrain)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from inbox_triage.config import Config

POINTER = "current.json"


def models_dir(cfg: Config) -> Path:
    """Directory holding one sub-directory per trained model."""
    return cfg.resolve(cfg.paths.models_dir)


def list_models(cfg: Config) -> list[Path]:
    """Trained model directories (those with metadata.json), newest first."""
    root = models_dir(cfg)
    if not root.exists():
        return []
    dirs = [d for d in root.iterdir() if (d / "metadata.json").exists()]
    return sorted(dirs, key=lambda d: (d / "metadata.json").stat().st_mtime, reverse=True)


def matches_categories(cfg: Config, model_dir: Path) -> bool:
    """Whether the model was trained on exactly the configured categories.

    After the categories change, older models would predict names that no longer exist.
    """
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    return set(meta.get("labels", [])) == set(cfg.categories)


def current_model(cfg: Config) -> Path | None:
    """The promoted model, or the newest trained one if nothing was promoted yet.

    Models trained on a different category set are ignored, so after a category change there is
    no current model until one is retrained (and the first new one is promoted automatically).
    """
    pointer = models_dir(cfg) / POINTER
    if pointer.exists():
        path = models_dir(cfg) / json.loads(pointer.read_text(encoding="utf-8"))["name"]
        if (path / "metadata.json").exists() and matches_categories(cfg, path):
            return path
    models = [m for m in list_models(cfg) if matches_categories(cfg, m)]
    return models[0] if models else None


def set_current(cfg: Config, name: str, reason: str) -> None:
    """Promote model ``name`` to current, recording why."""
    root = models_dir(cfg)
    if not (root / name / "metadata.json").exists():
        raise FileNotFoundError(f"No trained model named {name!r} in {root}")
    record = {
        "name": name,
        "promoted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "reason": reason,
    }
    (root / POINTER).write_text(json.dumps(record, indent=2), encoding="utf-8")


def model_metadata(cfg: Config, name: str) -> dict:
    """The ``metadata.json`` written when model ``name`` was trained."""
    return json.loads((models_dir(cfg) / name / "metadata.json").read_text(encoding="utf-8"))
