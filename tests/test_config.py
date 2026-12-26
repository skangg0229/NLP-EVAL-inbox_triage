"""Tests for the config loader."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from inbox_triage.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config


@pytest.fixture
def raw_config() -> dict:
    """The project's real config.yaml as a dict, for tests to modify."""
    with DEFAULT_CONFIG_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_project_config_loads() -> None:
    cfg = load_config()
    assert cfg.llm.model
    assert "show_plain" in cfg.display_functions
    assert len(cfg.categories) >= 2


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_rejects_write_scope(tmp_path: Path, raw_config: dict) -> None:
    raw_config["gmail"]["scopes"].append("https://www.googleapis.com/auth/gmail.modify")
    with pytest.raises(ValidationError, match="readonly"):
        load_config(_write(tmp_path, raw_config))


def test_requires_show_plain_fallback(tmp_path: Path, raw_config: dict) -> None:
    raw_config["display_functions"].remove("show_plain")
    with pytest.raises(ValidationError, match="show_plain"):
        load_config(_write(tmp_path, raw_config))


def test_requires_two_categories(tmp_path: Path, raw_config: dict) -> None:
    raw_config["categories"] = {"only_one": "Just one class."}
    with pytest.raises(ValidationError, match="two categories"):
        load_config(_write(tmp_path, raw_config))


def test_resolve_relative_and_absolute_paths() -> None:
    cfg = load_config()
    assert cfg.resolve(Path("data/inbox.db")) == PROJECT_ROOT / "data/inbox.db"
    assert cfg.resolve(Path("/tmp/x.db")) == Path("/tmp/x.db")


def test_unknown_category_references_rejected(tmp_path, raw_config) -> None:
    raw_config["hybrid"] = {"llm_categories": ["important", "no_such_category"]}
    with pytest.raises(ValidationError, match="hybrid.llm_categories"):
        load_config(_write(tmp_path, raw_config))
