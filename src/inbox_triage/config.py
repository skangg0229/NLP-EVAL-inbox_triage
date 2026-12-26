"""Load and validate ``config.yaml``.

Every tunable value (model names, categories, paths, batch sizes) lives in the YAML file;
this module turns it into typed objects so typos fail loudly at startup instead of mid-run.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class PathsConfig(BaseModel):
    """File-system locations, relative to the project root unless absolute."""

    data_dir: Path
    db_path: Path
    models_dir: Path
    reports_dir: Path
    gmail_credentials: Path
    gmail_token: Path


class GmailConfig(BaseModel):
    """Gmail API access settings."""

    scopes: list[str]
    fetch_limit: int = Field(gt=0)
    query: str = "in:inbox"

    @field_validator("scopes")
    @classmethod
    def _read_only(cls, scopes: list[str]) -> list[str]:
        """Refuse any scope other than read-only: this app must never modify the mailbox."""
        allowed = {"https://www.googleapis.com/auth/gmail.readonly"}
        extra = set(scopes) - allowed
        if extra:
            raise ValueError(f"Only the gmail.readonly scope is allowed, got: {sorted(extra)}")
        return scopes


class LLMConfig(BaseModel):
    """Local LLM (Ollama) settings."""

    model: str
    host: str
    temperature: float = Field(ge=0.0, le=2.0)
    num_ctx: int = Field(gt=0)
    num_predict: int = Field(gt=0)
    think: bool
    structured_output: bool
    max_retries: int = Field(ge=0)
    prompt_version: str


class ClassifierConfig(BaseModel):
    """Small encoder classifier settings (used from Phase 5)."""

    base_model: str
    max_length: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    device: str


class Config(BaseModel):
    """Top-level application config."""

    paths: PathsConfig
    gmail: GmailConfig
    llm: LLMConfig
    categories: dict[str, str]
    display_functions: list[str]
    classifier: ClassifierConfig

    @field_validator("categories")
    @classmethod
    def _non_empty_categories(cls, categories: dict[str, str]) -> dict[str, str]:
        """A classifier needs at least two classes."""
        if len(categories) < 2:
            raise ValueError("Define at least two categories.")
        return categories

    @field_validator("display_functions")
    @classmethod
    def _has_fallback(cls, functions: list[str]) -> list[str]:
        """``show_plain`` is the fallback when LLM output fails validation, so it must exist."""
        if "show_plain" not in functions:
            raise ValueError("display_functions must include 'show_plain' (the fallback).")
        return functions

    def resolve(self, path: Path) -> Path:
        """Return ``path`` as absolute, treating relative paths as relative to the project root."""
        return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Read and validate the YAML config at ``path``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config.model_validate(raw)
