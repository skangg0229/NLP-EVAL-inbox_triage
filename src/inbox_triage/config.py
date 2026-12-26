"""Load and validate ``config.yaml``.

Every tunable value (model names, categories, paths, batch sizes) lives in the YAML file;
this module turns it into typed objects so typos fail loudly at startup instead of mid-run.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
CONFIG_ENV_VAR = "INBOX_TRIAGE_CONFIG"  # point at another config, e.g. a scratch database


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
    max_body_chars: int = Field(default=3000, gt=0)
    timeout_s: float = Field(default=180, gt=0)
    fallback_category: str = "updates"


class LabelingConfig(BaseModel):
    """Hand-labeling settings (Phase 3+)."""

    split_seed: int = 13
    split_ratios: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.55, "val": 0.15, "test": 0.30}
    )
    show_llm_suggestion: bool = False
    relabel_count: int = Field(default=30, gt=0)
    relabel_min_age_days: float = Field(default=7, ge=0)

    @field_validator("split_ratios")
    @classmethod
    def _valid_ratios(cls, ratios: dict[str, float]) -> dict[str, float]:
        """Splits must be exactly train/val/test and sum to 1."""
        if set(ratios) != {"train", "val", "test"}:
            raise ValueError("split_ratios must have exactly train, val and test")
        if abs(sum(ratios.values()) - 1.0) > 1e-6 or min(ratios.values()) < 0:
            raise ValueError("split_ratios must be non-negative and sum to 1")
        return ratios


class EvalConfig(BaseModel):
    """Evaluation settings (Phase 4)."""

    important_categories: list[str] = Field(default_factory=lambda: ["important"])
    miss_cost: float = Field(default=5.0, ge=0)
    false_alarm_cost: float = Field(default=1.0, ge=0)
    other_error_cost: float = Field(default=1.0, ge=0)
    bootstrap_samples: int = Field(default=2000, gt=0)
    seed: int = 0
    min_test_size: int = Field(default=150, gt=0)
    n_error_examples: int = Field(default=25, ge=0)


class ClassifierConfig(BaseModel):
    """Small encoder classifier settings (Phase 5)."""

    base_model: str
    max_length: int = Field(gt=0)
    max_body_chars: int = Field(default=2000, gt=0)
    batch_size: int = Field(gt=0)
    device: str
    epochs: int = Field(default=5, gt=0)
    learning_rate: float = Field(default=3e-5, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    patience: int = Field(default=2, ge=1)
    class_weighting: Literal["none", "inverse", "sqrt_inverse"] = "sqrt_inverse"
    teacher_weight: float = Field(default=1.0, ge=0)
    min_hand_val: int = Field(default=30, ge=0)
    seed: int = 13


class HybridConfig(BaseModel):
    """Hybrid classifier + LLM pipeline (Phase 6)."""

    llm_categories: list[str] = Field(default_factory=lambda: ["important", "school", "events"])
    long_thread: int = Field(default=3, ge=2)
    confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    # "Might be important" checks (important = eval.important_categories): any of these sends
    # the email to the LLM, which then decides the category.
    protect_threshold: float = Field(default=0.1, ge=0.0, le=1.0)  # P(important); 1 = off
    primary_tab: bool = True  # Gmail put it in the Primary tab
    no_unsubscribe: bool = True  # no List-Unsubscribe header (not bulk mail)


class RetrainConfig(BaseModel):
    """Feedback-loop retraining (Phase 7)."""

    mode: Literal["supervised", "distilled"] = "distilled"
    min_test_labels: int = Field(default=30, ge=0)
    tolerance: float = Field(default=0.0, ge=0.0)


class Config(BaseModel):
    """Top-level application config."""

    paths: PathsConfig
    gmail: GmailConfig
    llm: LLMConfig
    categories: dict[str, str]
    triage_rules: list[str] = Field(default_factory=list)
    display_functions: list[str]
    labeling: LabelingConfig = Field(default_factory=LabelingConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    classifier: ClassifierConfig
    hybrid: HybridConfig = Field(default_factory=HybridConfig)
    retrain: RetrainConfig = Field(default_factory=RetrainConfig)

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

    @model_validator(mode="after")
    def _fallback_is_a_category(self) -> Config:
        """Category names used elsewhere in the config must exist (e.g. after a rename)."""
        if self.llm.fallback_category not in self.categories:
            raise ValueError(
                f"llm.fallback_category {self.llm.fallback_category!r} is not in categories"
            )
        for field_name, names in (
            ("eval.important_categories", self.eval.important_categories),
            ("hybrid.llm_categories", self.hybrid.llm_categories),
        ):
            unknown = sorted(set(names) - set(self.categories))
            if unknown:
                raise ValueError(f"{field_name} has categories not in categories: {unknown}")
        return self

    def resolve(self, path: Path) -> Path:
        """Return ``path`` as absolute, treating relative paths as relative to the project root."""
        return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: Path | str | None = None) -> Config:
    """Read and validate the YAML config at ``path``.

    Without a path, uses ``$INBOX_TRIAGE_CONFIG`` if set, else ``config.yaml`` in the project.
    """
    path = Path(path or os.environ.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config.model_validate(raw)
