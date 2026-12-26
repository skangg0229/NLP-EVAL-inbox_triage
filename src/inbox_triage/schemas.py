"""Pydantic models for structured LLM output and the display functions derived from it.

The LLM answers in a flat, fixed shape (:class:`TriageOutput`): flat fields are easier for a
small model to fill reliably than a list of tagged function calls, and they map cleanly onto a
JSON schema for constrained decoding. :func:`to_function_calls` then converts that answer into
the display-function list the rest of the app uses (``show_as_thread``, ``add_to_schedule``,
``create_action_item``, ``summarize``, ``show_plain``).

``reason`` comes first on purpose: models generate fields in schema order, so the model writes
its justification before committing to a category.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator

# Regex patterns for dates. They appear in the JSON schema, but Ollama does not enforce
# `pattern` while decoding (observed), so Pydantic validation + one retry catch mistakes.
DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"
DATETIME_PATTERN = r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2})?)?$"


def _check_iso(value: str | None, *, allow_time: bool) -> str | None:
    """Validate an ISO 8601 date (``YYYY-MM-DD``) or, if allowed, a date-time."""
    if value is None or value == "":
        return None
    try:
        if allow_time and "T" in value:
            datetime.fromisoformat(value)
        else:
            date.fromisoformat(value)
    except ValueError as exc:
        expected = "YYYY-MM-DD or YYYY-MM-DDTHH:MM" if allow_time else "YYYY-MM-DD"
        raise ValueError(f"{value!r} is not a valid ISO date ({expected})") from exc
    return value


class Event(BaseModel):
    """A calendar item extracted from an email (``add_to_schedule``)."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    start: str = Field(
        pattern=DATETIME_PATTERN, description="YYYY-MM-DD, or YYYY-MM-DDTHH:MM if a time is given"
    )
    end: str | None = Field(pattern=DATETIME_PATTERN, description="Same format as start, or null")
    location: str | None

    @field_validator("start")
    @classmethod
    def _start_iso(cls, v: str) -> str:
        result = _check_iso(v, allow_time=True)
        if result is None:
            raise ValueError("start is required")
        return result

    @field_validator("end")
    @classmethod
    def _end_iso(cls, v: str | None) -> str | None:
        return _check_iso(v, allow_time=True)


class ActionItem(BaseModel):
    """A to-do extracted from an email (``create_action_item``)."""

    model_config = ConfigDict(extra="forbid")

    task: str = Field(min_length=1, max_length=200)
    due_date: str | None = Field(pattern=DATE_PATTERN, description="YYYY-MM-DD or null")

    @field_validator("due_date")
    @classmethod
    def _due_iso(cls, v: str | None) -> str | None:
        return _check_iso(v, allow_time=False)


class TriageOutput(BaseModel):
    """What the LLM returns for one email. ``category`` is narrowed per config at runtime.

    Every field is required (``summary`` may be null, lists may be empty) so that the model
    always makes an explicit decision about each display function.
    """

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(min_length=1, max_length=400)
    category: str
    confidence: float = Field(ge=0.0, le=1.0)
    show_as_thread: bool
    summary: str | None = Field(max_length=600)
    events: list[Event] = Field(max_length=5)
    action_items: list[ActionItem] = Field(max_length=5)


def make_triage_model(categories: list[str]) -> type[TriageOutput]:
    """Return a :class:`TriageOutput` subclass whose ``category`` must be one of ``categories``.

    Categories live in ``config.yaml``, so the allowed values are only known at runtime; the
    resulting JSON schema gets a proper ``enum`` for constrained decoding.
    """
    category_type = Literal[tuple(categories)]  # type: ignore[valid-type]
    return create_model(  # type: ignore[call-overload]
        "TriageOutput",
        __base__=TriageOutput,
        category=(category_type, ...),
    )


def to_function_calls(
    triage: TriageOutput, email_id: str, thread_id: str, thread_size: int
) -> list[dict[str, Any]]:
    """Convert a triage answer into display-function calls for the UI.

    ``show_as_thread`` is only kept when the thread really has more than one message.
    ``show_plain`` is added when nothing else applies.
    """
    calls: list[dict[str, Any]] = []
    if triage.show_as_thread and thread_size > 1:
        calls.append({"name": "show_as_thread", "args": {"thread_id": thread_id}})
    for event in triage.events:
        calls.append(
            {"name": "add_to_schedule", "args": {**event.model_dump(), "source_email_id": email_id}}
        )
    for item in triage.action_items:
        calls.append(
            {
                "name": "create_action_item",
                "args": {**item.model_dump(), "source_email_id": email_id},
            }
        )
    if triage.summary:
        calls.append(
            {"name": "summarize", "args": {"email_id": email_id, "summary": triage.summary}}
        )
    if not calls:
        calls.append({"name": "show_plain", "args": {"email_id": email_id}})
    return calls


def fallback_calls(email_id: str) -> list[dict[str, Any]]:
    """Display functions used when the LLM output could not be validated."""
    return [{"name": "show_plain", "args": {"email_id": email_id}}]
