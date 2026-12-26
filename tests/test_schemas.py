"""Tests for structured-output validation and display-function conversion."""

import pytest
from pydantic import ValidationError

from inbox_triage.schemas import fallback_calls, make_triage_model, to_function_calls

CATS = ["read_first", "needs_action", "event_info", "fyi", "low_priority"]
Triage = make_triage_model(CATS)


def _answer(**overrides) -> dict:
    base = {
        "reason": "Because.",
        "category": "fyi",
        "confidence": 0.8,
        "show_as_thread": False,
        "summary": None,
        "events": [],
        "action_items": [],
    }
    return {**base, **overrides}


def test_valid_answer() -> None:
    out = Triage.model_validate(_answer(category="needs_action"))
    assert out.category == "needs_action"


def test_unknown_category_rejected() -> None:
    with pytest.raises(ValidationError):
        Triage.model_validate(_answer(category="urgent"))


def test_schema_has_category_enum_and_reason_first() -> None:
    schema = Triage.model_json_schema()
    assert schema["properties"]["category"]["enum"] == CATS
    assert next(iter(schema["properties"])) == "reason"
    assert set(schema["required"]) >= {"summary", "events", "action_items"}


@pytest.mark.parametrize("field", ["summary", "events", "action_items"])
def test_fields_are_required(field: str) -> None:
    data = _answer()
    del data[field]
    with pytest.raises(ValidationError):
        Triage.model_validate(data)


@pytest.mark.parametrize("confidence", [-0.1, 1.5])
def test_confidence_range(confidence: float) -> None:
    with pytest.raises(ValidationError):
        Triage.model_validate(_answer(confidence=confidence))


def test_event_dates() -> None:
    ok = {"title": "Dinner", "start": "2027-01-08T19:00:00", "end": None, "location": None}
    Triage.model_validate(_answer(events=[ok]))
    for bad_start in ["Friday", "2027-13-01", "2027-01-08 19:00"]:
        with pytest.raises(ValidationError):
            Triage.model_validate(_answer(events=[{**ok, "start": bad_start}]))


def test_action_item_due_date_must_be_a_date() -> None:
    Triage.model_validate(_answer(action_items=[{"task": "Pay rent", "due_date": "2027-01-01"}]))
    with pytest.raises(ValidationError):
        Triage.model_validate(_answer(action_items=[{"task": "Pay", "due_date": "Wednesday"}]))


def test_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        Triage.model_validate(_answer(priority="high"))


def test_function_calls_from_answer() -> None:
    out = Triage.model_validate(
        _answer(
            show_as_thread=True,
            summary="Short.",
            events=[{"title": "Dinner", "start": "2027-01-08", "end": None, "location": None}],
            action_items=[{"task": "Reply", "due_date": None}],
        )
    )
    calls = to_function_calls(out, "m1", "t1", thread_size=3)
    assert [c["name"] for c in calls] == [
        "show_as_thread",
        "add_to_schedule",
        "create_action_item",
        "summarize",
    ]
    assert calls[0]["args"] == {"thread_id": "t1"}
    assert calls[1]["args"]["source_email_id"] == "m1"
    assert calls[3]["args"] == {"email_id": "m1", "summary": "Short."}


def test_single_message_is_not_a_thread_and_plain_is_default() -> None:
    out = Triage.model_validate(_answer(show_as_thread=True))
    assert to_function_calls(out, "m1", "t1", thread_size=1) == fallback_calls("m1")
