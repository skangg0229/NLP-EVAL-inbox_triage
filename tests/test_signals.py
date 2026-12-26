"""Tests for Gmail metadata signals."""

from inbox_triage.signals import gmail_tab, has_unsubscribe


def test_gmail_tab() -> None:
    assert gmail_tab(["INBOX", "CATEGORY_PROMOTIONS"]) == "CATEGORY_PROMOTIONS"
    assert gmail_tab('["INBOX", "CATEGORY_SOCIAL"]') == "CATEGORY_SOCIAL"
    assert gmail_tab(["INBOX", "UNREAD"]) == "CATEGORY_PERSONAL"  # no tab label → Primary


def test_has_unsubscribe() -> None:
    bulk = {"payload": {"headers": [{"name": "List-Unsubscribe", "value": "<mailto:u@x>"}]}}
    personal = {"payload": {"headers": [{"name": "From", "value": "a@b"}]}}
    assert has_unsubscribe(bulk)
    assert has_unsubscribe('{"payload": {"headers": [{"name": "list-unsubscribe"}]}}')
    assert not has_unsubscribe(personal)
    assert not has_unsubscribe({})
