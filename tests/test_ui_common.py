"""Tests for the UI's Markdown helpers."""

from __future__ import annotations

from inbox_triage.ui.common import body_markdown, md_escape, md_escape_links


def test_md_escape_specials() -> None:
    assert md_escape("$50 off *NEW*") == r"\$50 off \*NEW\*"


def test_links_stay_clickable() -> None:
    text = "See https://example.com/a_b?c=1. Or (https://example.org/x)"
    assert md_escape_links(text) == (
        r"See <https://example.com/a_b?c=1>\. Or \(<https://example.org/x>\)"
    )


def test_body_markdown_line_breaks() -> None:
    assert body_markdown("") == "_(empty body)_"
    assert body_markdown("a\nb\n\nc") == "a  \nb  \nc"


def test_pick_current_keeps_email_on_screen() -> None:
    from inbox_triage.ui.labeling import pick_current

    # A new prediction moved "b" ahead of "a" while "a" was on screen: keep showing "a".
    assert pick_current(["b", "a", "c"], "a") == "a"
    # Once "a" is labeled (gone from the queue), move on to the front of the queue.
    assert pick_current(["b", "c"], "a") == "b"
    assert pick_current(["b", "c"], None) == "b"
