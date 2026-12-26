"""Cheap, model-free signals read from Gmail metadata (tab, unsubscribe header)."""

from __future__ import annotations

import json
from typing import Any

GMAIL_TABS = (
    "CATEGORY_PROMOTIONS",
    "CATEGORY_SOCIAL",
    "CATEGORY_FORUMS",
    "CATEGORY_UPDATES",
    "CATEGORY_PERSONAL",
)


def gmail_tab(gmail_labels: list[str] | str) -> str:
    """Gmail's inbox tab label; mail with no tab label is in Primary (``CATEGORY_PERSONAL``)."""
    labels = json.loads(gmail_labels) if isinstance(gmail_labels, str) else gmail_labels
    return next((lbl for lbl in labels if lbl in GMAIL_TABS), "CATEGORY_PERSONAL")


def has_unsubscribe(raw: dict[str, Any] | str) -> bool:
    """Whether the message has a ``List-Unsubscribe`` header (bulk and marketing mail does;
    personal and transactional mail such as security alerts and payment notices usually not)."""
    message = json.loads(raw) if isinstance(raw, str) else raw
    headers = message.get("payload", {}).get("headers", [])
    return any(h.get("name", "").lower() == "list-unsubscribe" for h in headers)
