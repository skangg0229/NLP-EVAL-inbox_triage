"""Builders for synthetic Gmail API messages (``format="full"``). No real email in tests."""

from __future__ import annotations

import base64
from typing import Any


def b64(text: str, charset: str = "utf-8") -> str:
    """Encode like the Gmail API: URL-safe base64 without padding."""
    return base64.urlsafe_b64encode(text.encode(charset)).decode("ascii").rstrip("=")


def text_part(mime: str, body: str, charset: str = "utf-8") -> dict[str, Any]:
    """A leaf MIME part (text/plain or text/html)."""
    return {
        "mimeType": mime,
        "filename": "",
        "headers": [{"name": "Content-Type", "value": f'{mime}; charset="{charset}"'}],
        "body": {"size": len(body), "data": b64(body, charset)},
    }


def plain(body: str, charset: str = "utf-8") -> dict[str, Any]:
    """A text/plain part."""
    return text_part("text/plain", body, charset)


def html(body: str, charset: str = "utf-8") -> dict[str, Any]:
    """A text/html part."""
    return text_part("text/html", body, charset)


def attachment(filename: str = "invoice.pdf") -> dict[str, Any]:
    """An attachment part (body fetched separately via attachmentId)."""
    return {
        "mimeType": "application/pdf",
        "filename": filename,
        "headers": [],
        "body": {"size": 1234, "attachmentId": "ATT1"},
    }


def multipart(subtype: str, *parts: dict[str, Any]) -> dict[str, Any]:
    """A multipart container (alternative, mixed, related)."""
    return {"mimeType": f"multipart/{subtype}", "filename": "", "headers": [], "body": {"size": 0},
            "parts": list(parts)}  # fmt: skip


def message(
    payload: dict[str, Any],
    *,
    msg_id: str = "m1",
    thread_id: str = "t1",
    sender: str = "Alice Example <Alice@Example.com>",
    to: str = "Me <me@example.com>",
    cc: str | None = None,
    subject: str = "Hello",
    internal_ms: int = 1_798_761_600_000,  # 2027-01-01T00:00:00Z
    labels: tuple[str, ...] = ("INBOX", "CATEGORY_PERSONAL"),
    snippet: str = "",
) -> dict[str, Any]:
    """A full Gmail message with the given MIME payload and top-level headers."""
    headers = [
        {"name": "From", "value": sender},
        {"name": "To", "value": to},
        {"name": "Subject", "value": subject},
    ]
    if cc:
        headers.append({"name": "Cc", "value": cc})
    payload = {**payload, "headers": headers + payload.get("headers", [])}
    return {
        "id": msg_id,
        "threadId": thread_id,
        "labelIds": list(labels),
        "snippet": snippet,
        "internalDate": str(internal_ms),
        "payload": payload,
    }
