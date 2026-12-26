"""Turn raw Gmail API messages into clean, structured emails.

Pipeline for one message (Gmail API ``format="full"``):

1. Walk the MIME tree and decode the first ``text/html`` and ``text/plain`` parts, using each
   part's declared charset.
2. Prefer HTML: quoted replies are removed structurally (Gmail/Apple/Outlook quote containers)
   before converting to text. Fall back to the plain-text part when there is no usable HTML.
3. Remove remaining quoted text with line heuristics ("On ... wrote:", ``>`` lines, Outlook
   "Original Message" headers) and signatures (``-- `` delimiter, "Sent from my iPhone").

The heuristics favour precision: when unsure, text is kept. Forwarded messages are kept because
the forwarded content is usually the point of the email.
"""

from __future__ import annotations

import base64
import html
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.header import decode_header, make_header
from email.utils import getaddresses, parseaddr
from typing import Any

from bs4 import BeautifulSoup, Tag

# Bump when the cleaning logic changes, so stored rows record which parser produced them.
PARSER_VERSION = "3"  # v2: drop hidden preheaders; v3: quote names with commas

LOG_PREVIEW_CHARS = 100

_BLOCK_TAGS = [
    "p", "div", "tr", "table", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
    "section", "article", "header", "footer", "center", "hr", "pre",
]  # fmt: skip
_DROP_TAGS = ["script", "style", "head", "title", "meta", "noscript", "template"]
# Inline styles that make an element invisible (display:none, or Outlook's mso-hide:all).
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|mso-hide\s*:\s*all|visibility\s*:\s*hidden", re.I)
# Invisible characters that marketing emails use to pad preview text.
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u200e\u200f\u034f\u2060\ufeff\u00ad"))

_ON_WROTE = re.compile(r"^on\b.{0,300}\bwrote:\s*$", re.IGNORECASE)
_ORIGINAL_MESSAGE = re.compile(r"^-{2,}\s*original message\s*-{2,}", re.IGNORECASE)
_OUTLOOK_RULE = re.compile(r"^_{10,}\s*$")
_HEADER_LINE = re.compile(r"^(from|sent|date|to|subject|cc):\s", re.IGNORECASE)
_FORWARD_MARKER = re.compile(
    r"(-{2,}\s*forwarded message\s*-{2,}|^begin forwarded message:)", re.IGNORECASE
)
_SIG_DELIMITER = re.compile(r"^--\s*$")
_MOBILE_SIGNATURE = re.compile(
    r"^(sent from my \w+.*|sent from (outlook|yahoo mail|mail) for \w+.*|get outlook for \w+.*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedEmail:
    """A cleaned email, ready to store."""

    id: str
    thread_id: str
    sender: str
    sender_email: str
    recipients: list[str]
    subject: str
    date: str  # ISO 8601, UTC, from Gmail's internalDate (when Gmail received it)
    body_text: str
    snippet: str
    gmail_labels: list[str] = field(default_factory=list)


def preview(text: str, n: int = LOG_PREVIEW_CHARS) -> str:
    """Single-line, truncated version of ``text`` for logs. Never log full bodies."""
    flat = " ".join(text.split())
    return flat if len(flat) <= n else flat[: n - 1] + "…"


# ---------------------------------------------------------------------------- MIME decoding


def decode_base64url(data: str) -> bytes:
    """Decode Gmail's URL-safe base64 (padding is often missing)."""
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def decode_header_value(value: str) -> str:
    """Decode RFC 2047 encoded-words (``=?UTF-8?B?...?=``) and unfold the header."""
    unfolded = re.sub(r"\r?\n[ \t]+", " ", value)
    if "=?" not in unfolded:
        return unfolded.strip()
    try:
        return str(make_header(decode_header(unfolded))).strip()
    except (UnicodeDecodeError, LookupError, ValueError):
        return unfolded.strip()


def get_header(headers: list[dict[str, str]], name: str) -> str:
    """Return the first header called ``name`` (case-insensitive), decoded; '' if missing."""
    lname = name.lower()
    for h in headers:
        if h.get("name", "").lower() == lname:
            return decode_header_value(h.get("value", ""))
    return ""


def _part_charset(part: dict[str, Any]) -> str:
    content_type = get_header(part.get("headers", []), "Content-Type")
    match = re.search(r'charset\s*=\s*"?([^";\s]+)', content_type, re.IGNORECASE)
    return match.group(1) if match else "utf-8"


def _decode_part(part: dict[str, Any]) -> str:
    """Decode one MIME part's body to ``str`` using its declared charset."""
    raw = decode_base64url(part.get("body", {}).get("data", ""))
    charset = _part_charset(part)
    try:
        return raw.decode(charset)
    except (LookupError, UnicodeDecodeError):
        return raw.decode("utf-8", errors="replace")


def _is_attachment(part: dict[str, Any]) -> bool:
    body = part.get("body", {})
    return bool(part.get("filename")) or "attachmentId" in body


def extract_bodies(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return the first (text/plain, text/html) bodies found depth-first, skipping attachments."""
    plain: str | None = None
    html_body: str | None = None
    stack = [payload]
    while stack:
        part = stack.pop()
        mime = part.get("mimeType", "").lower()
        if mime.startswith("multipart/") or mime == "message/rfc822":
            # Reverse so the first child is processed first (depth-first, in order).
            stack.extend(reversed(part.get("parts", [])))
            continue
        if _is_attachment(part) or not part.get("body", {}).get("data"):
            continue
        if mime == "text/plain" and plain is None:
            plain = _decode_part(part)
        elif mime == "text/html" and html_body is None:
            html_body = _decode_part(part)
    return plain, html_body


# ------------------------------------------------------------------------- HTML to text


def _remove_hidden(soup: BeautifulSoup) -> None:
    """Delete invisible elements, mainly marketing "preheader" text that duplicates the body."""
    for tag in soup.find_all(style=_HIDDEN_STYLE):
        tag.decompose()


def _remove_html_quotes(soup: BeautifulSoup) -> None:
    """Delete quoted-reply containers in place. Forwarded content is kept."""
    # Gmail: "On ... wrote:" attribution line + the quoted blockquote.
    for attr in soup.select("div.gmail_attr"):
        if "wrote:" in attr.get_text():
            attr.decompose()
    for quote in soup.select(
        "blockquote.gmail_quote, blockquote[type=cite], div.yahoo_quoted, .gmail_signature"
    ):
        quote.decompose()
    # Outlook: everything from the reply header onwards is the quoted message.
    marker = soup.select_one("#divRplyFwdMsg, #appendonsend")
    if isinstance(marker, Tag):
        for sibling in list(marker.find_next_siblings()):
            sibling.decompose()
        marker.decompose()


def html_to_text(html_body: str) -> str:
    """Convert an HTML email body to readable plain text, without quoted replies."""
    soup = BeautifulSoup(html_body, "html.parser")
    for tag in soup.find_all(_DROP_TAGS):
        tag.decompose()
    _remove_hidden(soup)
    _remove_html_quotes(soup)
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for cell in soup.find_all(["td", "th"]):
        cell.insert_after(" ")
    for item in soup.find_all("li"):
        item.insert(0, "- ")
    for block in soup.find_all(_BLOCK_TAGS):
        block.insert_before("\n")
        block.insert_after("\n")
    return normalize_whitespace(soup.get_text())


def normalize_whitespace(text: str) -> str:
    """Remove invisible chars, collapse spaces per line, and allow at most one blank line."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = text.translate(_INVISIBLE)
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


# ------------------------------------------------------------- quotes and signatures (text)


def _is_header_block(lines: list[str], start: int) -> bool:
    """True if ``lines[start]`` begins an Outlook-style ``From:/Sent:/To:`` header block."""
    if not lines[start].lower().startswith("from:"):
        return False
    following = [ln for ln in lines[start + 1 : start + 5] if ln.strip()]
    return sum(bool(_HEADER_LINE.match(ln)) for ln in following) >= 2


def strip_quoted_text(text: str) -> str:
    """Cut the text where a quoted earlier message starts, and drop ``>``-quoted lines."""
    lines = text.split("\n")
    in_forward = False
    cut = len(lines)
    for i, line in enumerate(lines):
        stripped = line.strip()
        if _FORWARD_MARKER.search(stripped):
            in_forward = True
            continue
        if in_forward:
            continue
        two_lines = f"{stripped} {lines[i + 1].strip()}" if i + 1 < len(lines) else stripped
        if (
            _ON_WROTE.match(stripped)
            or (stripped.lower().startswith("on ") and _ON_WROTE.match(two_lines))
            or _ORIGINAL_MESSAGE.match(stripped)
            or (_OUTLOOK_RULE.match(stripped) and _is_header_block(lines, _next_nonblank(lines, i)))
            or _is_header_block(lines, i)
        ):
            cut = i
            break
    kept = [ln for ln in lines[:cut] if not ln.lstrip().startswith(">")]
    return "\n".join(kept).strip()


def _next_nonblank(lines: list[str], i: int) -> int:
    for j in range(i + 1, len(lines)):
        if lines[j].strip():
            return j
    return i


def strip_signature(text: str) -> str:
    """Cut at the standard ``-- `` signature delimiter and drop mobile-client signatures."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if i > 0 and _SIG_DELIMITER.match(line):
            lines = lines[:i]
            break
    lines = [ln for ln in lines if not _MOBILE_SIGNATURE.match(ln.strip())]
    return "\n".join(lines).strip()


def clean_body(plain: str | None, html_body: str | None) -> str:
    """Produce the cleaned body text from a message's plain and/or HTML bodies."""
    text = html_to_text(html_body) if html_body else ""
    if not text and plain:
        text = normalize_whitespace(plain)
    return normalize_whitespace(strip_signature(strip_quoted_text(text)))


# ------------------------------------------------------------------------ whole message


_ADDRESS_SPECIALS = re.compile(r'[,;:<>@"()\[\]\\]')


def _format_address(name: str, addr: str) -> str:
    """``Name <addr>``, quoting the name if it contains commas etc. so it parses back.

    (``email.utils.formataddr`` would RFC 2047-encode non-ASCII names, which is unreadable.)
    """
    if not name:
        return addr
    if _ADDRESS_SPECIALS.search(name):
        escaped = name.replace("\\", "\\\\").replace('"', '\\"')
        name = f'"{escaped}"'
    return f"{name} <{addr}>"


def parse_message(message: dict[str, Any]) -> ParsedEmail:
    """Parse one Gmail API message (``format="full"``) into a :class:`ParsedEmail`."""
    payload = message.get("payload", {})
    headers = payload.get("headers", [])

    sender = get_header(headers, "From")
    sender_name, sender_addr = parseaddr(sender)
    recipient_headers = [get_header(headers, "To"), get_header(headers, "Cc")]
    recipients = [
        _format_address(name, addr)
        for name, addr in getaddresses([h for h in recipient_headers if h])
        if addr
    ]

    millis = int(message.get("internalDate", "0"))
    date = datetime.fromtimestamp(millis / 1000, tz=UTC).isoformat()

    plain, html_body = extract_bodies(payload)
    return ParsedEmail(
        id=message["id"],
        thread_id=message["threadId"],
        sender=_format_address(sender_name, sender_addr) if sender_addr else sender,
        sender_email=sender_addr.lower(),
        recipients=recipients,
        subject=get_header(headers, "Subject"),
        date=date,
        body_text=clean_body(plain, html_body),
        snippet=html.unescape(message.get("snippet", "")),
        gmail_labels=list(message.get("labelIds", [])),
    )
