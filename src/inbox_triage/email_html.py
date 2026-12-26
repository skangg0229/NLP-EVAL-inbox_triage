"""Render an email's original HTML (or plain text) as a safe, self-contained document.

The web app shows each email the way its sender laid it out, inside a sandboxed iframe. Safety
comes in layers:

* this module strips scripts, event handlers, ``javascript:`` links, frames, forms and
  meta refreshes, and makes links open in a new tab;
* remote images are blocked by default (loading them tells the sender you opened the email and
  contacts servers other than Gmail): their ``src`` is moved to ``data-blocked-src``;
* the API serves the document with a strict Content-Security-Policy (no scripts, no network
  except, when the user asks, images), and the iframe is sandboxed without scripts. The
  sandbox keeps the same origin (so the app can measure the content's height); with scripts
  disabled by the sandbox, the CSP and this sanitizer, the email can't run code there.

Inline images (``cid:`` references) are served by the local API, which fetches them from the
Gmail API.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from typing import Any

from bs4 import BeautifulSoup, Comment

from inbox_triage.parsing import extract_bodies

# 1x1 transparent GIF: keeps the layout of blocked images without loading anything.
BLANK_GIF = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"

_DROP_TAGS = ("script", "noscript", "iframe", "frame", "frameset", "object", "embed", "applet",
              "form", "base", "link")  # fmt: skip
_URL = re.compile(r"https?://[^\s<>\"')\]]+")

BASE_CSS = """
html { background: #fff; }
body { margin: 0; padding: 20px 24px; color: #1f2328; overflow-wrap: anywhere;
       font: 14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
img { max-width: 100%; height: auto; }
table { max-width: 100%; }
a { color: #0b57d0; }
pre.plain { white-space: pre-wrap; font: inherit; margin: 0; }
"""


def inline_parts(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """MIME parts that have a ``Content-ID`` (inline images), keyed by the id without ``<>``."""
    found: dict[str, dict[str, Any]] = {}
    stack = [payload]
    while stack:
        part = stack.pop()
        stack.extend(part.get("parts", []))
        for h in part.get("headers", []):
            if h.get("name", "").lower() == "content-id":
                found[h["value"].strip().strip("<>")] = part
    return found


def count_remote_images(doc: str) -> int:
    """How many images a rendered document blocked."""
    return doc.count("data-blocked-src=")


def _safe_href(href: str) -> bool:
    return href.strip().lower().startswith(("http://", "https://", "mailto:", "tel:", "#"))


def _sanitize(soup: BeautifulSoup, images: bool, cid_url: Callable[[str], str]) -> None:
    for tag in soup.find_all(_DROP_TAGS):
        tag.decompose()
    for meta in soup.find_all("meta"):
        if meta.get("http-equiv", "").lower() in ("refresh", "set-cookie"):
            meta.decompose()
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    for tag in soup.find_all(True):
        for attr in list(tag.attrs):
            if attr.lower().startswith("on") or attr.lower() in ("srcset", "formaction"):
                del tag.attrs[attr]
    for a in soup.find_all("a"):
        href = a.get("href")
        if href and not _safe_href(href):
            del a["href"]
        a["target"] = "_blank"
        a["rel"] = "noopener noreferrer"
    for img in soup.find_all("img"):
        src = (img.get("src") or "").strip()
        if src.lower().startswith("cid:"):
            img["src"] = cid_url(src[4:].strip("<>"))
        elif src.lower().startswith(("http://", "https://", "//")) and not images:
            img["data-blocked-src"] = src
            img["src"] = BLANK_GIF
        elif not src.lower().startswith(("http://", "https://", "//", "data:image/")):
            img["src"] = BLANK_GIF


def _plain_document(text: str) -> str:
    out, last = [], 0
    for m in _URL.finditer(text):
        url = m.group(0)
        out += [html.escape(text[last : m.start()]),
                f'<a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer">'
                f"{html.escape(url)}</a>"]  # fmt: skip
        last = m.end()
    out.append(html.escape(text[last:]))
    return f'<pre class="plain">{"".join(out)}</pre>'


def render_document(
    raw: dict[str, Any], *, images: bool = False, cid_url: Callable[[str], str] = lambda c: ""
) -> str:
    """A complete HTML document for one Gmail API message (``format=full``)."""
    plain, html_body = extract_bodies(raw.get("payload", {}))
    if html_body:
        soup = BeautifulSoup(html_body, "html.parser")
        _sanitize(soup, images, cid_url)
        head_styles = "".join(str(s) for s in soup.find_all("style"))
        for s in soup.find_all("style"):
            s.extract()
        body = soup.body
        body_attrs = ""
        if body is not None:
            # Keep the sender's background colour; everything else comes from their markup.
            if body.get("bgcolor"):
                body_attrs = f' bgcolor="{html.escape(body["bgcolor"])}"'
            content = body.decode_contents()
        else:
            content = str(soup)
            for tag in ("html", "head", "title", "meta"):
                content = re.sub(rf"</?{tag}\b[^>]*>", "", content, flags=re.I)
    else:
        head_styles, body_attrs = "", ""
        content = _plain_document(plain or raw.get("snippet", "") or "(empty)")
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<style>{BASE_CSS}</style>{head_styles}</head>"
        f"<body{body_attrs}>{content}</body></html>"
    )


def content_security_policy(images: bool, self_origin: str) -> str:
    """CSP for a rendered email: no scripts or network, except images when allowed."""
    img = f"data: {self_origin}" + (" https: http:" if images else "")
    return (
        f"default-src 'none'; img-src {img}; style-src 'unsafe-inline'; "
        f"font-src data:{' https:' if images else ''}; form-action 'none'; base-uri 'none'; "
        # allow-same-origin (never with scripts) lets the app size the iframe to its content.
        "frame-ancestors 'self'; sandbox allow-same-origin allow-popups "
        "allow-popups-to-escape-sandbox"
    )
