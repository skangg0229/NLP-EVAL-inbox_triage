"""Tests for rendering original email HTML safely."""

from __future__ import annotations

from synthetic import html, message, multipart, plain

from inbox_triage.email_html import (
    BLANK_GIF,
    content_security_policy,
    count_remote_images,
    render_document,
)

NASTY = """
<html><head><style>.x{color:red}</style><script>alert(1)</script>
<meta http-equiv="refresh" content="0;url=https://evil.example"></head>
<body bgcolor="#eeeeee">
<p onclick="steal()">Hi <a href="javascript:alert(1)">bad</a> <a href="https://ok.example">ok</a></p>
<img src="https://tracker.example/pixel.gif" width="1">
<img src="cid:logo@x">
<img src="file:///etc/passwd">
<iframe src="https://evil.example"></iframe>
<form action="https://evil.example"><input name="pw"></form>
<!-- secret comment -->
</body></html>
"""


def _render(body: str, **kw) -> str:
    raw = message(multipart("alternative", plain("plain version"), html(body)))
    return render_document(raw, cid_url=lambda c: f"/cid/{c}", **kw)


def test_dangerous_markup_is_removed() -> None:
    doc = _render(NASTY)
    for bad in ("<script", "alert(1)", "onclick", "<iframe", "<form", "refresh", "secret comment",
                "file:///"):  # fmt: skip
        assert bad not in doc
    assert 'href="https://ok.example"' in doc
    assert 'target="_blank"' in doc and "noopener" in doc


def test_layout_is_kept() -> None:
    doc = _render(NASTY)
    assert ".x{color:red}" in doc  # the sender's own styles
    assert 'bgcolor="#eeeeee"' in doc


def test_remote_images_blocked_until_allowed() -> None:
    blocked = _render(NASTY)
    assert count_remote_images(blocked) == 1
    assert 'data-blocked-src="https://tracker.example/pixel.gif"' in blocked
    assert BLANK_GIF in blocked
    allowed = _render(NASTY, images=True)
    assert count_remote_images(allowed) == 0
    assert 'src="https://tracker.example/pixel.gif"' in allowed


def test_inline_images_use_local_url() -> None:
    assert 'src="/cid/logo@x"' in _render(NASTY)


def test_plain_text_is_escaped_and_linkified() -> None:
    raw = message(plain("1 < 2 & see https://example.com/a?b=1"))
    doc = render_document(raw)
    assert "1 &lt; 2 &amp; see" in doc
    assert '<a href="https://example.com/a?b=1"' in doc


def test_csp_blocks_scripts_and_network() -> None:
    csp = content_security_policy(False, "http://localhost:8000")
    assert "default-src 'none'" in csp
    assert "script-src" not in csp  # falls back to default-src 'none'
    assert "https:" not in csp
    assert "https:" in content_security_policy(True, "http://localhost:8000")
