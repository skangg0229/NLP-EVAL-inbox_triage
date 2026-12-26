"""Tests for MIME decoding, HTML conversion, and quote/signature stripping."""

from synthetic import attachment, html, message, multipart, plain

from inbox_triage.parsing import (
    clean_body,
    decode_header_value,
    extract_bodies,
    html_to_text,
    parse_message,
    preview,
    strip_quoted_text,
    strip_signature,
)

# ------------------------------------------------------------------------------ MIME


def test_single_plain_part() -> None:
    email = parse_message(message(plain("Can you send the slides?\n\nThanks")))
    assert email.body_text == "Can you send the slides?\n\nThanks"


def test_prefers_html_in_multipart_alternative() -> None:
    payload = multipart("alternative", plain("plain version"), html("<p>html version</p>"))
    assert parse_message(message(payload)).body_text == "html version"


def test_falls_back_to_plain_when_html_is_empty() -> None:
    payload = multipart("alternative", plain("real text"), html("<div>   </div>"))
    assert parse_message(message(payload)).body_text == "real text"


def test_nested_multipart_skips_attachments() -> None:
    payload = multipart(
        "mixed",
        multipart("alternative", plain("See attached."), html("<p>See attached.</p>")),
        attachment(),
    )
    plain_body, html_body = extract_bodies(payload)
    assert plain_body == "See attached."
    assert html_body == "<p>See attached.</p>"


def test_latin1_charset() -> None:
    email = parse_message(message(plain("Un café à midi ?", charset="iso-8859-1")))
    assert email.body_text == "Un café à midi ?"


def test_unknown_charset_falls_back_to_utf8() -> None:
    part = plain("naïve")
    part["headers"] = [{"name": "Content-Type", "value": 'text/plain; charset="x-made-up"'}]
    assert parse_message(message(part)).body_text == "naïve"


def test_encoded_word_subject() -> None:
    assert decode_header_value("=?UTF-8?B?Q2Fmw6kgdG9tb3Jyb3c/?=") == "Café tomorrow?"
    assert decode_header_value("=?ISO-8859-1?Q?R=E9union?= at 3") == "Réunion at 3"


def test_empty_message() -> None:
    email = parse_message(message({"mimeType": "text/plain", "headers": [], "body": {"size": 0}}))
    assert email.body_text == ""


# --------------------------------------------------------------------------- headers


def test_addresses_date_labels_snippet() -> None:
    email = parse_message(
        message(
            plain("hi"),
            cc="Bob <bob@example.com>, carol@example.com",
            labels=("INBOX", "CATEGORY_UPDATES"),
            snippet="Tom &amp; Jerry&#39;s",
        )
    )
    assert email.sender == "Alice Example <Alice@Example.com>"
    assert email.sender_email == "alice@example.com"
    assert email.recipients == ["Me <me@example.com>", "Bob <bob@example.com>", "carol@example.com"]
    assert email.date == "2027-01-01T00:00:00+00:00"
    assert email.gmail_labels == ["INBOX", "CATEGORY_UPDATES"]
    assert email.snippet == "Tom & Jerry's"


def test_sender_name_with_comma_round_trips() -> None:
    from email.utils import parseaddr

    email = parse_message(message(plain("hi"), sender='"Uni, Grad School" <info@uni.example>'))
    assert email.sender == '"Uni, Grad School" <info@uni.example>'
    assert parseaddr(email.sender) == ("Uni, Grad School", "info@uni.example")


def test_non_ascii_sender_name_stays_readable() -> None:
    email = parse_message(message(plain("hi"), sender="=?UTF-8?B?7Lm07Lm07Jik7Y6Y7J20?= <a@b.kr>"))
    assert email.sender == "카카오페이 <a@b.kr>"


# ------------------------------------------------------------------------ HTML → text


def test_html_structure_becomes_lines() -> None:
    text = html_to_text(
        "<html><head><title>x</title><style>p{color:red}</style></head><body>"
        "<p>Hi <b>Sam</b>,</p><p>Line one<br>Line two</p>"
        "<ul><li>Apples</li><li>Pears</li></ul><script>alert(1)</script></body></html>"
    )
    assert text == "Hi Sam,\n\nLine one\nLine two\n\n- Apples\n\n- Pears"


def test_html_table_cells_are_separated() -> None:
    text = html_to_text("<table><tr><td>Date</td><td>Jan 8</td></tr></table>")
    assert text == "Date Jan 8"


def test_hidden_preheader_removed() -> None:
    text = html_to_text(
        '<div style="display: none; max-height:0; overflow:hidden">We found 2 rentals.</div>'
        '<span style="mso-hide:all">x</span><p>We found 2 rentals.</p>'
    )
    assert text == "We found 2 rentals."


def test_invisible_padding_and_nbsp_removed() -> None:
    text = html_to_text("<div>Sale&nbsp;ends\u200c\u034f soon</div>")
    assert text == "Sale ends soon"


def test_gmail_reply_quote_removed() -> None:
    text = html_to_text(
        '<div dir="ltr">Sounds good, see you then!</div><br>'
        '<div class="gmail_quote"><div dir="ltr" class="gmail_attr">'
        "On Mon, Jan 4, 2027 at 9:00 AM Alice &lt;alice@example.com&gt; wrote:<br></div>"
        '<blockquote class="gmail_quote">Lunch at noon?</blockquote></div>'
    )
    assert text == "Sounds good, see you then!"


def test_gmail_forward_is_kept() -> None:
    text = html_to_text(
        '<div dir="ltr">FYI</div><div class="gmail_quote"><div dir="ltr" class="gmail_attr">'
        "---------- Forwarded message ---------<br>From: Bob &lt;bob@example.com&gt;<br></div>"
        "<div>The lease renewal is due Friday.</div></div>"
    )
    assert "FYI" in text
    assert "The lease renewal is due Friday." in text


def test_apple_mail_cite_removed() -> None:
    text = html_to_text('<div>Yes!</div><blockquote type="cite">Are you coming?</blockquote>')
    assert text == "Yes!"


def test_outlook_reply_removed() -> None:
    text = html_to_text(
        "<div>Approved.</div><div id='appendonsend'></div><hr>"
        "<div id='divRplyFwdMsg'><b>From:</b> Dana</div><div>Please approve the budget.</div>"
    )
    assert text == "Approved."


def test_ordinary_blockquote_in_newsletter_is_kept() -> None:
    text = html_to_text("<p>Quote of the week:</p><blockquote>Stay curious.</blockquote>")
    assert "Stay curious." in text


# --------------------------------------------------------------- quotes in plain text


def test_on_wrote_single_line() -> None:
    text = "Works for me.\n\nOn Tue, Jan 5, 2027 at 3:12 PM Bob <bob@example.com> wrote:\n> Friday?"
    assert strip_quoted_text(text) == "Works for me."


def test_on_wrote_wrapped_over_two_lines() -> None:
    text = (
        "Works for me.\n\nOn Tue, Jan 5, 2027 at 3:12 PM Robert Longname <\n"
        "robert.longname@example.com> wrote:\n\n> Friday?"
    )
    assert strip_quoted_text(text) == "Works for me."


def test_inline_angle_quotes_removed() -> None:
    text = "> Can you make it?\nYes.\n> And bring snacks?\nSure."
    assert strip_quoted_text(text) == "Yes.\nSure."


def test_outlook_original_message() -> None:
    text = "Thanks!\n\n-----Original Message-----\nFrom: Dana\nSent: Monday\nOld text"
    assert strip_quoted_text(text) == "Thanks!"


def test_outlook_header_block_with_rule() -> None:
    text = (
        "See below.\n________________________________\n"
        "From: Dana <dana@example.com>\nSent: Monday, January 4, 2027 9:00 AM\n"
        "To: Me\nSubject: Budget\n\nOld text"
    )
    assert strip_quoted_text(text) == "See below."


def test_plain_forward_is_kept() -> None:
    text = (
        "Look at this.\n\n---------- Forwarded message ---------\n"
        "From: Bob <bob@example.com>\nDate: Mon, Jan 4, 2027\nSubject: Lease\nTo: Me\n\n"
        "The lease renewal is due Friday."
    )
    assert "The lease renewal is due Friday." in strip_quoted_text(text)


def test_line_mentioning_wrote_is_not_cut() -> None:
    text = "On reflection, I think Sam wrote a great essay."
    assert strip_quoted_text(text) == text


# ---------------------------------------------------------------------- signatures


def test_signature_delimiter() -> None:
    assert strip_signature("See you at 5.\n-- \nAlice\nCEO, Example Inc.") == "See you at 5."


def test_mobile_signature() -> None:
    assert strip_signature("On my way.\n\nSent from my iPhone") == "On my way."
    assert strip_signature("Ok\nGet Outlook for iOS") == "Ok"


def test_clean_body_combines_everything() -> None:
    body = clean_body(
        plain=None,
        html_body=(
            "<div>Can you review the draft by Friday?</div>"
            '<div class="gmail_signature">Alice | Example Lab</div>'
            '<div class="gmail_quote"><div class="gmail_attr">On Mon Bob wrote:</div>'
            '<blockquote class="gmail_quote">old</blockquote></div>'
        ),
    )
    assert body == "Can you review the draft by Friday?"


# --------------------------------------------------------------------------- preview


def test_preview_is_single_line_and_truncated() -> None:
    text = "word " * 100
    out = preview(text)
    assert "\n" not in out
    assert len(out) == 100
    assert out.endswith("…")
    assert preview("short\ntext") == "short text"
