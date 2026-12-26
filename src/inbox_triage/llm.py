"""Prompted LLM triage via a local Ollama model.

One call per email: system prompt (categories, rules, display functions) + three synthetic
few-shot examples + the email. Output is constrained to the :class:`TriageOutput` JSON schema
and validated with Pydantic; on failure we retry once with the validation errors, then give up
and let the caller fall back to ``show_plain``.

Few-shot examples are synthetic on purpose: real emails could leak into the frozen test set.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from inbox_triage.config import Config
from inbox_triage.schemas import TriageOutput, make_triage_model

log = logging.getLogger(__name__)

SYSTEM_TEMPLATE = """\
You triage emails for one person, the inbox owner. For each email, decide its \
category and which display functions the app should use. Answer with JSON only.

## Categories (choose exactly one)
{categories}

## Rules
{rules}

## Fields
- reason: one short sentence explaining your decision. Write it first.
- category: one of the categories above.
- confidence: your confidence in the category, from 0.0 to 1.0.
- show_as_thread: true only if the email is part of a back-and-forth conversation between \
people (shown as chat bubbles). Automated emails are never threads.
- summary: a 1-2 sentence summary if the body is longer than about 80 words; otherwise null.
- events: events, appointments, reservations, trips or deadlines the owner is personally \
part of (booked, bought tickets for, invited to, or must meet), with a specific date. An \
announcement or listing of upcoming shows, games or concerts is not an event for the owner: []. \
Dates are YYYY-MM-DD, or YYYY-MM-DDTHH:MM when a time is given. \
Resolve relative dates ("this Friday") using the email's date and weekday. Set end and \
location to null unless the email states them. Do not create events for marketing offers or \
sale end dates. Otherwise [].
- action_items: concrete tasks the owner should do, with due_date (YYYY-MM-DD) if the email \
gives one, else null. Marketing calls to action are not tasks. Otherwise [].
"""

USER_TEMPLATE = """\
Date: {date}
From: {sender}
To: {recipients}
Subject: {subject}
Thread: message {position} of {thread_size}
{previous}Body:
\"\"\"
{body}
\"\"\""""


@dataclass(frozen=True)
class EmailInput:
    """The parts of an email the prompt uses."""

    sender: str
    recipients: list[str]
    subject: str
    date: datetime  # timezone-aware
    body: str
    position: int = 1
    thread_size: int = 1
    previous: list[tuple[str, str]] = field(default_factory=list)  # (sender, body), oldest first


# Synthetic few-shot examples (dates relative to Monday 2027-01-04).
_FEW_SHOT_DATE = datetime.fromisoformat("2027-01-04T09:12:00-08:00")
FEW_SHOTS: list[tuple[EmailInput, dict[str, Any]]] = [
    (
        EmailInput(
            sender="Jamie Lee <jamie.lee@example.com>",
            recipients=["me"],
            subject="dinner friday?",
            date=_FEW_SHOT_DATE,
            body="Hey! Are you free for dinner this Friday at 7 at Luigi's on Main St? "
            "Let me know by Wednesday so I can book a table.\n\nJamie",
        ),
        {
            "reason": "A friend writes to the owner personally and needs an answer by Wednesday.",
            "category": "important",
            "confidence": 0.9,
            "show_as_thread": False,
            "summary": None,
            "events": [
                {
                    "title": "Dinner with Jamie at Luigi's",
                    "start": "2027-01-08T19:00",
                    "end": None,
                    "location": "Luigi's, Main St",
                }
            ],
            "action_items": [
                {"task": "Reply to Jamie about Friday dinner", "due_date": "2027-01-06"}
            ],
        },
    ),
    (
        EmailInput(
            sender="ShopMart <deals@email.shopmart.example>",
            recipients=["me"],
            subject="FINAL HOURS: 40% off everything 🔥",
            date=_FEW_SHOT_DATE,
            body="Don't miss out! Our New Year sale ends tonight at midnight. Take 40% off "
            "sitewide plus free shipping on orders over $50. Shop women, men, kids and home. "
            "Use code NEWYEAR40 at checkout. Members earn double points on every purchase "
            "this week only. Shop now. Unsubscribe | Privacy policy",
        ),
        {
            "reason": "A retail promotion with urgent wording but nothing the owner must do.",
            "category": "promotions",
            "confidence": 0.97,
            "show_as_thread": False,
            "summary": "ShopMart's New Year sale offers 40% off sitewide until midnight tonight.",
            "events": [],
            "action_items": [],
        },
    ),
    (
        EmailInput(
            sender="Harbor Hall <news@harborhall.example>",
            recipients=["me"],
            subject="Just announced: The Lanterns, Sat Mar 13",
            date=_FEW_SHOT_DATE,
            body="The Lanterns are coming to Harbor Hall on Saturday, March 13. Doors at 7pm, "
            "show at 8pm. Presale starts this Thursday at 10am; general sale Friday at 10am. "
            "See the full spring lineup on our website. Unsubscribe",
        ),
        {
            "reason": "A venue announces a concert: event information, not a discount offer.",
            "category": "events",
            "confidence": 0.9,
            "show_as_thread": False,
            "summary": None,
            "events": [],
            "action_items": [],
        },
    ),
]


def format_date(dt: datetime) -> str:
    """E.g. ``Monday, 2027-01-04 09:12 (PST)``. The weekday helps resolve relative dates."""
    return f"{dt:%A, %Y-%m-%d %H:%M} ({dt.tzname()})"


def render_email(email: EmailInput, max_body_chars: int) -> str:
    """Render one email as the user message."""
    body = email.body.strip() or "(empty)"
    if len(body) > max_body_chars:
        body = body[:max_body_chars] + "\n[…truncated]"
    previous = ""
    if email.previous:
        lines = [
            f"- {sender}: {' '.join(text.split())[:400]}" for sender, text in email.previous[-3:]
        ]
        previous = "Earlier in this thread:\n" + "\n".join(lines) + "\n"
    return USER_TEMPLATE.format(
        date=format_date(email.date),
        sender=email.sender,
        recipients=", ".join(email.recipients) or "(none)",
        subject=email.subject or "(no subject)",
        position=email.position,
        thread_size=email.thread_size,
        previous=previous,
        body=body,
    )


def build_system_prompt(cfg: Config) -> str:
    """System prompt with the configured categories and rules."""
    categories = "\n".join(f"- {name}: {desc}" for name, desc in cfg.categories.items())
    rules = "\n".join(f"- {' '.join(rule.split())}" for rule in cfg.triage_rules) or "- (none)"
    return SYSTEM_TEMPLATE.format(categories=categories, rules=rules)


def few_shots_for(cfg: Config) -> list[tuple[EmailInput, dict[str, Any]]]:
    """Few-shot examples whose category exists in the current config."""
    usable = [(e, out) for e, out in FEW_SHOTS if out["category"] in cfg.categories]
    if len(usable) < len(FEW_SHOTS):
        log.warning("Skipping few-shot examples whose category is not in config.categories.")
    return usable


def build_messages(cfg: Config, email: EmailInput) -> list[dict[str, str]]:
    """Full chat: system prompt, few-shot pairs, then the email to triage."""
    messages = [{"role": "system", "content": build_system_prompt(cfg)}]
    for example, answer in few_shots_for(cfg):
        messages.append({"role": "user", "content": render_email(example, cfg.llm.max_body_chars)})
        messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
    messages.append({"role": "user", "content": render_email(email, cfg.llm.max_body_chars)})
    return messages


def prompt_id(cfg: Config) -> str:
    """``<prompt_version>-<hash>``: the hash changes whenever the rendered prompt changes,
    so results can't silently mix prompts even if the version label isn't bumped."""
    probe = EmailInput("x", [], "x", _FEW_SHOT_DATE, "x")
    rendered = json.dumps(build_messages(cfg, probe), sort_keys=True)
    digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:8]
    return f"{cfg.llm.prompt_version}-{digest}"


def _summarize_errors(exc: ValidationError, limit: int = 5) -> str:
    parts = [f"{'.'.join(map(str, e['loc'])) or 'root'}: {e['msg']}" for e in exc.errors()[:limit]]
    return "; ".join(parts)


@dataclass
class LLMResult:
    """Outcome of triaging one email."""

    output: TriageOutput | None  # None if every attempt failed validation
    attempts: int
    latency_ms: int
    prompt_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None  # last validation error, if any


class Triager:
    """Calls the local LLM and returns validated triage output."""

    def __init__(self, cfg: Config, client: Any | None = None) -> None:
        self.cfg = cfg
        self.model_cls = make_triage_model(list(cfg.categories))
        self.schema = self.model_cls.model_json_schema()
        self.prompt_id = prompt_id(cfg)
        if client is None:
            import ollama

            client = ollama.Client(host=cfg.llm.host, timeout=cfg.llm.timeout_s)
        self.client = client

    def _chat(self, messages: list[dict[str, str]]) -> Any:
        llm = self.cfg.llm
        return self.client.chat(
            model=llm.model,
            messages=messages,
            format=self.schema if llm.structured_output else "json",
            think=llm.think,
            options={
                "temperature": llm.temperature,
                "num_ctx": llm.num_ctx,
                "num_predict": llm.num_predict,
            },
        )

    def triage(self, email: EmailInput) -> LLMResult:
        """Triage one email, retrying with the validation error up to ``max_retries`` times."""
        messages = build_messages(self.cfg, email)
        start = time.perf_counter()
        prompt_tokens = output_tokens = 0
        error: str | None = None
        attempts = 0
        for attempts in range(1, self.cfg.llm.max_retries + 2):
            response = self._chat(messages)
            prompt_tokens += response.prompt_eval_count or 0
            output_tokens += response.eval_count or 0
            content = response.message.content or ""
            try:
                output = self.model_cls.model_validate_json(content)
            except ValidationError as exc:
                error = _summarize_errors(exc)
                log.info("Invalid output (attempt %d): %s", attempts, error)
                messages = [
                    *messages,
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"That JSON was invalid: {error}. "
                        "Return the corrected JSON only.",
                    },
                ]
                continue
            return LLMResult(
                output=output,
                attempts=attempts,
                latency_ms=round((time.perf_counter() - start) * 1000),
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                error=None,
            )
        return LLMResult(
            output=None,
            attempts=attempts,
            latency_ms=round((time.perf_counter() - start) * 1000),
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            error=error,
        )
