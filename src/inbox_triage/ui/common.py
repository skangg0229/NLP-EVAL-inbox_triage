"""Shared helpers for the Streamlit pages: config, DB connection, predictor choice, formatting."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from email.utils import parseaddr

import streamlit as st

from inbox_triage import db
from inbox_triage.config import Config, load_config
from inbox_triage.labels import list_predictors

Predictor = tuple[str, str, str]  # (source, model_name, prompt_version)

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|$<>~])")
# Web links in email text: kept clickable instead of escaped character by character.
_URL = re.compile(r"https?://[^\s<>\"'\])]+[^\s<>\"'\]).,;:!?]")


@st.cache_resource
def get_config() -> Config:
    """Load config once per server process."""
    return load_config()


def get_conn() -> sqlite3.Connection:
    """A fresh connection per script run (sqlite3 connections aren't shared across threads)."""
    cfg = get_config()
    return db.connect(cfg.resolve(cfg.paths.db_path))


_ACRONYMS = {"fyi": "FYI"}


def display_name(category: str) -> str:
    """``job_search`` → ``Job Search``; known acronyms stay upper-case (``fyi`` → ``FYI``)."""
    return " ".join(_ACRONYMS.get(w, w.capitalize()) for w in category.split("_"))


def md_escape(text: str) -> str:
    """Escape Markdown so subjects like "$50 off" or "*NEW*" render literally."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def md_escape_links(text: str) -> str:
    """Like :func:`md_escape`, but web links become clickable ``<https://…>`` autolinks."""
    out, last = [], 0
    for m in _URL.finditer(text):
        out += [md_escape(text[last : m.start()]), f"<{m.group(0)}>"]
        last = m.end()
    out.append(md_escape(text[last:]))
    return "".join(out)


def sender_name(sender: str) -> str:
    """``Jamie Lee <jamie@x.com>`` → ``Jamie Lee`` (or the address if there's no name)."""
    name, addr = parseaddr(sender)
    return name or addr or sender


def local_time(iso: str, fmt: str = "%b %d, %H:%M") -> str:
    """Format a stored UTC ISO timestamp in the machine's local time zone."""
    return datetime.fromisoformat(iso).astimezone().strftime(fmt)


def body_markdown(text: str) -> str:
    """Email text as escaped Markdown: each line is a line break; blank lines are collapsed."""
    if not text:
        return "_(empty body)_"
    paragraphs = [p.replace("\n", "  \n") for p in md_escape_links(text).split("\n\n")]
    return "  \n".join(paragraphs)


def predictor_label(p: Predictor, n: int | None = None) -> str:
    """Human-readable predictor name for the selector."""
    source, model, prompt_version = p
    prompt = f" · prompt {prompt_version}" if prompt_version else ""
    count = f" ({n} emails)" if n is not None else ""
    return f"{source} · {model}{prompt}{count}"


def choose_predictor(conn: sqlite3.Connection) -> Predictor | None:
    """Sidebar selector over every predictor with stored predictions.

    The options are the predictors alone, in a fixed order: email counts (shown in the label)
    change while a run is in progress, and changing options would reset the user's choice.
    The most recent run is selected the first time.
    """
    rows = list_predictors(conn)  # most recently used first
    if not rows:
        return None
    # Plain tuples: Streamlit copies widget options, and sqlite3.Row can't be copied.
    counts = {(r["source"], r["model_name"], r["prompt_version"]): r["n"] for r in rows}
    newest = next(iter(counts))
    options = sorted(counts)
    if st.session_state.get("predictor") not in counts:
        st.session_state["predictor"] = newest
    return st.sidebar.selectbox(
        "Predictions from",
        options,
        key="predictor",
        format_func=lambda p: predictor_label(p, counts.get(p)),
        help="Which model's predictions to show. New runs appear here automatically.",
    )
