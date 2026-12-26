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
    """``read_first`` → ``Read First``; known acronyms stay upper-case (``fyi`` → ``FYI``)."""
    return " ".join(_ACRONYMS.get(w, w.capitalize()) for w in category.split("_"))


def md_escape(text: str) -> str:
    """Escape Markdown so subjects like "$50 off" or "*NEW*" render literally."""
    return _MD_SPECIAL.sub(r"\\\1", text)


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
    paragraphs = [p.replace("\n", "  \n") for p in md_escape(text).split("\n\n")]
    return "  \n".join(paragraphs)


def predictor_label(p: tuple[str, str, str, int]) -> str:
    """Human-readable predictor name for the selector: (source, model, prompt, n)."""
    source, model, prompt_version, n = p
    prompt = f" · prompt {prompt_version}" if prompt_version else ""
    return f"{source} · {model}{prompt} ({n} emails)"


def choose_predictor(conn: sqlite3.Connection) -> Predictor | None:
    """Sidebar selector over every predictor with stored predictions (newest first)."""
    # Plain tuples: Streamlit copies widget options, and sqlite3.Row can't be copied.
    predictors = [
        (p["source"], p["model_name"], p["prompt_version"], p["n"]) for p in list_predictors(conn)
    ]
    if not predictors:
        return None
    source, model, prompt_version, _ = st.sidebar.selectbox(
        "Predictions from",
        predictors,
        format_func=predictor_label,
        help="Which model's predictions to show. New runs appear here automatically.",
    )
    return source, model, prompt_version
