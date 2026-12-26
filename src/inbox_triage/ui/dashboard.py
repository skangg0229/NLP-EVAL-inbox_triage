"""Dashboard: the organized inbox, one tab per topic category, plus Schedule and To-dos.

Each email is rendered according to the display functions its predictor chose (summary,
events, action items, chat bubbles, plain text) and has a dropdown to correct its category.
Corrections are saved to the ``labels`` table as ground truth.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date

import streamlit as st

from inbox_triage import db
from inbox_triage.labels import all_labels, save_label, set_action_done
from inbox_triage.ui.common import (
    Predictor,
    body_markdown,
    choose_predictor,
    display_name,
    get_config,
    get_conn,
    local_time,
    md_escape,
    sender_name,
)

PAGE_SIZE = 30


def _save_correction(email_id: str, key: str) -> None:
    """Selectbox callback: store the chosen category as a label."""
    cfg = get_config()
    conn = get_conn()
    save_label(
        conn,
        email_id,
        st.session_state[key],
        seed=cfg.labeling.split_seed,
        ratios=cfg.labeling.split_ratios,
        source="dashboard",
    )
    st.toast(f"Saved: {display_name(st.session_state[key])}")


def _remember_tab(key: str, names: list[str]) -> None:
    """Tabs callback: store the selected tab's position for the next rerun."""
    st.session_state["dash_tab"] = names.index(st.session_state[key])


def _toggle_action(action_id: int, key: str) -> None:
    set_action_done(get_conn(), action_id, st.session_state[key])


def _render_thread(conn: sqlite3.Connection, thread_id: str) -> None:
    """Chat bubbles: the owner's messages on one side, everyone else on the other."""
    for msg in db.get_thread(conn, thread_id):
        mine = '"SENT"' in msg["gmail_labels"]
        with st.chat_message("user" if mine else "assistant"):
            st.caption(
                f"{'You' if mine else sender_name(msg['sender'])} · {local_time(msg['date'])}"
            )
            st.markdown(body_markdown(msg["body_text"][:2000]))


def _render_functions(conn: sqlite3.Connection, row: sqlite3.Row, actions: list) -> None:
    """Render one email according to its display functions."""
    calls = json.loads(row["functions_json"])
    names = {c["name"] for c in calls}
    for call in calls:
        args = call["args"]
        if call["name"] == "summarize":
            st.info(md_escape(args["summary"]), icon="📝")
        elif call["name"] == "add_to_schedule":
            where = f" · {md_escape(args['location'])}" if args.get("location") else ""
            until = f" → {args['end']}" if args.get("end") else ""
            st.markdown(f"📅 **{md_escape(args['title'])}** — {args['start']}{until}{where}")
    for action in actions:
        due = f" (due {action['due_date']})" if action["due_date"] else ""
        key = f"done_{action['id']}"
        st.checkbox(
            f"{action['task']}{due}",
            value=bool(action["done"]),
            key=key,
            on_change=_toggle_action,
            args=(action["id"], key),
        )
    if "show_as_thread" in names:
        _render_thread(conn, row["thread_id"])
    else:
        with st.container(height=260, border=True):
            st.markdown(body_markdown(row["body_text"]))


ROUTE_NOTES = {
    "classifier": "classifier only",
    "llm_extract": "classifier category, LLM details",
    "llm_decide": "classifier unsure, LLM decided",
    "llm_protect": "might be important, LLM decided",
}


def _predicted_by(row: sqlite3.Row) -> str:
    """Who made this prediction, e.g. "LLM" or "Hybrid (classifier only)"."""
    source = row["source"]
    if source != "hybrid":
        return {"llm": "LLM", "classifier": "Classifier"}.get(source, source.title())
    extra = json.loads(row["extra_json"] or "{}")
    note = ROUTE_NOTES.get(extra.get("route", ""), "")
    return f"Hybrid ({note})" if note else "Hybrid"


def _render_email(
    conn: sqlite3.Connection, row: sqlite3.Row, label: str | None, actions: list
) -> None:
    cfg = get_config()
    marker = "✅ " if label else ""
    calls = json.loads(row["functions_json"])
    badges = "".join(
        icon
        for icon, present in (
            ("📅", any(c["name"] == "add_to_schedule" for c in calls)),
            ("☑️", bool(actions)),
        )
        if present
    )
    badges = f" {badges}" if badges else ""
    confidence = f" · {row['confidence']:.0%}" if row["confidence"] is not None else ""
    who = md_escape(sender_name(row["sender"]))
    subject = md_escape(row["subject"] or "(no subject)")
    title = f"{marker}**{who}** — {subject}{badges} · {local_time(row['date'])}"
    with st.expander(title):
        meta = f"{_predicted_by(row)}: {display_name(row['category'])}{confidence}"
        if not row["valid"]:
            meta += " · ⚠️ invalid model output, showing fallback"
        if row["reason"]:
            meta += f" — {row['reason']}"
        st.caption(md_escape(meta))
        _render_functions(conn, row, actions)
        categories = list(cfg.categories)
        current = label or row["category"]
        key = f"fix_{row['email_id']}"
        st.selectbox(
            "Correct category" if not label else "Category (labeled)",
            categories,
            index=categories.index(current) if current in categories else 0,
            format_func=display_name,
            key=key,
            on_change=_save_correction,
            args=(row["email_id"], key),
        )


def _render_category(
    conn: sqlite3.Connection, rows: list, labels: dict, actions_by_email: dict, category: str
) -> None:
    if not rows:
        st.caption("Nothing here.")
        return
    shown_key = f"shown_{category}"
    shown = st.session_state.get(shown_key, PAGE_SIZE)
    for row in rows[:shown]:
        _render_email(
            conn, row, labels.get(row["email_id"]), actions_by_email.get(row["email_id"], [])
        )
    if len(rows) > shown:
        if st.button(f"Show more ({len(rows) - shown} left)", key=f"more_{category}"):
            st.session_state[shown_key] = shown + PAGE_SIZE
            st.rerun()


def _render_schedule(conn: sqlite3.Connection, predictor: Predictor, labels: dict) -> None:
    events = db.get_events(conn, *predictor)
    if st.toggle("Hide events from promotional emails", value=True):
        events = [e for e in events if labels.get(e["email_id"], e["category"]) != "promotions"]
    today = date.today().isoformat()
    upcoming = [e for e in events if e["start"][:10] >= today]
    past = [e for e in events if e["start"][:10] < today]
    if not events:
        st.caption("No events extracted.")
    for heading, group in (("Upcoming", upcoming), ("Past", past)):
        if not group:
            continue
        st.subheader(heading)
        for e in group:
            where = f" · {md_escape(e['location'])}" if e["location"] else ""
            st.markdown(
                f"**{e['start'].replace('T', ' ')}** — {md_escape(e['title'])}{where}  \n"
                f"<small>from {md_escape(sender_name(e['sender']))}: "
                f"{md_escape(e['subject'])}</small>",
                unsafe_allow_html=True,
            )


def _render_todos(conn: sqlite3.Connection, predictor: Predictor) -> None:
    items = db.get_action_items(conn, *predictor)
    if not items:
        st.caption("No action items extracted.")
    for a in items:
        due = f" — due {a['due_date']}" if a["due_date"] else ""
        key = f"todo_{a['id']}"
        st.checkbox(
            f"{a['task']}{due}",
            value=bool(a["done"]),
            key=key,
            on_change=_toggle_action,
            args=(a["id"], key),
            help=f"From {sender_name(a['sender'])}: {a['subject']}",
        )


def page() -> None:
    """The dashboard page."""
    cfg = get_config()
    conn = get_conn()
    st.title("📥 Inbox Triage")
    predictor = choose_predictor(conn)
    if predictor is None:
        st.warning("No predictions yet. Run `uv run scripts/classify.py` first.")
        return

    rows = db.get_predictions(conn, *predictor)
    labels = all_labels(conn)
    actions_by_email: dict[str, list] = {}
    for a in db.get_action_items(conn, *predictor):
        actions_by_email.setdefault(a["email_id"], []).append(a)

    by_category: dict[str, list] = {c: [] for c in cfg.categories}
    for row in rows:
        category = labels.get(row["email_id"], row["category"])
        by_category.setdefault(category, []).append(row)

    labeled = sum(1 for r in rows if r["email_id"] in labels)
    st.sidebar.metric("Emails", len(rows))
    st.sidebar.metric("Labeled by you", labeled)
    st.sidebar.caption("Your labels override the model's category on this page.")
    st.sidebar.caption("📅 has an event · ☑️ has a to-do")

    names = [f"{display_name(c)} ({len(by_category[c])})" for c in cfg.categories]
    names += ["📅 Schedule", "✅ To-dos"]
    # Remember the selected tab by position: labels contain counts, which change on every
    # correction, so the widget key includes the labels and `default` restores the position.
    selected = min(st.session_state.get("dash_tab", 0), len(names) - 1)
    tabs_key = "dash_tabs_" + "|".join(names)
    tabs = st.tabs(
        names,
        default=names[selected],
        key=tabs_key,
        on_change=_remember_tab,
        args=(tabs_key, names),
    )
    for tab, category in zip(tabs, cfg.categories, strict=False):
        with tab:
            _render_category(conn, by_category[category], labels, actions_by_email, category)
    with tabs[len(cfg.categories)]:
        _render_schedule(conn, predictor, labels)
    with tabs[len(cfg.categories) + 1]:
        _render_todos(conn, predictor)
