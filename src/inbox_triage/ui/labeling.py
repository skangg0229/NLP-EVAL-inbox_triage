"""Labeling mode: unlabeled emails one at a time, with keyboard shortcuts.

Keys: ``1``-``9`` pick a category, ``S`` skips, ``U`` undoes the last label.

Re-label mode (sidebar) shows test emails you labeled at least a week ago, without your earlier
label, and records the new label separately for the self-agreement check.

The LLM's suggestion is hidden by default: seeing it nudges you toward agreeing with the model,
which would inflate the model's measured accuracy. It is never shown for test-split emails.
"""

from __future__ import annotations

import time

import streamlit as st

from inbox_triage import db
from inbox_triage.labels import (
    assign_split,
    delete_label,
    label_counts,
    labeling_queue,
    relabel_candidates,
    save_label,
    save_relabel,
)
from inbox_triage.ui.common import (
    body_markdown,
    choose_predictor,
    display_name,
    get_config,
    get_conn,
    local_time,
    md_escape,
)

# Clicks the button whose label starts with "[<key>]" when that key is pressed.
KEYBOARD_JS = """
<script>
if (!window.__triageKeys) {
  window.__triageKeys = true;
  document.addEventListener('keydown', (e) => {
    const tag = (e.target.tagName || '').toUpperCase();
    if (tag === 'INPUT' || tag === 'TEXTAREA' || e.metaKey || e.ctrlKey || e.altKey) return;
    const key = '[' + e.key.toUpperCase() + ']';
    const button = Array.from(document.querySelectorAll('button'))
      .find((b) => b.innerText.trim().startsWith(key));
    if (button) { e.preventDefault(); button.click(); }
  });
}
</script>
"""


def pick_current(queue: list[str], current: str | None) -> str:
    """The email to show: keep the one on screen while it's still in the queue.

    The queue is re-sorted whenever new predictions arrive (e.g. while a classify run is going),
    so ``queue[0]`` can change between showing an email and clicking a button for it.
    """
    return current if current in queue else queue[0]


def _label(email_id: str, category: str, relabel: bool) -> None:
    """Button callback. ``email_id`` is bound when the button is drawn, so the label always goes
    to the email that was on screen, even if the queue changed before the click."""
    cfg = get_config()
    conn = get_conn()
    seconds = round(time.time() - st.session_state["lab_shown_at"], 1)
    if relabel:
        save_relabel(conn, email_id, category, seconds_spent=seconds)
        st.toast(f"Re-labeled: {display_name(category)}")
    else:
        saved_split = save_label(
            conn,
            email_id,
            category,
            seed=cfg.labeling.split_seed,
            ratios=cfg.labeling.split_ratios,
            source="labeling",
            seconds_spent=seconds,
        )
        st.session_state["lab_undo"].append(email_id)
        st.session_state["lab_session_count"] += 1
        st.toast(f"{display_name(category)} · {saved_split} split")
    st.session_state["lab_current"] = None


def _skip(email_id: str) -> None:
    st.session_state["lab_skipped"].add(email_id)
    st.session_state["lab_current"] = None


def _state() -> dict:
    """Per-browser-session labeling state."""
    defaults = {
        "skipped": set(),
        "undo": [],
        "current": None,
        "shown_at": time.time(),
        "session_start": time.time(),
        "session_count": 0,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(f"lab_{k}", v)
    return {k: st.session_state[f"lab_{k}"] for k in defaults}


def _set(key: str, value: object) -> None:
    st.session_state[f"lab_{key}"] = value


def _sidebar(conn, state: dict) -> None:
    counts = label_counts(conn)
    total = sum(sum(c.values()) for c in counts.values())
    st.sidebar.metric("Labeled in total", total)
    for split in ("train", "val", "test"):
        st.sidebar.caption(f"{split}: {sum(counts[split].values())}")
    n = state["session_count"]
    minutes = (time.time() - state["session_start"]) / 60
    if n:
        st.sidebar.metric("This session", f"{n} labels", f"{n / max(minutes, 1e-9):.1f} per minute")


def page() -> None:
    """The labeling page."""
    cfg = get_config()
    conn = get_conn()
    state = _state()
    st.title("🏷️ Labeling")
    predictor = choose_predictor(conn)
    show_suggestion = st.sidebar.toggle(
        "Show LLM suggestion",
        value=cfg.labeling.show_llm_suggestion,
        help="Off by default: seeing the model's guess biases labels toward it. "
        "Never shown for test-set emails.",
    )
    relabel = st.sidebar.toggle(
        "Re-label mode (self-agreement)",
        help=f"Blindly re-label up to {cfg.labeling.relabel_count} test emails you labeled at "
        f"least {cfg.labeling.relabel_min_age_days:g} days ago. Your earlier label is hidden "
        "and kept; run `uv run evals/self_agreement.py` afterwards.",
    )
    _sidebar(conn, state)

    categories = list(cfg.categories)
    lab = cfg.labeling
    if relabel:
        show_suggestion = False
        queue = relabel_candidates(
            conn, lab.relabel_count, lab.relabel_min_age_days, lab.split_seed
        )
    else:
        queue = labeling_queue(conn, lab.split_seed, predictor)
    queue = [i for i in queue if i not in state["skipped"]]
    st.html(KEYBOARD_JS, unsafe_allow_javascript=True)

    if not relabel and st.button("[U] Undo last", disabled=not state["undo"]):
        last = state["undo"].pop()
        delete_label(conn, last)
        _set("session_count", max(0, state["session_count"] - 1))
        _set("current", None)
        st.rerun()

    if not queue:
        if relabel:
            st.info("No emails to re-label right now: either the target is reached or no test "
                    f"labels are {lab.relabel_min_age_days:g}+ days old yet.")  # fmt: skip
            return
        st.success("Everything is labeled (or skipped). Nice work!")
        if state["skipped"] and st.button("Bring back skipped emails"):
            _set("skipped", set())
            st.rerun()
        return

    email_id = pick_current(queue, state["current"])
    if state["current"] != email_id:
        _set("current", email_id)
        _set("shown_at", time.time())
    email = db.get_email(conn, email_id)
    assert email is not None
    noun = "emails left to re-label" if relabel else "unlabeled emails in the queue"
    st.caption(f"{len(queue)} {noun}")

    with st.container(border=True):
        st.subheader(md_escape(email["subject"] or "(no subject)"))
        st.caption(
            f"From {md_escape(email['sender'])} · {local_time(email['date'], '%a %b %d %Y, %H:%M')}"
        )
        thread = db.get_thread(conn, email["thread_id"])
        if len(thread) > 1:
            st.caption(f"Part of a thread with {len(thread)} messages")
        with st.container(height=380, border=False):
            st.markdown(body_markdown(email["body_text"]))

    split = assign_split(email["thread_id"], cfg.labeling.split_seed, cfg.labeling.split_ratios)
    if show_suggestion and predictor and split != "test":
        pred = conn.execute(
            "SELECT category, reason FROM predictions WHERE email_id = ? AND source = ? "
            "AND model_name = ? AND prompt_version = ?",
            (email_id, *predictor),
        ).fetchone()
        if pred:
            reason = md_escape(pred["reason"] or "")
            st.info(f"LLM suggests **{display_name(pred['category'])}** — {reason}")

    columns = st.columns(len(categories) + 1)
    for i, (col, category) in enumerate(zip(columns, categories, strict=False), start=1):
        col.button(f"[{i}] {display_name(category)}", use_container_width=True,
                   help=cfg.categories[category], key=f"lab_btn_{category}",
                   on_click=_label, args=(email_id, category, relabel))  # fmt: skip
    columns[-1].button("[S] Skip", use_container_width=True, on_click=_skip, args=(email_id,))

    with st.expander("Category definitions"):
        for i, (name, desc) in enumerate(cfg.categories.items(), start=1):
            st.markdown(f"**[{i}] {display_name(name)}** — {md_escape(desc)}")
        for rule in cfg.triage_rules:
            st.markdown(f"- {md_escape(' '.join(rule.split()))}")
