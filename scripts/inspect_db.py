"""Look at what's in the local email database.

Usage:
    uv run scripts/inspect_db.py                 # latest emails, one line each (bodies truncated)
    uv run scripts/inspect_db.py --stats         # inbox profile: tabs, senders, threads, lengths
    uv run scripts/inspect_db.py --id MSG_ID     # one email's full cleaned text
    uv run scripts/inspect_db.py --thread THREAD_ID   # a whole thread, oldest first

Everything runs locally against data/inbox.db.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
from collections import Counter

from inbox_triage import db
from inbox_triage.config import load_config
from inbox_triage.parsing import get_header, preview

GMAIL_TABS = {
    "CATEGORY_PERSONAL": "Primary",
    "CATEGORY_PROMOTIONS": "Promotions",
    "CATEGORY_SOCIAL": "Social",
    "CATEGORY_UPDATES": "Updates",
    "CATEGORY_FORUMS": "Forums",
}


def _labels(row: sqlite3.Row) -> list[str]:
    return json.loads(row["gmail_labels"])


def show_latest(conn: sqlite3.Connection, n: int) -> None:
    """One line per recent inbox email: id, date, sender, subject, body preview."""
    rows = conn.execute(
        "SELECT * FROM emails WHERE gmail_labels LIKE '%\"INBOX\"%' ORDER BY date DESC LIMIT ?",
        (n,),
    ).fetchall()
    for r in rows:
        sender, subject = preview(r["sender"], 30), preview(r["subject"], 50)
        print(f"{r['id']}  {r['date'][:16]}  {sender:30}  {subject}")
        print(f"    {preview(r['body_text']) or '(empty body)'}")


def show_email(conn: sqlite3.Connection, email_id: str) -> int:
    """Print one email in full."""
    row = db.get_email(conn, email_id)
    if row is None:
        print(f"No email with id {email_id}", file=sys.stderr)
        return 1
    print(f"From:    {row['sender']}\nTo:      {', '.join(json.loads(row['recipients']))}")
    print(f"Date:    {row['date']}\nSubject: {row['subject']}\nLabels:  {', '.join(_labels(row))}")
    print(f"Thread:  {row['thread_id']}\n\n{row['body_text'] or '(empty body)'}")
    return 0


def show_thread(conn: sqlite3.Connection, thread_id: str) -> int:
    """Print a thread as a conversation."""
    rows = db.get_thread(conn, thread_id)
    if not rows:
        print(f"No thread with id {thread_id}", file=sys.stderr)
        return 1
    print(f"Subject: {rows[0]['subject']}  ({len(rows)} messages)\n")
    for r in rows:
        who = "ME" if "SENT" in _labels(r) else r["sender"]
        print(f"── {who}  ·  {r['date'][:16]}\n{r['body_text'] or '(empty body)'}\n")
    return 0


def _pct(part: int, whole: int) -> str:
    return f"{part:4d}  ({100 * part / whole:4.1f}%)" if whole else f"{part:4d}"


def show_stats(conn: sqlite3.Connection) -> None:
    """Profile the inbox to inform category and feature decisions."""
    rows = conn.execute("SELECT * FROM emails").fetchall()
    inbox = [r for r in rows if "INBOX" in _labels(r)]
    received = [r for r in inbox if "SENT" not in _labels(r)]
    n = len(inbox)
    print(
        f"Stored messages: {len(rows)}   inbox messages: {n}   "
        f"from you (in fetched threads): {sum('SENT' in _labels(r) for r in rows)}\n"
    )

    print("Gmail tab (inbox messages)")
    tabs = Counter(
        next((GMAIL_TABS[lbl] for lbl in _labels(r) if lbl in GMAIL_TABS), "No tab") for r in inbox
    )
    for tab, count in tabs.most_common():
        print(f"  {tab:12} {_pct(count, n)}")

    bulk = 0
    for r in received:
        headers = json.loads(r["raw_json"]).get("payload", {}).get("headers", [])
        bulk += bool(get_header(headers, "List-Unsubscribe"))
    noreply = sum(
        any(k in r["sender_email"] for k in ("noreply", "no-reply", "donotreply", "notification"))
        for r in received
    )
    print("\nAutomated-mail signals (received inbox messages)")
    print(f"  has List-Unsubscribe header  {_pct(bulk, len(received))}")
    print(f"  no-reply style sender        {_pct(noreply, len(received))}")

    thread_sizes = Counter(r["thread_id"] for r in rows)
    inbox_threads = {r["thread_id"] for r in inbox}
    buckets = Counter(
        "1" if (s := thread_sizes[t]) == 1 else "2" if s == 2 else "3-5" if s <= 5 else "6+"
        for t in inbox_threads
    )
    print(f"\nMessages per thread ({len(inbox_threads)} inbox threads)")
    for b in ("1", "2", "3-5", "6+"):
        print(f"  {b:4} {_pct(buckets[b], len(inbox_threads))}")

    print("\nTop sender domains (received inbox messages)")
    domains = Counter(r["sender_email"].rsplit("@", 1)[-1] for r in received if r["sender_email"])
    for domain, count in domains.most_common(15):
        print(f"  {count:4d}  {domain}")

    lengths = sorted(len(r["body_text"]) for r in inbox)
    if lengths:
        p90 = lengths[int(0.9 * (len(lengths) - 1))]
        print(
            f"\nCleaned body length (chars): median {statistics.median(lengths):.0f}, "
            f"p90 {p90}, max {lengths[-1]}, empty {sum(x == 0 for x in lengths)}"
        )


def main() -> int:
    """Parse arguments and dispatch."""
    parser = argparse.ArgumentParser(description="Inspect the local email database.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--stats", action="store_true", help="inbox profile")
    group.add_argument("--id", help="show one email in full")
    group.add_argument("--thread", help="show one thread in full")
    parser.add_argument("-n", type=int, default=20, help="how many latest emails to list")
    args = parser.parse_args()

    cfg = load_config()
    db_path = cfg.resolve(cfg.paths.db_path)
    if not db_path.exists():
        print("No database yet. Run: uv run scripts/fetch.py", file=sys.stderr)
        return 1
    with db.connect(db_path) as conn:
        if args.stats:
            show_stats(conn)
        elif args.id:
            return show_email(conn, args.id)
        elif args.thread:
            return show_thread(conn, args.thread)
        else:
            show_latest(conn, args.n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
