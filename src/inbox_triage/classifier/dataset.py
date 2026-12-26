"""Build training data for the encoder classifier.

Two modes (Phase 5 of the plan):

* **supervised** – only your hand labels.
* **distilled** – hand labels plus the LLM's labels ("teacher" labels) for emails you haven't
  labeled. Hand labels always win for an email that has both.

Leakage rules:

* Every email's split comes from its thread (see ``labels.assign_split``), whether it has a
  hand label or only a teacher label. **Test-split threads are never used for training**,
  even when only the LLM labeled them.
* Validation (for early stopping) uses hand-labeled val emails. If there are fewer than
  ``classifier.min_hand_val`` of those, teacher-labeled val emails are added and the report
  says so.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from inbox_triage.config import Config
from inbox_triage.evaluation.harness import data_version
from inbox_triage.labels import assign_split

Mode = Literal["supervised", "distilled"]


@dataclass(frozen=True)
class Example:
    """One training/validation example."""

    email_id: str
    text: str
    label: str
    split: str  # train | val
    origin: str  # hand | teacher


@dataclass
class DatasetSplits:
    """Train and validation examples plus provenance for the model card."""

    train: list[Example]
    val: list[Example]
    val_source: str  # "hand", "hand+teacher" or "teacher"
    data_version: str

    def summary(self) -> str:
        """Counts by split, origin and label."""
        lines = []
        for name, examples in (("train", self.train), ("val", self.val)):
            origins = Counter(e.origin for e in examples)
            labels = Counter(e.label for e in examples)
            lines.append(
                f"{name}: {len(examples)} ({', '.join(f'{k} {v}' for k, v in origins.items())}) · "
                + ", ".join(f"{k} {v}" for k, v in labels.most_common())
            )
        lines.append(f"validation labels from: {self.val_source}")
        return "\n".join(lines)


def email_text(sender: str, subject: str, body: str, max_body_chars: int) -> str:
    """The classifier's input: sender, subject and the start of the cleaned body."""
    return f"From: {sender}\nSubject: {subject}\n\n{body[:max_body_chars]}"


def build_splits(
    conn: sqlite3.Connection,
    cfg: Config,
    mode: Mode,
    teacher: tuple[str, str, str] | None = None,
) -> DatasetSplits:
    """Assemble train/val examples. ``teacher`` = ``(source, model, prompt)`` (distilled mode)."""
    if mode == "distilled" and teacher is None:
        raise ValueError("distilled mode needs a teacher predictor")
    lab = cfg.labeling
    max_chars = cfg.classifier.max_body_chars
    rows = conn.execute(
        "SELECT id, thread_id, sender, subject, body_text FROM emails "
        "WHERE gmail_labels NOT LIKE '%\"SENT\"%'"
    ).fetchall()
    emails = {r["id"]: r for r in rows}

    hand = {r["email_id"]: r["category"] for r in conn.execute("SELECT * FROM labels")}
    teacher_labels: dict[str, str] = {}
    if mode == "distilled" and teacher is not None:
        teacher_labels = {
            r["email_id"]: r["category"]
            for r in conn.execute(
                "SELECT email_id, category FROM predictions WHERE source = ? AND model_name = ? "
                "AND prompt_version = ? AND valid = 1",
                teacher,
            )
        }

    hand_examples: list[Example] = []
    teacher_examples: list[Example] = []
    for email_id, row in emails.items():
        split = assign_split(row["thread_id"], lab.split_seed, lab.split_ratios)
        if split == "test":
            continue  # never train or early-stop on test threads
        text = email_text(row["sender"], row["subject"], row["body_text"], max_chars)
        if email_id in hand:
            hand_examples.append(Example(email_id, text, hand[email_id], split, "hand"))
        elif email_id in teacher_labels:
            teacher_examples.append(
                Example(email_id, text, teacher_labels[email_id], split, "teacher")
            )

    train = [e for e in hand_examples + teacher_examples if e.split == "train"]
    hand_val = [e for e in hand_examples if e.split == "val"]
    if len(hand_val) >= cfg.classifier.min_hand_val or mode == "supervised":
        val, val_source = hand_val, "hand"
    else:
        val = hand_val + [e for e in teacher_examples if e.split == "val"]
        val_source = "hand+teacher" if hand_val else "teacher"
    version = data_version({e.email_id: f"{e.origin}:{e.label}" for e in train + val})
    return DatasetSplits(train, val, val_source, version)
