"""Load a trained classifier, predict categories, and store predictions like any other predictor."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import torch

from inbox_triage import db
from inbox_triage.classifier.dataset import email_text
from inbox_triage.classifier.train import pick_device
from inbox_triage.config import Config
from inbox_triage.schemas import fallback_calls


class TrainedClassifier:
    """A fine-tuned encoder saved by :func:`train_classifier`."""

    def __init__(self, model_dir: Path, device: str = "mps") -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_dir = model_dir
        self.metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.labels: list[str] = self.metadata["labels"]
        self.max_length: int = self.metadata["config"]["max_length"]
        self.device = pick_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()

    @property
    def name(self) -> str:
        """Model name used in the predictions table."""
        return self.metadata["name"]

    @torch.no_grad()
    def predict_proba(
        self, texts: list[str], batch_size: int = 32
    ) -> list[tuple[dict[str, float], float]]:
        """``({label: probability}, latency_ms)`` per text; latency is the batch time per email."""
        out: list[tuple[dict[str, float], float]] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            t0 = time.perf_counter()
            enc = self.tokenizer(chunk, truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)  # fmt: skip
            probs = torch.softmax(self.model(**enc).logits, dim=-1).tolist()
            per_email_ms = (time.perf_counter() - t0) * 1000 / len(chunk)
            out += [(dict(zip(self.labels, p, strict=True)), per_email_ms) for p in probs]
        return out

    def predict(self, texts: list[str], batch_size: int = 32) -> list[tuple[str, float, float]]:
        """``(label, probability, latency_ms)`` per text: the most likely label."""
        out = []
        for probs, ms in self.predict_proba(texts, batch_size):
            label = max(probs, key=probs.__getitem__)
            out.append((label, probs[label], ms))
        return out


def classify_all(conn: sqlite3.Connection, cfg: Config, clf: TrainedClassifier) -> int:
    """Predict every received email and store the results with ``source='classifier'``."""
    rows = conn.execute(
        "SELECT id, sender, subject, body_text FROM emails WHERE gmail_labels NOT LIKE '%\"SENT\"%'"
    ).fetchall()
    texts = [email_text(r["sender"], r["subject"], r["body_text"], cfg.classifier.max_body_chars)
             for r in rows]  # fmt: skip
    for row, (label, prob, ms) in zip(
        rows, clf.predict(texts, cfg.classifier.batch_size), strict=True
    ):
        db.save_prediction(
            conn,
            db.Prediction(
                email_id=row["id"],
                source="classifier",
                model_name=clf.name,
                category=label,
                confidence=prob,
                functions=fallback_calls(row["id"]),
                latency_ms=round(ms),
            ),
        )
    conn.commit()
    return len(rows)
