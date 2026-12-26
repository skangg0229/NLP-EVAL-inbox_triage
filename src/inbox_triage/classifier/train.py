"""Fine-tune a small encoder (DistilBERT-style) to predict the category, on the Apple GPU.

A plain PyTorch loop rather than ``transformers.Trainer`` so every step is visible:
tokenize → weighted cross-entropy → AdamW with linear warmup/decay → evaluate val macro-F1
after each epoch → keep the best weights → stop early when val stops improving.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from inbox_triage.classifier.dataset import DatasetSplits, Example
from inbox_triage.config import ClassifierConfig
from inbox_triage.evaluation.metrics import accuracy, macro_f1


def pick_device(name: str) -> torch.device:
    """Requested device if available (``mps`` = Apple GPU), else CPU."""
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Make shuffling and initialization reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(labels: list[str], label_list: list[str], scheme: str) -> torch.Tensor:
    """Per-class loss weights that up-weight rare classes (mean 1 over classes seen in training)."""
    counts = Counter(labels)
    weights = []
    for label in label_list:
        n = counts.get(label, 0)
        if scheme == "none" or n == 0:
            weights.append(1.0)
        elif scheme == "inverse":
            weights.append(1.0 / n)
        else:  # sqrt_inverse: softer, less noisy for very rare classes
            weights.append(1.0 / math.sqrt(n))
    w = torch.tensor(weights, dtype=torch.float)
    seen = torch.tensor([counts.get(lbl, 0) > 0 for lbl in label_list])
    if seen.any():
        w = w / w[seen].mean()
    return w


@dataclass
class EpochLog:
    """Metrics after one epoch."""

    epoch: int
    train_loss: float
    val_accuracy: float
    val_macro_f1: float
    seconds: float


@dataclass
class TrainResult:
    """What training produced; also written to ``metadata.json`` next to the weights."""

    name: str
    base_model: str
    labels: list[str]
    best_epoch: int
    best_val_macro_f1: float
    epochs: list[EpochLog] = field(default_factory=list)
    n_train: int = 0
    n_val: int = 0
    val_source: str = ""
    data_version: str = ""
    device: str = ""
    seconds: float = 0.0
    trained_at: str = ""
    config: dict = field(default_factory=dict)
    mode: str = ""


def _batches(
    examples: list[Example],
    tokenizer,
    label_index: dict[str, int],
    max_length: int,
    batch_size: int,
    teacher_weight: float,
    shuffle: bool,
) -> DataLoader:
    def collate(batch: list[Example]) -> dict[str, torch.Tensor]:
        enc = tokenizer(
            [e.text for e in batch],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([label_index[e.label] for e in batch])
        enc["sample_weight"] = torch.tensor(
            [1.0 if e.origin == "hand" else teacher_weight for e in batch]
        )
        return enc

    return DataLoader(examples, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def _predict_labels(
    model, loader: DataLoader, device: torch.device, labels: list[str]
) -> list[str]:
    model.eval()
    out: list[str] = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k not in ("labels", "sample_weight")}
        logits = model(**inputs).logits
        out.extend(labels[i] for i in logits.argmax(dim=-1).tolist())
    return out


def train_classifier(
    splits: DatasetSplits,
    labels: list[str],
    ccfg: ClassifierConfig,
    out_dir: Path,
    name: str,
    mode: str,
    log: Callable[[str], None] = print,
) -> TrainResult:
    """Fine-tune ``ccfg.base_model`` on ``splits`` and save the best epoch to ``out_dir``."""
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    if not splits.train:
        raise ValueError("No training examples.")
    if not splits.val:
        raise ValueError("No validation examples; label some emails in the val split first.")
    set_seed(ccfg.seed)
    device = pick_device(ccfg.device)
    label_index = {label: i for i, label in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(ccfg.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        ccfg.base_model,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id=label_index,
    ).to(device)

    train_loader = _batches(splits.train, tokenizer, label_index, ccfg.max_length,
                            ccfg.batch_size, ccfg.teacher_weight, shuffle=True)  # fmt: skip
    val_loader = _batches(splits.val, tokenizer, label_index, ccfg.max_length,
                          ccfg.batch_size, ccfg.teacher_weight, shuffle=False)  # fmt: skip
    weights = class_weights([e.label for e in splits.train], labels, ccfg.class_weighting)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device), reduction="none")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=ccfg.learning_rate, weight_decay=ccfg.weight_decay
    )
    total_steps = len(train_loader) * ccfg.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    val_true = [e.label for e in splits.val]
    result = TrainResult(
        name=name,
        base_model=ccfg.base_model,
        labels=labels,
        best_epoch=0,
        best_val_macro_f1=-1.0,
        n_train=len(splits.train),
        n_val=len(splits.val),
        val_source=splits.val_source,
        data_version=splits.data_version,
        device=str(device),
        config=ccfg.model_dump(),
        mode=mode,
    )
    best_state = None
    stale = 0
    start = time.perf_counter()
    for epoch in range(1, ccfg.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        losses = []
        for batch in train_loader:
            sample_weight = batch.pop("sample_weight").to(device)
            targets = batch.pop("labels").to(device)
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
            loss = (loss_fn(logits, targets) * sample_weight).sum() / sample_weight.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        val_pred = _predict_labels(model, val_loader, device, labels)
        entry = EpochLog(
            epoch=epoch,
            train_loss=float(np.mean(losses)),
            val_accuracy=accuracy(val_true, val_pred),
            val_macro_f1=macro_f1(val_true, val_pred, labels),
            seconds=time.perf_counter() - epoch_start,
        )
        result.epochs.append(entry)
        log(
            f"epoch {epoch}: loss {entry.train_loss:.4f} · val acc {entry.val_accuracy:.3f} · "
            f"val macro-F1 {entry.val_macro_f1:.3f} · {entry.seconds:.0f}s"
        )
        if entry.val_macro_f1 > result.best_val_macro_f1:
            result.best_val_macro_f1 = entry.val_macro_f1
            result.best_epoch = epoch
            best_state = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= ccfg.patience:
                log(f"early stopping: no improvement for {ccfg.patience} epochs")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    result.seconds = time.perf_counter() - start
    result.trained_at = datetime.now().astimezone().isoformat(timespec="seconds")
    (out_dir / "metadata.json").write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return result
