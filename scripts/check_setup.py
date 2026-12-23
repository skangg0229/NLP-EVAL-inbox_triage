"""Sanity-check the local environment before running the pipeline.

Usage:
    uv run scripts/check_setup.py

Each check prints PASS, WARN or FAIL. The script exits with code 1 if any check fails;
warnings are for things that only later phases need.
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ValidationError

from inbox_triage.config import PROJECT_ROOT, Config, load_config

Status = Literal["PASS", "WARN", "FAIL"]


@dataclass
class CheckResult:
    """Outcome of one check."""

    status: Status
    message: str


class _Probe(BaseModel):
    """Tiny schema used to confirm the model can return structured JSON."""

    category: Literal["needs_action", "low_priority"]
    confidence: float


def check_python() -> CheckResult:
    """Python must be 3.11 or newer."""
    version = sys.version.split()[0]
    if sys.version_info >= (3, 11):  # noqa: UP036 - script may be run outside uv
        return CheckResult("PASS", f"Python {version}")
    return CheckResult("FAIL", f"Python {version}; 3.11+ required")


def check_mps() -> CheckResult:
    """PyTorch must see the Apple GPU (MPS) and run a small computation on it."""
    import torch

    if not torch.backends.mps.is_built():
        return CheckResult("FAIL", f"torch {torch.__version__} was built without MPS support")
    if not torch.backends.mps.is_available():
        return CheckResult("FAIL", "MPS built but unavailable (needs macOS 12.3+, Apple Silicon)")
    x = torch.ones(256, 256, device="mps")
    total = (x @ x).sum().item()
    if total != 256**3:
        return CheckResult("FAIL", f"MPS matmul returned {total}, expected {256**3}")
    return CheckResult("PASS", f"torch {torch.__version__}, MPS device works")


def _normalize_tag(name: str) -> str:
    """Ollama treats a model name without a tag as ``<name>:latest``."""
    return name if ":" in name else f"{name}:latest"


def check_ollama(cfg: Config) -> CheckResult:
    """The Ollama server must be running and have the configured model pulled."""
    import ollama

    client = ollama.Client(host=cfg.llm.host)
    try:
        installed = {m.model for m in client.list().models}
    except Exception as exc:  # connection refused, timeouts, etc.
        return CheckResult(
            "FAIL",
            f"cannot reach Ollama at {cfg.llm.host} ({type(exc).__name__}). "
            "Install it and start the server (see README, step 2).",
        )
    wanted = _normalize_tag(cfg.llm.model)
    if wanted not in installed:
        have = ", ".join(sorted(installed)) or "none"
        return CheckResult(
            "FAIL", f"model {wanted} not pulled (have: {have}). Run: ollama pull {wanted}"
        )
    return CheckResult("PASS", f"Ollama running at {cfg.llm.host}, model {wanted} available")


def check_structured_output(cfg: Config) -> CheckResult:
    """The model must return JSON that validates against a Pydantic schema."""
    import ollama

    client = ollama.Client(host=cfg.llm.host)
    prompt = (
        "Classify this email. Subject: 'Please sign the lease by Friday'. "
        "Return JSON with fields category and confidence."
    )
    start = time.perf_counter()
    response = client.chat(
        model=cfg.llm.model,
        messages=[{"role": "user", "content": prompt}],
        format=_Probe.model_json_schema() if cfg.llm.structured_output else "json",
        think=cfg.llm.think,
        options={"temperature": cfg.llm.temperature, "num_predict": cfg.llm.num_predict},
    )
    seconds = time.perf_counter() - start
    content = response.message.content or ""
    try:
        probe = _Probe.model_validate_json(content)
    except ValidationError as exc:
        return CheckResult(
            "FAIL", f"invalid JSON from model: {content[:100]!r} ({exc.error_count()} errors)"
        )
    return CheckResult(
        "PASS",
        f"valid JSON in {seconds:.1f}s (includes model load on first run): "
        f"category={probe.category}",
    )


def check_gitignore(cfg: Config) -> CheckResult:
    """Secrets and private data must be ignored by git."""
    must_ignore = [
        cfg.paths.gmail_credentials,
        cfg.paths.gmail_token,
        cfg.paths.db_path,
        cfg.paths.models_dir / "example.bin",
        cfg.paths.reports_dir / "example_report.md",
    ]
    not_ignored = []
    for path in must_ignore:
        result = subprocess.run(
            ["git", "check-ignore", "--quiet", str(path)],
            cwd=PROJECT_ROOT,
            capture_output=True,
        )
        if result.returncode != 0:
            not_ignored.append(str(path))
    if not_ignored:
        return CheckResult("FAIL", f"NOT gitignored: {', '.join(not_ignored)}")
    return CheckResult("PASS", f"{len(must_ignore)} secret/data paths are gitignored")


def check_gmail_credentials(cfg: Config) -> CheckResult:
    """``credentials.json`` is needed from Phase 1 on, so its absence is only a warning."""
    path = cfg.resolve(cfg.paths.gmail_credentials)
    if path.exists():
        return CheckResult("PASS", f"{cfg.paths.gmail_credentials} found")
    return CheckResult(
        "WARN", f"{cfg.paths.gmail_credentials} not found (needed for Phase 1; see README, step 3)"
    )


def run_check(name: str, fn: Callable[[], CheckResult]) -> CheckResult:
    """Run one check, turning unexpected exceptions into a FAIL instead of a crash."""
    try:
        result = fn()
    except Exception as exc:
        result = CheckResult("FAIL", f"{type(exc).__name__}: {str(exc)[:200]}")
    print(f"[{result.status}] {name}: {result.message}")
    return result


def main() -> int:
    """Run all checks and return the process exit code."""
    results = [run_check("python", check_python)]

    try:
        cfg = load_config()
        print(f"[PASS] config: config.yaml is valid (model {cfg.llm.model})")
    except Exception as exc:
        print(f"[FAIL] config: {type(exc).__name__}: {str(exc)[:300]}")
        return 1

    results.append(run_check("gitignore", lambda: check_gitignore(cfg)))
    results.append(run_check("mps", check_mps))
    ollama_ok = run_check("ollama", lambda: check_ollama(cfg))
    results.append(ollama_ok)
    if ollama_ok.status == "PASS":
        results.append(run_check("llm-json", lambda: check_structured_output(cfg)))
    else:
        print("[SKIP] llm-json: needs Ollama")
    results.append(run_check("gmail-credentials", lambda: check_gmail_credentials(cfg)))

    failed = sum(r.status == "FAIL" for r in results)
    warned = sum(r.status == "WARN" for r in results)
    print()
    if failed:
        print(f"Setup incomplete: {failed} failed, {warned} warning(s).")
        return 1
    print(f"Setup OK ({warned} warning(s)).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
