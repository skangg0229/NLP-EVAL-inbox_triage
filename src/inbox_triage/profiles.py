"""One private profile per Google account: its own database and Gmail token.

The first account (the owner of ``paths.db_path``) keeps the configured paths, so the
command-line scripts keep working on it. Every other account gets ``data/profiles/<email>/``
with its own ``inbox.db`` and ``token.json``. Trained models are shared: a model holds no email,
and predictions (which do) live in each profile's database.

The web app remembers which profile is active in ``data/active_account``.
"""

from __future__ import annotations

import re
from pathlib import Path

from inbox_triage import db
from inbox_triage.config import Config

OWNER_KEY = "account_email"
_UNSAFE = re.compile(r"[^a-z0-9.@_+-]")


def _slug(email: str) -> str:
    slug = _UNSAFE.sub("_", email.strip().lower())
    if not slug.strip("._") or slug.startswith("."):
        raise ValueError(f"Unusable account email: {email!r}")
    return slug


def profiles_dir(cfg: Config) -> Path:
    return cfg.resolve(cfg.paths.data_dir) / "profiles"


def default_owner(cfg: Config) -> str | None:
    """The account that owns the configured database, if it has signed in before."""
    path = cfg.resolve(cfg.paths.db_path)
    if not path.exists():
        return None
    conn = db.connect(path)
    try:
        return db.get_meta(conn, OWNER_KEY)
    finally:
        conn.close()


def config_for(cfg: Config, email: str) -> Config:
    """The config whose database and token belong to ``email``."""
    owner = default_owner(cfg)
    if owner is None or owner.lower() == email.strip().lower():
        return cfg
    folder = profiles_dir(cfg) / _slug(email)
    paths = cfg.paths.model_copy(
        update={"db_path": folder / "inbox.db", "gmail_token": folder / "token.json"}
    )
    return cfg.model_copy(update={"paths": paths})


def known_accounts(cfg: Config) -> list[str]:
    """Every account with a profile on this machine, the default owner first."""
    accounts = [a for a in [default_owner(cfg)] if a]
    root = profiles_dir(cfg)
    if root.is_dir():
        for folder in sorted(root.iterdir()):
            if (folder / "inbox.db").exists():
                conn = db.connect(folder / "inbox.db")
                try:
                    email = db.get_meta(conn, OWNER_KEY)
                finally:
                    conn.close()
                if email and email.lower() not in (a.lower() for a in accounts):
                    accounts.append(email)
    return accounts


def _active_file(cfg: Config) -> Path:
    return cfg.resolve(cfg.paths.data_dir) / "active_account"


def active_account(cfg: Config) -> str | None:
    path = _active_file(cfg)
    if path.exists():
        email = path.read_text().strip()
        if email:
            return email
    return default_owner(cfg)


def set_active_account(cfg: Config, email: str) -> None:
    path = _active_file(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(email.strip() + "\n")


def active_config(cfg: Config) -> Config:
    email = active_account(cfg)
    return config_for(cfg, email) if email else cfg
