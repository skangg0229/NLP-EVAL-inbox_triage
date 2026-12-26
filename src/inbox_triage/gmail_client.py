"""Read-only Gmail API access: OAuth sign-in, listing messages and fetching threads.

The only network calls this project makes go through this module, to Google's Gmail API.
"""

from __future__ import annotations

import base64
import logging
import os
import time
from pathlib import Path
from typing import Any

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow, InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from inbox_triage.config import Config

log = logging.getLogger(__name__)

# googleapiclient retries 429 and 5xx responses with short exponential backoff.
NUM_RETRIES = 3
# Extra waits (seconds) after a rate-limit error; the quota window is one minute.
RATE_LIMIT_WAITS = (15, 30, 60, 60, 60)
_MAX_PAGE_SIZE = 500  # Gmail API maximum for messages.list
_sleep = time.sleep  # replaced in tests


def _save_token(creds: Credentials, token_path: Path) -> None:
    """Write the OAuth token readable only by the current user."""
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    os.chmod(token_path, 0o600)


class NotSignedIn(Exception):
    """No usable Gmail token, and an interactive sign-in isn't possible here (web server)."""


def load_credentials(cfg: Config, interactive: bool = True) -> Credentials:
    """Return valid credentials, refreshing the saved token or opening a browser sign-in.

    Apps in Google's "Testing" mode get tokens that expire after 7 days; when refresh fails we
    fall back to a fresh sign-in instead of crashing. With ``interactive=False`` (the web app,
    which signs in through its own pages) :class:`NotSignedIn` is raised instead.
    """
    token_path = cfg.resolve(cfg.paths.gmail_token)
    credentials_path = cfg.resolve(cfg.paths.gmail_credentials)
    scopes = cfg.gmail.scopes

    creds: Credentials | None = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), scopes)

    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            _save_token(creds, token_path)
            return creds
        except RefreshError:
            log.warning("Saved Gmail token could not be refreshed; signing in again.")

    if not interactive:
        raise NotSignedIn("Gmail sign-in required")
    if not credentials_path.exists():
        raise FileNotFoundError(
            f"{credentials_path.name} not found. Create an OAuth Desktop client (README, step 3)."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), scopes)
    creds = flow.run_local_server(port=0, open_browser=True)
    _save_token(creds, token_path)
    return creds


def build_service(cfg: Config, interactive: bool = True) -> Any:
    """Return an authenticated Gmail API client."""
    creds = load_credentials(cfg, interactive=interactive)
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


# ------------------------------------------------------------------ web sign-in (web app)


def start_web_sign_in(cfg: Config, redirect_uri: str) -> tuple[str, str, Flow]:
    """Google's consent URL for signing in from the web app, its ``state`` value, and the flow
    to finish it with.

    Uses the same OAuth "Desktop app" client as the command line: Google accepts loopback
    redirect URIs (``http://localhost:<port>/…``) for it. PKCE protects the code exchange.
    """
    credentials_path = cfg.resolve(cfg.paths.gmail_credentials)
    if not credentials_path.exists():
        raise FileNotFoundError(f"{credentials_path.name} not found (README, step 3).")
    flow = Flow.from_client_secrets_file(
        str(credentials_path), scopes=cfg.gmail.scopes, redirect_uri=redirect_uri
    )
    url, state = flow.authorization_url(access_type="offline", prompt="consent")
    return url, state, flow


def finish_web_sign_in(flow: Flow, code: str) -> Credentials:
    """Exchange the authorization code for credentials (not saved yet: see :func:`save_token`)."""
    flow.fetch_token(code=code)
    return flow.credentials


def save_token(cfg: Config, creds: Credentials) -> None:
    """Save credentials as the token used from now on."""
    _save_token(creds, cfg.resolve(cfg.paths.gmail_token))


def service_for(creds: Credentials) -> Any:
    """A Gmail API client for specific credentials."""
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def account_email(service: Any) -> str:
    """The signed-in Gmail address (Gmail API ``users.getProfile``)."""
    return service.users().getProfile(userId="me").execute(num_retries=NUM_RETRIES)["emailAddress"]


def get_attachment(service: Any, message_id: str, attachment_id: str) -> bytes:
    """Download one attachment (e.g. an inline image) of a message."""
    body = (
        service.users()
        .messages()
        .attachments()
        .get(userId="me", messageId=message_id, id=attachment_id)
        .execute(num_retries=NUM_RETRIES)
    )
    data = body.get("data", "")
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def list_message_refs(service: Any, query: str, limit: int) -> list[dict[str, str]]:
    """Return up to ``limit`` ``{"id", "threadId"}`` refs matching ``query``, newest first."""
    refs: list[dict[str, str]] = []
    page_token: str | None = None
    while len(refs) < limit:
        response = (
            service.users()
            .messages()
            .list(
                userId="me",
                q=query,
                maxResults=min(_MAX_PAGE_SIZE, limit - len(refs)),
                pageToken=page_token,
            )
            .execute(num_retries=NUM_RETRIES)
        )
        refs.extend(response.get("messages", []))
        page_token = response.get("nextPageToken")
        if not page_token:
            break
    return refs[:limit]


def is_rate_limited(exc: HttpError) -> bool:
    """True for Gmail quota errors (429, or 403 with a rate-limit reason)."""
    if exc.resp.status == 429:
        return True
    return exc.resp.status == 403 and b"ateLimitExceeded" in (exc.content or b"")


def get_thread(service: Any, thread_id: str) -> dict[str, Any]:
    """Fetch a full thread: every message with headers, MIME tree and bodies.

    Gmail's quota is counted per user per minute. googleapiclient's own retries wait only a
    few seconds, so on a rate-limit error we also wait (up to a full minute) and try again.
    """
    request = service.users().threads().get(userId="me", id=thread_id, format="full")
    for attempt, wait in enumerate((*RATE_LIMIT_WAITS, None), start=1):
        try:
            return request.execute(num_retries=NUM_RETRIES)
        except HttpError as exc:
            if wait is None or not is_rate_limited(exc):
                raise
            log.warning("Gmail rate limit hit (attempt %d); waiting %ds.", attempt, wait)
            _sleep(wait)
    raise AssertionError("unreachable")
