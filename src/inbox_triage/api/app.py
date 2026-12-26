"""Local JSON API for the web app, plus the built React app itself.

Runs on localhost only (``uv run scripts/serve.py``). Safety for a local server that holds
private mail:

* only ``localhost`` / ``127.0.0.1`` Host headers are accepted (blocks DNS rebinding);
* every state-changing request must carry the ``X-Inbox-Triage`` header, which a page on
  another site can't add without a CORS preflight this server never approves (blocks CSRF);
* rendered emails are served with a strict Content-Security-Policy (see ``email_html``).

Gmail sign-in happens in the browser: ``/api/auth/login`` redirects to Google and Google
redirects back to ``/api/auth/callback`` (a loopback URI, allowed for the OAuth Desktop client).
Each Google account gets its own profile (database + token, see ``profiles``); the app shows one
account at a time and can switch between accounts that have signed in.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from inbox_triage import db, gmail_client, profiles
from inbox_triage.api import queries
from inbox_triage.config import PROJECT_ROOT, Config, load_config
from inbox_triage.email_html import (
    content_security_policy,
    count_remote_images,
    inline_parts,
    render_document,
)
from inbox_triage.labels import (
    assign_split,
    delete_label,
    label_counts,
    labeling_queue,
    save_label,
    set_action_done,
)

log = logging.getLogger(__name__)

WEB_DIST = PROJECT_ROOT / "web" / "dist"
CSRF_HEADER = "x-inbox-triage"
OWNER_KEY = profiles.OWNER_KEY
SIGN_IN_TTL_S = 600


def require_app_header(request: Request) -> None:
    """Reject state-changing requests that didn't come from the app's own pages."""
    if request.headers.get(CSRF_HEADER) != "1":
        raise HTTPException(403, "Missing X-Inbox-Triage header")


@dataclass
class SyncState:
    running: bool = False
    message: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    triaged: int | None = None
    new: int | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def public(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "lock"}


class LabelBody(BaseModel):
    category: str
    source: str = "dashboard"  # dashboard | labeling
    seconds_spent: float | None = None


class DoneBody(BaseModel):
    done: bool


class SwitchBody(BaseModel):
    email: str


def _now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def create_app(cfg: Config | None = None, *, allowed_hosts: list[str] | None = None) -> FastAPI:
    cfg = cfg or load_config()
    # Paths come from the active account's profile; everything else is shared config.
    active = {"cfg": profiles.active_config(cfg)}
    app = FastAPI(title="Inbox Triage", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=allowed_hosts or ["localhost", "127.0.0.1"]
    )
    pending_sign_ins: dict[str, tuple[Any, float]] = {}
    sync_state = SyncState()
    cid_cache: dict[tuple[str, str], tuple[bytes, str]] = {}

    @contextmanager
    def open_db():
        current = active["cfg"]
        conn = db.connect(current.resolve(current.paths.db_path))
        try:
            yield conn
        finally:
            conn.close()

    def resolve(conn, spec: str | None) -> queries.Predictor:
        p = queries.parse_spec(spec) if spec else queries.default_predictor(conn, cfg)
        if p is None:
            raise HTTPException(404, "No predictions yet: run a sync first")
        return p

    def check_category(category: str) -> None:
        if category not in cfg.categories:
            raise HTTPException(422, f"Unknown category {category!r}")

    # ------------------------------------------------------------------------------ auth

    def signed_in_email(conn) -> str | None:
        """The account email if a usable token exists (refreshing it if needed), else None."""
        try:
            creds = gmail_client.load_credentials(active["cfg"], interactive=False)
        except gmail_client.NotSignedIn:
            return None
        except Exception as exc:  # network down etc.: the token may still be fine
            log.warning("Could not check the Gmail token: %s", exc)
            return db.get_meta(conn, OWNER_KEY) or "unknown"
        email = db.get_meta(conn, OWNER_KEY)
        if email is None:
            # First run with an existing command-line token: remember whose data this is.
            email = gmail_client.account_email(gmail_client.service_for(creds))
            db.set_meta(conn, OWNER_KEY, email)
        return email

    @app.get("/api/auth/status")
    def auth_status() -> dict[str, Any]:
        with open_db() as conn:
            email = signed_in_email(conn)
            return {
                "signed_in": email is not None,
                "email": email,
                "owner": db.get_meta(conn, OWNER_KEY),
                "credentials_file": cfg.resolve(cfg.paths.gmail_credentials).exists(),
            }

    @app.get("/api/auth/login")
    def auth_login(request: Request) -> Response:
        redirect_uri = str(request.url_for("auth_callback"))
        try:
            url, state, flow = gmail_client.start_web_sign_in(cfg, redirect_uri)
        except FileNotFoundError:
            return RedirectResponse("/login?error=no_credentials", status_code=303)
        now = time.time()
        for key, (_f, t) in list(pending_sign_ins.items()):
            if now - t > SIGN_IN_TTL_S:
                del pending_sign_ins[key]
        pending_sign_ins[state] = (flow, now)
        return RedirectResponse(url, status_code=303)

    @app.get("/api/auth/callback", name="auth_callback")
    def auth_callback(
        state: str = "", code: str = "", error: str = ""
    ) -> Response:  # Google redirects here
        entry = pending_sign_ins.pop(state, None)
        if error or not code:
            return RedirectResponse(f"/login?error={error or 'cancelled'}", status_code=303)
        if entry is None or time.time() - entry[1] > SIGN_IN_TTL_S:
            return RedirectResponse("/login?error=expired", status_code=303)
        try:
            creds = gmail_client.finish_web_sign_in(entry[0], code)
            email = gmail_client.account_email(gmail_client.service_for(creds))
        except Exception as exc:
            log.warning("Sign-in failed: %s", exc)
            return RedirectResponse("/login?error=exchange_failed", status_code=303)
        # Each account has its own database and token, so two people's mail never mixes.
        account_cfg = profiles.config_for(cfg, email)
        conn = db.connect(account_cfg.resolve(account_cfg.paths.db_path))
        try:
            owner = db.get_meta(conn, OWNER_KEY)
            if owner and owner.lower() != email.lower():  # defensive: profiles are per email
                return RedirectResponse("/login?error=other_account", status_code=303)
            gmail_client.save_token(account_cfg, creds)
            db.set_meta(conn, OWNER_KEY, email)
        finally:
            conn.close()
        profiles.set_active_account(cfg, email)
        active["cfg"] = account_cfg
        return RedirectResponse("/", status_code=303)

    @app.post("/api/auth/logout", dependencies=[Depends(require_app_header)])
    def auth_logout() -> dict[str, bool]:
        current = active["cfg"]
        current.resolve(current.paths.gmail_token).unlink(missing_ok=True)
        return {"signed_in": False}

    @app.get("/api/auth/accounts")
    def auth_accounts() -> dict[str, Any]:
        """Accounts with a profile on this Mac; signed_in means no Google sign-in is needed."""
        current = profiles.active_account(cfg)
        accounts = []
        for email in profiles.known_accounts(cfg):
            account_cfg = profiles.config_for(cfg, email)
            accounts.append({
                "email": email,
                "active": bool(current) and email.lower() == current.lower(),
                "signed_in": account_cfg.resolve(account_cfg.paths.gmail_token).exists(),
            })  # fmt: skip
        return {"accounts": accounts}

    @app.post("/api/auth/switch", dependencies=[Depends(require_app_header)])
    def auth_switch(body: SwitchBody) -> dict[str, Any]:
        if sync_state.running:
            raise HTTPException(409, "Wait for the sync to finish before switching accounts")
        match = [e for e in profiles.known_accounts(cfg) if e.lower() == body.email.lower()]
        if not match:
            raise HTTPException(404, "No profile for that account on this Mac")
        profiles.set_active_account(cfg, match[0])
        active["cfg"] = profiles.config_for(cfg, match[0])
        return {"email": match[0]}

    # ------------------------------------------------------------------------------ data

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        with open_db() as conn:
            runs = queries.predictors(conn, cfg)
            default = queries.default_predictor(conn, cfg)
            counts = label_counts(conn)
            return {
                "categories": [
                    {"name": n, "description": " ".join(d.split())}
                    for n, d in cfg.categories.items()
                ],  # fmt: skip
                "important": cfg.eval.important_categories,
                "predictors": runs,
                "default_predictor": queries.predictor_spec(default) if default else None,
                "account": db.get_meta(conn, OWNER_KEY),
                "labels": {split: sum(c.values()) for split, c in counts.items()},
                "emails": db.count_emails(conn),
            }

    @app.get("/api/overview")
    def overview(predictor: str | None = None, days: int = 14) -> dict[str, Any]:
        with open_db() as conn:
            p = resolve(conn, predictor)
            counts = queries.category_counts(conn, p, days)
            important = queries.list_emails(
                conn, p, days=days, category=cfg.eval.important_categories[0], limit=8
            )
            digest = {
                c: queries.top_senders(conn, p, days, c)
                for c in cfg.categories
                if c not in cfg.eval.important_categories
            }
            return {
                "counts": counts,
                "important": important,
                "events": queries.events(conn, p, upcoming_only=True, hide=("promotions",))[:8],
                "todos": queries.current_todos(conn, p, days)[:8],
                "todo_count": len(queries.current_todos(conn, p, days)),
                "digest": digest,
            }

    @app.get("/api/emails")
    def emails(
        predictor: str | None = None,
        days: int = 14,
        category: str | None = None,
        q: str = "",
        limit: int = Query(50, le=200),
        offset: int = 0,
    ) -> dict[str, Any]:
        with open_db() as conn:
            p = resolve(conn, predictor)
            return queries.list_emails(conn, p, days=days, category=category or None, q=q,
                                       limit=limit, offset=offset)  # fmt: skip

    @app.get("/api/emails/{email_id}")
    def email(email_id: str, predictor: str | None = None) -> dict[str, Any]:
        with open_db() as conn:
            p = queries.parse_spec(predictor) if predictor else queries.default_predictor(conn, cfg)
            detail = queries.email_detail(conn, p, email_id, db.get_meta(conn, OWNER_KEY))
        if detail is None:
            raise HTTPException(404, "No such email")
        return detail

    @app.get("/api/emails/{email_id}/document")
    def email_document(email_id: str, request: Request, images: bool = False) -> Response:
        with open_db() as conn:
            row = conn.execute("SELECT raw_json FROM emails WHERE id = ?", (email_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "No such email")
        origin = f"{request.url.scheme}://{request.url.netloc}"
        doc = render_document(json.loads(row["raw_json"]), images=images,
                              cid_url=lambda c: f"/api/emails/{email_id}/cid/{c}")  # fmt: skip
        return HTMLResponse(doc, headers={
            "Content-Security-Policy": content_security_policy(images, origin),
            "X-Blocked-Images": str(count_remote_images(doc)),
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
        })  # fmt: skip

    @app.get("/api/emails/{email_id}/blocked-images")
    def blocked_images(email_id: str) -> dict[str, int]:
        with open_db() as conn:
            row = conn.execute("SELECT raw_json FROM emails WHERE id = ?", (email_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "No such email")
        return {"count": count_remote_images(render_document(json.loads(row["raw_json"])))}

    @app.get("/api/emails/{email_id}/cid/{cid}")
    def email_cid(email_id: str, cid: str) -> Response:
        """An inline image, fetched from the Gmail API on first use."""
        if (email_id, cid) not in cid_cache:
            with open_db() as conn:
                row = conn.execute(
                    "SELECT raw_json FROM emails WHERE id = ?", (email_id,)
                ).fetchone()
            if row is None:
                raise HTTPException(404, "No such email")
            part = inline_parts(json.loads(row["raw_json"]).get("payload", {})).get(cid)
            if part is None:
                raise HTTPException(404, "No such inline part")
            body = part.get("body", {})
            if body.get("data"):
                data = base64.urlsafe_b64decode(body["data"] + "=" * (-len(body["data"]) % 4))
            elif body.get("attachmentId"):
                try:
                    service = gmail_client.build_service(active["cfg"], interactive=False)
                except gmail_client.NotSignedIn as exc:
                    raise HTTPException(401, "Sign in to load inline images") from exc
                data = gmail_client.get_attachment(service, email_id, body["attachmentId"])
            else:
                raise HTTPException(404, "Empty inline part")
            mime = part.get("mimeType", "application/octet-stream")
            if not mime.startswith("image/"):
                raise HTTPException(415, "Only inline images are served")
            cid_cache[(email_id, cid)] = (data, mime)
        data, mime = cid_cache[(email_id, cid)]
        return Response(data, media_type=mime, headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/emails/{email_id}/label", dependencies=[Depends(require_app_header)])
    def label(email_id: str, body: LabelBody) -> dict[str, str]:
        check_category(body.category)
        source = body.source if body.source in ("dashboard", "labeling") else "dashboard"
        with open_db() as conn:
            if db.get_email(conn, email_id) is None:
                raise HTTPException(404, "No such email")
            split = save_label(conn, email_id, body.category, seed=cfg.labeling.split_seed,
                               ratios=cfg.labeling.split_ratios, source=source,
                               seconds_spent=body.seconds_spent)  # fmt: skip
        return {"category": body.category, "split": split}

    @app.delete("/api/emails/{email_id}/label", dependencies=[Depends(require_app_header)])
    def unlabel(email_id: str) -> dict[str, bool]:
        with open_db() as conn:
            delete_label(conn, email_id)
        return {"deleted": True}

    @app.post("/api/todos/{action_id}", dependencies=[Depends(require_app_header)])
    def todo_done(action_id: int, body: DoneBody) -> dict[str, bool]:
        with open_db() as conn:
            set_action_done(conn, action_id, body.done)
        return {"done": body.done}

    @app.get("/api/schedule")
    def schedule(predictor: str | None = None, hide_promotions: bool = True) -> dict[str, Any]:
        with open_db() as conn:
            p = resolve(conn, predictor)
            hide = ("promotions",) if hide_promotions else ()
            return {"events": queries.events(conn, p, upcoming_only=False, hide=hide)}

    @app.get("/api/todos")
    def todo_list(predictor: str | None = None) -> dict[str, Any]:
        with open_db() as conn:
            return {"todos": queries.todos(conn, resolve(conn, predictor), open_only=False)}

    # -------------------------------------------------------------------------- labeling

    @app.get("/api/labeling/next")
    def labeling_next(
        predictor: str | None = None, skip: Annotated[list[str] | None, Query()] = None
    ) -> dict[str, Any]:
        with open_db() as conn:
            p = queries.parse_spec(predictor) if predictor else queries.default_predictor(conn, cfg)
            queue = [i for i in labeling_queue(conn, cfg.labeling.split_seed, p)
                     if i not in set(skip or [])]  # fmt: skip
            counts = label_counts(conn)
            email_id = queue[0] if queue else None
            split = None
            if email_id:
                thread_id = db.get_email(conn, email_id)["thread_id"]
                split = assign_split(thread_id, cfg.labeling.split_seed, cfg.labeling.split_ratios)
            return {
                "email_id": email_id,
                "remaining": len(queue),
                "split": split,
                "labels": {s: sum(c.values()) for s, c in counts.items()},
            }

    # ------------------------------------------------------------------------------ sync

    def _run_sync(sync_cfg: Config) -> None:
        from inbox_triage.sync import run_sync

        def progress(msg: str) -> None:
            sync_state.message = msg

        try:
            conn = db.connect(sync_cfg.resolve(sync_cfg.paths.db_path))
            try:
                result = run_sync(conn, sync_cfg, interactive=False, progress=progress)
            finally:
                conn.close()
            sync_state.triaged = result.triaged
            sync_state.new = result.fetch.new if result.fetch else 0
            done = result.triaged or sync_state.new
            sync_state.message = (
                f"{sync_state.new} new emails, {result.triaged} triaged" if done else "Up to date"
            )
        except gmail_client.NotSignedIn:
            sync_state.error = "Sign in to Gmail to sync."
        except Exception as exc:
            log.exception("Sync failed")
            sync_state.error = f"{type(exc).__name__}: {exc}"
        finally:
            sync_state.running = False
            sync_state.finished_at = _now()

    @app.post("/api/sync", dependencies=[Depends(require_app_header)])
    def sync_start() -> dict[str, Any]:
        with sync_state.lock:
            if not sync_state.running:
                sync_state.running, sync_state.error = True, None
                sync_state.message, sync_state.started_at = "Starting…", _now()
                sync_state.triaged = sync_state.new = None
                threading.Thread(
                    target=_run_sync, args=(active["cfg"],), daemon=True, name="sync"
                ).start()
        return sync_state.public()

    @app.get("/api/sync")
    def sync_status() -> dict[str, Any]:
        return sync_state.public()

    # ------------------------------------------------------------------------ web app

    @app.get("/{path:path}", include_in_schema=False)
    def web_app(path: str) -> Response:
        if path.startswith("api/"):
            raise HTTPException(404, "Not found")
        index = WEB_DIST / "index.html"
        if not index.exists():
            return HTMLResponse(
                "<h1>Inbox Triage</h1><p>The web app isn't built yet. Run "
                "<code>cd web &amp;&amp; npm install &amp;&amp; npm run build</code>, "
                "then reload.</p>",
                status_code=503,
            )
        target = (WEB_DIST / path).resolve()
        if path and target.is_file() and WEB_DIST.resolve() in target.parents:
            return FileResponse(target)
        return FileResponse(index)  # client-side routes

    return app
