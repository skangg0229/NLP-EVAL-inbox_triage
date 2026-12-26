"""Run the web app: the local API plus the built React interface, on localhost only.

    uv run scripts/serve.py              # http://localhost:8000
    uv run scripts/serve.py --port 8080

Build the interface first (once, and after changing it): cd web && npm install && npm run build
For interface development with hot reload: run this, then `cd web && npm run dev` (port 5173).
"""

from __future__ import annotations

import argparse
import logging

import uvicorn

from inbox_triage.api.app import WEB_DIST, create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Inbox Triage web app.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("googleapiclient.http").setLevel(logging.ERROR)
    if not (WEB_DIST / "index.html").exists():
        print("Note: the interface isn't built yet: cd web && npm install && npm run build")
    print(f"Inbox Triage: http://localhost:{args.port}")
    # 127.0.0.1 only: the API serves private mail and must not be reachable from the network.
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
