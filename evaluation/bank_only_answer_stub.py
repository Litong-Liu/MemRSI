#!/usr/bin/env python3
"""Answer-backend stand-in for building memory banks with run_bench.py.

run_bench.py probes its Ollama answer backend (``/api/tags``) even when the QA
split is empty.  This stub answers that probe, rejects every answer request
with HTTP 409, and logs each call so a bank-only run can be audited.
"""

from __future__ import annotations

import argparse
import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--audit-log", type=Path, required=True)
    args = parser.parse_args()
    args.audit_log.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def audit(self) -> None:
            row = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "method": self.command,
                "path": self.path,
                "client": self.client_address[0],
            }
            with lock, args.audit_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")

        def send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - stdlib callback name
            self.audit()
            if self.path == "/api/tags":
                self.send_json(200, {"models": [{"name": args.model}]})
            else:
                self.send_json(404, {"error": "bank-only stub exposes only /api/tags"})

        def do_POST(self) -> None:  # noqa: N802 - stdlib callback name
            self.audit()
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length:
                self.rfile.read(length)
            self.send_json(409, {"error": "answer calls are forbidden in bank-only construction"})

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
