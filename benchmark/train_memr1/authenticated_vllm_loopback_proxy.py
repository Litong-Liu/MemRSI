#!/usr/bin/env python3
"""Loopback-only proxy that adds the sealed remote vLLM bearer credential."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import secrets
import stat
import tempfile
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class _State:
    def __init__(self, upstream: str, api_key: str, boot_id: str) -> None:
        self.upstream = upstream.rstrip("/")
        self.api_key = api_key
        self.boot_id = boot_id
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _Handler(BaseHTTPRequestHandler):
    server_version = "RewardScorerAuthProxy/1"

    @property
    def state(self) -> _State:
        return self.server.state  # type: ignore[attr-defined]

    def _json(self, status: int, document: dict[str, Any]) -> None:
        payload = json.dumps(document, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._json(200, {"status": "READY", "boot_id": self.state.boot_id})
            return
        if self.path != "/v1/models":
            self._json(404, {"error": "not found"})
            return
        self._forward(None)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json(400, {"error": "invalid content length"})
            return
        if length <= 0 or length > 256 * 1024 * 1024:
            self._json(413, {"error": "request size outside contract"})
            return
        self._forward(self.rfile.read(length))

    def _forward(self, body: bytes | None) -> None:
        request = urllib.request.Request(
            f"{self.state.upstream}{self.path.removeprefix('/v1')}",
            data=body,
            method="POST" if body is not None else "GET",
            headers={
                "Authorization": f"Bearer {self.state.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with self.state.opener.open(request, timeout=660) as response:
                payload = response.read()
                status = response.status
                content_type = response.headers.get("Content-Type", "application/json")
        except urllib.error.HTTPError as error:
            payload = error.read()
            status = error.code
            content_type = error.headers.get("Content-Type", "application/json")
        except (OSError, urllib.error.URLError) as error:
            self._json(502, {"error": f"upstream unavailable: {type(error).__name__}"})
            return
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[reward-auth-proxy] {fmt % args}", flush=True)


def redacted_proxy_receipt(
    *, port: int, upstream_base_url: str, upstream_receipt: pathlib.Path,
    upstream_receipt_sha256: str, api_key_sha256: str, boot_id: str, pid: int,
) -> dict[str, Any]:
    """Return persistence-safe proxy identity without bearer-token material."""
    return {
        "schema_version": "reward-scorer-auth-loopback-proxy-v1",
        "status": "READY",
        "client_base_url": f"http://127.0.0.1:{port}/v1",
        "upstream_base_url": upstream_base_url,
        "upstream_receipt": str(upstream_receipt),
        "upstream_receipt_sha256": upstream_receipt_sha256,
        "api_key_sha256": api_key_sha256,
        "boot_id": boot_id,
        "pid": pid,
    }


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--upstream-receipt", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    if args.host != "127.0.0.1":
        parser.error("reward scorer credential proxy must bind only to 127.0.0.1")

    upstream_path = pathlib.Path(args.upstream_receipt).resolve()
    upstream = json.loads(upstream_path.read_text(encoding="utf-8"))
    key_path = pathlib.Path(str(upstream.get("api_key_file") or "")).resolve()
    if not key_path.is_file() or key_path.is_symlink():
        parser.error("upstream API-key file is absent or unsafe")
    if stat.S_IMODE(key_path.stat().st_mode) != 0o600:
        parser.error("upstream API-key file must have mode 0600")
    api_key = key_path.read_text(encoding="utf-8").strip()
    key_sha = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    if key_sha != upstream.get("api_key_sha256"):
        parser.error("upstream API-key hash mismatch")
    upstream_url = str(upstream.get("openai_base_url") or "").rstrip("/")
    if not upstream_url.startswith("http://") or upstream_url.startswith(
        "http://127.0.0.1:"
    ):
        parser.error("upstream must be an authenticated remote HTTP endpoint")

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    probe = urllib.request.Request(
        f"{upstream_url}/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with opener.open(probe, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError("authenticated upstream model probe failed")

    boot_id = secrets.token_hex(16)
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    server.daemon_threads = True
    server.state = _State(upstream_url, api_key, boot_id)  # type: ignore[attr-defined]
    target = pathlib.Path(args.receipt)
    if target.exists():
        raise RuntimeError(f"refusing to overwrite proxy receipt: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    document = redacted_proxy_receipt(
        port=args.port, upstream_base_url=upstream_url,
        upstream_receipt=upstream_path,
        upstream_receipt_sha256=_sha256(upstream_path), api_key_sha256=key_sha,
        boot_id=boot_id, pid=os.getpid(),
    )
    with tempfile.NamedTemporaryFile("w", dir=target.parent, delete=False) as stream:
        json.dump(document, stream, indent=2, sort_keys=True)
        stream.write("\n")
        temporary = pathlib.Path(stream.name)
    os.chmod(temporary, 0o600)
    os.replace(temporary, target)
    print(
        f"REWARD_SCORER_AUTH_PROXY_READY base_url={document['client_base_url']} "
        f"boot_id={boot_id}",
        flush=True,
    )
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
