#!/usr/bin/env python3
"""Bearer-authenticated cluster gateway for a loopback-only vLLM server."""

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

from cluster_hosts import is_service_host


class _State:
    def __init__(
        self,
        upstream: str,
        upstream_key: str,
        client_key: str,
        boot_id: str,
        nonce: str,
        upstream_pid: int,
    ) -> None:
        self.upstream = upstream.rstrip("/")
        self.upstream_key = upstream_key
        self.client_key = client_key
        self.boot_id = boot_id
        self.nonce = nonce
        self.upstream_pid = upstream_pid
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _Handler(BaseHTTPRequestHandler):
    server_version = "RewardScorerRemoteGateway/1"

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

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == f"Bearer {self.state.client_key}"

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            self._json(401, {"error": "unauthorized"})
            return
        if self.path == "/health":
            self._json(200, {
                "status": "READY",
                "boot_id": self.state.boot_id,
                "pid": os.getpid(),
                "upstream_pid": self.state.upstream_pid,
                "nonce": self.state.nonce,
            })
            return
        if self.path != "/v1/models":
            self._json(404, {"error": "not found"})
            return
        self._forward(None)

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            self._json(401, {"error": "unauthorized"})
            return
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
                "Authorization": f"Bearer {self.state.upstream_key}",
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
        print(f"[reward-remote-gateway] {fmt % args}", flush=True)


def redacted_gateway_receipt(
    *, advertised_host: str, bind_host: str, port: int, boot_id: str,
    pid: int, upstream_pid: int, nonce: str, client_api_key_file: pathlib.Path,
    client_api_key_sha256: str, upstream_api_key_sha256: str,
) -> dict[str, Any]:
    """Return persistence-safe gateway identity without bearer-token material."""
    return {
        "schema_version": "reward-scorer-auth-remote-gateway-v1",
        "status": "READY",
        "base_url": f"http://{advertised_host}:{port}/v1",
        "host": advertised_host,
        "bind_host": bind_host,
        "port": port,
        "boot_id": boot_id,
        "pid": pid,
        "upstream_pid": upstream_pid,
        "nonce": nonce,
        "client_api_key_file": str(client_api_key_file),
        "client_api_key_sha256": client_api_key_sha256,
        "upstream_api_key_sha256": upstream_api_key_sha256,
    }


def _read_secret(path_string: str) -> tuple[pathlib.Path, str, str]:
    path = pathlib.Path(path_string).resolve()
    if not path.is_file() or path.is_symlink() or stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise RuntimeError(f"secret must be a regular 0600 file: {path}")
    value = path.read_text(encoding="utf-8").strip()
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise RuntimeError(f"invalid bearer token in {path}")
    return path, value, hashlib.sha256(value.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--advertised-host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--upstream-base-url", required=True)
    parser.add_argument("--upstream-api-key-file", required=True)
    parser.add_argument("--client-api-key-file", required=True)
    parser.add_argument("--upstream-pid", type=int, required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    if args.host != "0.0.0.0" or not is_service_host(args.advertised_host):
        parser.error("remote gateway requires explicit cluster bind/advertised host")
    upstream = args.upstream_base_url.rstrip("/")
    if not upstream.startswith("http://127.0.0.1:"):
        parser.error("remote gateway upstream must be loopback-only")
    _, upstream_key, upstream_key_sha = _read_secret(args.upstream_api_key_file)
    client_path, client_key, client_key_sha = _read_secret(args.client_api_key_file)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    probe = urllib.request.Request(
        f"{upstream}/models",
        headers={"Authorization": f"Bearer {upstream_key}"},
    )
    with opener.open(probe, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError("authenticated loopback vLLM probe failed")

    boot_id = secrets.token_hex(16)
    nonce = secrets.token_hex(32)
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    server.daemon_threads = True
    server.state = _State(  # type: ignore[attr-defined]
        upstream, upstream_key, client_key, boot_id, nonce, args.upstream_pid
    )
    target = pathlib.Path(args.receipt)
    if target.exists():
        raise RuntimeError(f"refusing to overwrite gateway receipt: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    document = redacted_gateway_receipt(
        advertised_host=args.advertised_host, bind_host=args.host, port=args.port,
        boot_id=boot_id, pid=os.getpid(), upstream_pid=args.upstream_pid,
        nonce=nonce, client_api_key_file=client_path,
        client_api_key_sha256=client_key_sha,
        upstream_api_key_sha256=upstream_key_sha,
    )
    with tempfile.NamedTemporaryFile("w", dir=target.parent, delete=False) as stream:
        json.dump(document, stream, indent=2, sort_keys=True)
        stream.write("\n")
        temporary = pathlib.Path(stream.name)
    os.chmod(temporary, 0o600)
    os.replace(temporary, target)
    print(
        f"REWARD_SCORER_REMOTE_GATEWAY_READY base_url={document['base_url']} "
        f"boot_id={boot_id}",
        flush=True,
    )
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
