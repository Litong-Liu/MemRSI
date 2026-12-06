from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "benchmark/train_memr1"
BENCHMARK = ROOT / "benchmark"
for path in (TRAIN, BENCHMARK):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from gme_sidecar_contract import (  # noqa: E402
    GME451SidecarContractError,
    validate_remote_transport_authorization,
)
from memengine.function.MultiModalEncoder import GMEHTTPEncoder  # noqa: E402
from gme_embedding_sidecar import _Handler as InstrumentedHandler, _State  # noqa: E402


AUTH = "a" * 64
BOOT = "b" * 32


class _Handler(BaseHTTPRequestHandler):
    def _send(self, document):
        payload = json.dumps(document).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802
        self._send(
            {
                "status": "READY",
                "boot_id": BOOT,
                "pid": 12345,
                "dimension": 1536,
                "transformers_version": "4.51.3",
            }
        )

    def do_POST(self):  # noqa: N802
        assert self.headers["Authorization"] == f"Bearer {AUTH}"
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length))
        assert request["operation"] in {"call", "text", "image", "multimodal"}
        self._send(
            {
                "embedding": [[1.0] * 1536],
                "shape": [1, 1536],
                "dtype": "float32",
                "boot_id": BOOT,
            }
        )

    def log_message(self, *args):
        return


@pytest.fixture()
def fake_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5)


def _remote_transport(tmp_path, host, port):
    path = tmp_path / "remote_transport.json"
    document = {
        "schema_version": "gme451-authenticated-cluster-transport-v1",
        "status": "SEALED",
        "bind_host": "0.0.0.0",
        "advertised_host_pattern": f"^{host}$",
        "allowed_ports": [port],
        "transport": "authenticated-cluster-http-json-v1",
        "authentication": "bearer-token-256-bit",
        "health_authentication_required": True,
        "fallback_allowed": False,
        "proxy_environment_allowed": False,
    }
    path.write_text(json.dumps(document, sort_keys=True) + "\n")
    import hashlib

    binding = validate_remote_transport_authorization(
        path,
        expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        expected_advertised_host=host,
        expected_port=port,
    )
    return path, binding


def test_http_encoder_uses_bound_server_without_local_fallback(monkeypatch, fake_server):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base_url = f"http://127.0.0.1:{fake_server.server_port}"
    encoder = GMEHTTPEncoder(
        SimpleNamespace(
            method="GMEHTTPEncoder",
            name="gme-qwen2-vl-2b",
            path="/sealed/gme",
            base_url=base_url,
            auth_token=AUTH,
            boot_id=BOOT,
            timeout=5,
        )
    )
    tensor = encoder({"text": "hello", "image": None}, return_type="tensor")
    assert tensor.shape == (1, 1536)
    assert tensor.device.type == "cpu"
    assert torch.all(tensor == 1)

    encoder.boot_id = "wrong"
    with pytest.raises(RuntimeError, match="response binding mismatch"):
        encoder.encode_text("hello", return_type="tensor")


def test_http_encoder_remote_transport_is_explicit_and_fail_closed(
    monkeypatch, fake_server
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base_url = f"http://localhost:{fake_server.server_port}"
    with pytest.raises(RuntimeError, match="sealed authenticated cluster"):
        GMEHTTPEncoder(
            SimpleNamespace(
                method="GMEHTTPEncoder",
                name="gme-qwen2-vl-2b",
                path="/sealed/gme",
                base_url=base_url,
                auth_token=AUTH,
                boot_id=BOOT,
                timeout=5,
            )
        )
    monkeypatch.setenv(
        "MEMENGINE_GME_REMOTE_TRANSPORT_AUTHORIZATION_SHA256", "c" * 64
    )
    encoder = GMEHTTPEncoder(
        SimpleNamespace(
            method="GMEHTTPEncoder",
            name="gme-qwen2-vl-2b",
            path="/sealed/gme",
            base_url=base_url,
            auth_token=AUTH,
            boot_id=BOOT,
            timeout=5,
        )
    )
    assert encoder.encode_text("hello", return_type="tensor").shape == (1, 1536)


def test_sidecar_rejects_policy_distributed_environment_before_model_load(tmp_path):
    env = dict(os.environ)
    env.update(
        {
            "RANK": "3",
            "WORLD_SIZE": "8",
            "LOCAL_RANK": "0",
            "MASTER_ADDR": "example.invalid",
            "MASTER_PORT": "12345",
            "CUDA_VISIBLE_DEVICES": "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "MEMENGINE_GME_BYPASS_VERSION_GUARD": "0",
        }
    )
    result = subprocess.run(
        [
            sys.executable,
            str(TRAIN / "gme_embedding_sidecar.py"),
            "--port",
            "19999",
            "--model-path",
            "/missing/model",
            "--overlay-manifest",
            "/missing/overlay",
            "--expected-overlay-manifest-sha256",
            "0" * 64,
            "--receipt",
            str(tmp_path / "receipt.json"),
            "--gpu-selector",
            "0",
            "--semantic-image",
            "/missing/image",
            "--diagnostic-log",
            str(tmp_path / "diagnostic.jsonl"),
        ],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "must not inherit policy distributed environment" in result.stderr
    assert "RANK" in result.stderr and "WORLD_SIZE" in result.stderr


def test_encoder_exception_is_one_http400_with_persisted_bounded_diagnostics(
    tmp_path, monkeypatch
):
    class BrokenEncoder:
        def __init__(self):
            self.calls = 0

        def __call__(self, *_args, **_kwargs):
            self.calls += 1
            raise RuntimeError("synthetic encoder failure")

        def encode_text(self, *_args, **_kwargs):
            return self()

    broken = BrokenEncoder()
    diagnostic = tmp_path / "failures.jsonl"
    diagnostic.touch(mode=0o600)
    health = {
        "status": "READY",
        "boot_id": BOOT,
        "pid": 12345,
        "dimension": 1536,
        "transformers_version": "4.51.3",
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), InstrumentedHandler)
    server.state = _State(  # type: ignore[attr-defined]
        broken,
        AUTH,
        health,
        authenticate_health=False,
        diagnostic_log=diagnostic,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    try:
        encoder = GMEHTTPEncoder(
            SimpleNamespace(
                method="GMEHTTPEncoder",
                name="gme-qwen2-vl-2b",
                path="/sealed/gme",
                base_url=f"http://127.0.0.1:{server.server_port}",
                auth_token=AUTH,
                boot_id=BOOT,
                timeout=5,
            )
        )
        with pytest.raises(RuntimeError, match="HTTP 400") as caught:
            encoder.encode_text("hello", return_type="tensor")
        assert "synthetic encoder failure" in str(caught.value)
        assert "retry_attempted': False" in str(caught.value)
        assert broken.calls == 1
        rows = [json.loads(line) for line in diagnostic.read_text().splitlines()]
        assert len(rows) == 1
        assert rows[0]["exception_type"] == "RuntimeError"
        assert rows[0]["retry_attempted"] is False
        assert rows[0]["fallback_attempted"] is False
        assert rows[0]["request_id"] in str(caught.value)
    finally:
        server.shutdown()
        thread.join(timeout=5)
