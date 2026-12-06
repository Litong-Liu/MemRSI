#!/usr/bin/env python3
"""Rank-local, pinned Transformers-4.51.3 GME embedding service.

This process is the only training-side process that imports the GME remote
code. The policy/trainer environment stays on Transformers 5.x
and talks to this server over authenticated localhost HTTP.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict


THIS_DIR = pathlib.Path(__file__).resolve().parent
BENCHMARK_DIR = THIS_DIR.parent
REPO_ROOT = BENCHMARK_DIR.parent
for _path in (REPO_ROOT, BENCHMARK_DIR, BENCHMARK_DIR / "run", THIS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from gme_sidecar_contract import (  # noqa: E402
    validate_overlay_manifest,
    validate_remote_transport_authorization,
)


def _atomic_json(path: pathlib.Path, document: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RuntimeError(f"refusing to overwrite GME sidecar receipt: {path}")
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        os.chmod(stream.fileno(), 0o600)
        json.dump(document, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        temporary = pathlib.Path(stream.name)
    os.replace(temporary, path)


def _bounded_text(value: Any, limit: int = 4096) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + f"...[truncated {len(text) - limit} chars]"


def _value_metadata(value: Any, *, depth: int = 0) -> Dict[str, Any]:
    """Return bounded shape/length metadata without persisting user content."""
    result: Dict[str, Any] = {"type": type(value).__name__}
    if value is None or isinstance(value, (bool, int, float)):
        return result
    if isinstance(value, str):
        result.update(
            {
                "characters": len(value),
                "utf8_bytes": len(value.encode("utf-8", errors="replace")),
            }
        )
        return result
    if isinstance(value, (list, tuple)):
        result["items"] = len(value)
        if depth < 2:
            result["item_types"] = sorted({type(item).__name__ for item in value})[:32]
        return result
    if isinstance(value, dict):
        keys = sorted(_bounded_text(key, 128) for key in value)[:64]
        result.update({"items": len(value), "keys": keys})
        if depth < 2:
            result["fields"] = {
                key: _value_metadata(value[key], depth=depth + 1)
                for key in keys
                if key in value
            }
        return result
    try:
        result["length"] = len(value)
    except (TypeError, AttributeError):
        pass
    return result


def _request_metadata(request: Any, raw_bytes: int) -> Dict[str, Any]:
    if not isinstance(request, dict):
        return {
            "raw_bytes": raw_bytes,
            "request": _value_metadata(request),
        }
    return {
        "raw_bytes": raw_bytes,
        "operation": _bounded_text(request.get("operation"), 128),
        "return_type": _bounded_text(request.get("return_type"), 128),
        "payload": {
            key: _value_metadata(value)
            for key, value in sorted(request.items())
            if key not in {"operation", "return_type"}
        },
    }


def _cuda_memory_snapshot() -> Dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            return {
                "available": bool(torch.cuda.is_available()),
                "visible_device_count": int(torch.cuda.device_count()),
            }
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        return {
            "available": True,
            "visible_device_count": 1,
            "allocated_bytes": int(torch.cuda.memory_allocated(0)),
            "reserved_bytes": int(torch.cuda.memory_reserved(0)),
            "max_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
            "max_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
        }
    except Exception as error:  # diagnostics must never hide the initiating error
        return {
            "snapshot_error_type": type(error).__name__,
            "snapshot_error": _bounded_text(error),
        }


def _append_jsonl(path: pathlib.Path, document: Dict[str, Any], lock: threading.Lock) -> None:
    payload = json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n"
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        file_descriptor = os.open(
            path,
            os.O_WRONLY | os.O_APPEND | os.O_CREAT,
            0o600,
        )
        try:
            os.write(file_descriptor, payload.encode("utf-8"))
            os.fsync(file_descriptor)
        finally:
            os.close(file_descriptor)


def _semantic_startup_check(encoder: Any, image_path: str) -> Dict[str, float]:
    import torch

    def vector(value: Any) -> Any:
        tensor = encoder(value, return_type="tensor").detach().float().reshape(-1)
        return torch.nn.functional.normalize(tensor, dim=0)

    query = vector("Which dog is training to comfort patients at the hospital?")
    relevant = vector(
        "Milo is a golden Cocker Spaniel being trained as a therapy dog for hospital patients."
    )
    unrelated = vector("A plaid shirt dress was displayed in the store.")
    text_relevant = float(torch.dot(query, relevant))
    text_unrelated = float(torch.dot(query, unrelated))
    image = encoder.encode_image(image_path, return_type="tensor").detach().float().reshape(-1)
    image = torch.nn.functional.normalize(image, dim=0)
    image_relevant = float(
        torch.dot(
            image,
            vector("A golden Cocker Spaniel lies on a rug holding a chew treat."),
        )
    )
    image_unrelated = float(torch.dot(image, unrelated))
    scores = {
        "text_relevant": text_relevant,
        "text_unrelated": text_unrelated,
        "image_relevant": image_relevant,
        "image_unrelated": image_unrelated,
    }
    if not all(math.isfinite(value) for value in scores.values()):
        raise RuntimeError(f"GME semantic startup check returned non-finite values: {scores}")
    if text_relevant <= text_unrelated or image_relevant <= image_unrelated:
        raise RuntimeError(f"GME semantic startup check failed: {scores}")
    return scores


class _State:
    def __init__(
        self,
        encoder: Any,
        auth_token: str,
        health: Dict[str, Any],
        *,
        authenticate_health: bool,
        diagnostic_log: pathlib.Path,
    ) -> None:
        self.encoder = encoder
        self.auth_token = auth_token
        self.health = health
        self.authenticate_health = authenticate_health
        self.diagnostic_log = diagnostic_log
        self.diagnostic_lock = threading.Lock()
        self.lock = threading.Lock()


class _Handler(BaseHTTPRequestHandler):
    server_version = "GME451Sidecar/1"

    def _json(self, status: int, document: Dict[str, Any]) -> None:
        payload = json.dumps(document, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    @property
    def state(self) -> _State:
        return self.server.state  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/health":
            self._json(404, {"error": "not found"})
            return
        if (
            self.state.authenticate_health
            and self.headers.get("Authorization")
            != f"Bearer {self.state.auth_token}"
        ):
            self._json(401, {"error": "unauthorized"})
            return
        self._json(200, self.state.health)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/embed":
            self._json(404, {"error": "not found"})
            return
        if self.headers.get("Authorization") != f"Bearer {self.state.auth_token}":
            self._json(401, {"error": "unauthorized"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json(400, {"error": "invalid content length"})
            return
        if length <= 0 or length > 4 * 1024 * 1024:
            self._json(413, {"error": "request size outside contract"})
            return
        request_id = uuid.uuid4().hex
        raw_request = self.rfile.read(length)
        request: Any = None
        try:
            request = json.loads(raw_request.decode("utf-8"))
            operation = request.get("operation")
            return_type = request.get("return_type")
            if return_type not in {"tensor", "numpy"}:
                raise ValueError("return_type must be tensor or numpy")
            with self.state.lock:
                if operation == "call":
                    output = self.state.encoder(request.get("object"), return_type="tensor")
                elif operation == "text":
                    output = self.state.encoder.encode_text(
                        request.get("text", ""), return_type="tensor"
                    )
                elif operation == "image":
                    output = self.state.encoder.encode_image(
                        request.get("image"), return_type="tensor"
                    )
                elif operation == "multimodal":
                    output = self.state.encoder.encode_multimodal(
                        request.get("text"), request.get("image"), return_type="tensor"
                    )
                else:
                    raise ValueError(f"unsupported operation: {operation!r}")
            output = output.detach().cpu()
            if output.ndim != 2 or output.shape != (1, 1536):
                raise RuntimeError(f"unexpected GME embedding shape: {tuple(output.shape)}")
            self._json(
                200,
                {
                    "embedding": output.tolist(),
                    "shape": [1, 1536],
                    "dtype": str(output.dtype).removeprefix("torch."),
                    "boot_id": self.state.health["boot_id"],
                    "request_id": request_id,
                },
            )
        except Exception as error:  # fail the request closed; never substitute an encoder
            diagnostic = {
                "schema_version": "gme451-request-failure-diagnostic-v1",
                "status": "FAILED_CLOSED",
                "request_id": request_id,
                "time_unix": time.time(),
                "exception_type": type(error).__name__,
                "exception_message": _bounded_text(error),
                "exception_repr": _bounded_text(repr(error)),
                "traceback": _bounded_text(traceback.format_exc(), 16384),
                "request_metadata": _request_metadata(request, len(raw_request)),
                "cuda_memory": _cuda_memory_snapshot(),
                "retry_attempted": False,
                "fallback_attempted": False,
            }
            _append_jsonl(
                self.state.diagnostic_log,
                diagnostic,
                self.state.diagnostic_lock,
            )
            print(
                "[gme451-diagnostic] "
                + json.dumps(diagnostic, ensure_ascii=False, sort_keys=True),
                flush=True,
            )
            self._json(
                400,
                {
                    "schema_version": "gme451-bounded-error-v1",
                    "status": "FAILED_CLOSED",
                    "request_id": request_id,
                    "exception_type": diagnostic["exception_type"],
                    "exception_message": diagnostic["exception_message"],
                    "request_metadata": diagnostic["request_metadata"],
                    "cuda_memory": diagnostic["cuda_memory"],
                    "retry_attempted": False,
                    "fallback_attempted": False,
                },
            )

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[gme451-http] {self.address_string()} {fmt % args}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--overlay-manifest", required=True)
    parser.add_argument("--expected-overlay-manifest-sha256", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--gpu-selector", required=True)
    parser.add_argument("--semantic-image", required=True)
    parser.add_argument("--diagnostic-log", required=True)
    parser.add_argument("--advertised-host", default=None)
    parser.add_argument("--remote-transport-authorization", default=None)
    parser.add_argument("--remote-transport-authorization-sha256", default=None)
    args = parser.parse_args()

    remote_fields = (
        args.advertised_host,
        args.remote_transport_authorization,
        args.remote_transport_authorization_sha256,
    )
    if args.host == "127.0.0.1":
        if any(remote_fields):
            parser.error("localhost GME sidecar must not receive remote transport fields")
        transport = "localhost-http-json-v1"
        receipt_host = "127.0.0.1"
        remote_transport = None
        authenticate_health = False
    else:
        if args.host != "0.0.0.0" or not all(remote_fields):
            parser.error(
                "remote GME sidecar requires --host 0.0.0.0, advertised host, "
                "and exact remote-transport authorization"
            )
        try:
            remote_transport = validate_remote_transport_authorization(
                args.remote_transport_authorization,
                expected_sha256=args.remote_transport_authorization_sha256,
                expected_advertised_host=args.advertised_host,
                expected_port=args.port,
            )
        except Exception as error:
            parser.error(str(error))
        transport = "authenticated-cluster-http-json-v1"
        receipt_host = args.advertised_host
        authenticate_health = True
    distributed_environment = {
        key: os.environ[key]
        for key in (
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "LOCAL_TASK_RANK",
            "MASTER_ADDR",
            "MASTER_PORT",
        )
        if os.environ.get(key) not in (None, "")
    }
    if distributed_environment:
        parser.error(
            "GME sidecar must not inherit policy distributed environment: "
            f"{sorted(distributed_environment)}"
        )
    if os.environ.get("MEMENGINE_GME_BYPASS_VERSION_GUARD") not in (None, "", "0"):
        parser.error("GME version-guard bypass is forbidden in the 4.51 sidecar")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_selector:
        parser.error("GME sidecar GPU selector does not match CUDA_VISIBLE_DEVICES")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        parser.error("GME sidecar requires offline model loading")

    overlay = validate_overlay_manifest(
        args.overlay_manifest,
        expected_sha256=args.expected_overlay_manifest_sha256,
        expected_model_path=args.model_path,
        verify_model_files=True,
    )

    import torch
    import transformers
    from memengine.config.Config import AttributeDict
    from memengine.function.MultiModalEncoder import GMEEncoder

    if transformers.__version__ != "4.51.3":
        raise RuntimeError(
            f"GME sidecar requires Transformers 4.51.3, got {transformers.__version__}"
        )
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"GME sidecar requires exactly one visible policy GPU, got {torch.cuda.device_count()}"
        )
    config = AttributeDict(
        {
            "method": "GMEEncoder",
            "name": "gme-qwen2-vl-2b",
            "dimension": 1536,
            "path": overlay["model_path"],
        }
    )
    encoder = GMEEncoder(config)
    if type(encoder).__name__ != "GMEEncoder":
        raise RuntimeError("GME sidecar encoder class changed")
    report = getattr(encoder, "checkpoint_load_report", None)
    if not isinstance(report, dict) or not (
        report.get("integrity_ok") is True
        and report.get("loading_info_available") is True
        and report.get("model_parameter_key_count") == 729
        and report.get("missing_parameter_key_count") == 0
        and report.get("unexpected_key_count") == 0
        and report.get("mismatched_key_count") == 0
        and report.get("error_message_count") == 0
    ):
        raise RuntimeError(f"GME checkpoint integrity is not exact: {report!r}")
    semantic_scores = _semantic_startup_check(encoder, args.semantic_image)

    boot_id = uuid.uuid4().hex
    auth_token = secrets.token_hex(32)
    health = {
        "status": "READY",
        "boot_id": boot_id,
        "pid": os.getpid(),
        "dimension": 1536,
        "transformers_version": transformers.__version__,
    }
    diagnostic_log = pathlib.Path(args.diagnostic_log).resolve()
    if diagnostic_log.exists() or diagnostic_log.is_symlink():
        raise RuntimeError(f"refusing to overwrite GME diagnostic log: {diagnostic_log}")
    diagnostic_log.parent.mkdir(parents=True, exist_ok=True)
    diagnostic_log.touch(mode=0o600, exist_ok=False)
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    server.daemon_threads = True
    server.state = _State(  # type: ignore[attr-defined]
        encoder,
        auth_token,
        health,
        authenticate_health=authenticate_health,
        diagnostic_log=diagnostic_log,
    )
    receipt = {
        "schema_version": "gme451-embedding-sidecar-receipt-v1",
        "status": "READY",
        "transport": transport,
        "base_url": f"http://{receipt_host}:{args.port}",
        "host": receipt_host,
        "bind_host": args.host,
        "port": args.port,
        "pid": os.getpid(),
        "boot_id": boot_id,
        "auth_token": auth_token,
        "gpu_selector": args.gpu_selector,
        "gpu_uuid": subprocess.check_output(
            ["nvidia-smi", f"--id={args.gpu_selector}", "--query-gpu=uuid",
             "--format=csv,noheader,nounits"],
            text=True,
        ).strip(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
        "slurm_procid": int(os.environ["SLURM_PROCID"]),
        "runtime_cache_root": os.environ.get("LHE_RUNTIME_CACHE_ROOT"),
        "diagnostic_log": str(diagnostic_log),
        "cuda_visible_device_count": torch.cuda.device_count(),
        "transformers_version": transformers.__version__,
        "encoder_class": type(encoder).__name__,
        "encoder_name": "gme-qwen2-vl-2b",
        "dimension": 1536,
        "overlay_manifest": overlay["manifest"],
        "overlay_manifest_sha256": overlay["manifest_sha256"],
        "overlay_root": overlay["overlay_root"],
        "model_path": overlay["model_path"],
        "model_files_sha256": overlay["model_files_sha256"],
        "checkpoint_load_report": report,
        "fallback_allowed": False,
        "version_guard_bypass": False,
        "distributed_environment_absent": True,
        "semantic_startup_check": "PASS",
        "semantic_scores": semantic_scores,
        "ready_unix_time": time.time(),
    }
    if remote_transport is not None:
        receipt["transport_authorization"] = remote_transport["manifest"]
        receipt["transport_authorization_sha256"] = remote_transport[
            "manifest_sha256"
        ]
    _atomic_json(pathlib.Path(args.receipt), receipt)
    print(
        "GME451_SIDECAR_READY "
        f"base_url={receipt['base_url']} boot_id={boot_id} gpu={args.gpu_selector}",
        flush=True,
    )
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
