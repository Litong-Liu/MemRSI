"""Fail-closed contract for the GME (transformers 4.51) embedding sidecar."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import stat
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Mapping, Optional


class GME451SidecarContractError(RuntimeError):
    pass


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file(path: pathlib.Path, description: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise GME451SidecarContractError(
            f"{description} must be a regular non-symlink file: {path}"
        )


def _load_json(path: pathlib.Path, description: str) -> Dict[str, Any]:
    _regular_file(path, description)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise GME451SidecarContractError(
            f"cannot read {description} {path}: {error}"
        ) from error
    if not isinstance(document, dict):
        raise GME451SidecarContractError(f"{description} must contain a JSON object")
    return document


def validate_overlay_manifest(
    manifest_path: os.PathLike[str] | str,
    *,
    expected_sha256: str,
    expected_model_path: Optional[str] = None,
    verify_model_files: bool = False,
) -> Dict[str, Any]:
    """Validate the pinned compatibility overlay and optionally every model shard."""
    path = pathlib.Path(manifest_path)
    if len(str(expected_sha256)) != 64:
        raise GME451SidecarContractError("GME overlay manifest SHA256 is not sealed")
    document = _load_json(path, "GME overlay manifest")
    actual_sha = _sha256(path)
    if actual_sha != expected_sha256:
        raise GME451SidecarContractError(
            f"GME overlay manifest SHA256 mismatch: {actual_sha} != {expected_sha256}"
        )
    if document.get("schema_version") != "gme451-sidecar-overlay-v1":
        raise GME451SidecarContractError("unsupported GME overlay manifest schema")
    if document.get("status") != "SEALED":
        raise GME451SidecarContractError("GME overlay manifest is not SEALED")
    versions = document.get("required_versions")
    if versions != {
        "huggingface_hub": "0.36.2",
        "tokenizers": "0.21.4",
        "transformers": "4.51.3",
    }:
        raise GME451SidecarContractError(f"unexpected GME overlay versions: {versions!r}")
    runtime = document.get("runtime_contract")
    required_runtime = {
        "host": "127.0.0.1",
        "transport": "localhost-http-json-v1",
        "fallback_allowed": False,
        "version_guard_bypass_allowed": False,
        "receipt_required": True,
        "checkpoint_integrity_required": True,
        "semantic_startup_check_required": True,
    }
    if runtime != required_runtime:
        raise GME451SidecarContractError("GME runtime contract was changed")

    overlay_root = pathlib.Path(str(document.get("overlay_root", "")))
    if not overlay_root.is_dir() or overlay_root.is_symlink():
        raise GME451SidecarContractError(
            f"GME overlay root is missing or a symlink: {overlay_root}"
        )
    artifacts = document.get("overlay_artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise GME451SidecarContractError("GME overlay artifacts are not sealed")
    for relative, expected in sorted(artifacts.items()):
        artifact = overlay_root / relative
        _regular_file(artifact, "GME overlay artifact")
        actual = _sha256(artifact)
        if actual != expected:
            raise GME451SidecarContractError(
                f"GME overlay artifact SHA256 mismatch for {relative}: {actual} != {expected}"
            )

    model = document.get("gme_model")
    if not isinstance(model, dict):
        raise GME451SidecarContractError("GME model contract is missing")
    model_path = pathlib.Path(str(model.get("path", "")))
    if expected_model_path and os.path.realpath(model_path) != os.path.realpath(
        expected_model_path
    ):
        raise GME451SidecarContractError(
            f"GME model path mismatch: {model_path} != {expected_model_path}"
        )
    if (
        model.get("encoder_class") != "GMEEncoder"
        or model.get("encoder_name") != "gme-qwen2-vl-2b"
        or model.get("dimension") != 1536
        or model.get("expected_parameter_key_count") != 729
    ):
        raise GME451SidecarContractError("GME model identity contract was changed")
    model_files = model.get("files")
    if not isinstance(model_files, dict) or len(model_files) < 8:
        raise GME451SidecarContractError("GME model file hashes are incomplete")
    # Always bind the lightweight code/config/index. The server additionally
    # hashes every multi-GB weight shard once before emitting READY.
    for relative, expected in sorted(model_files.items()):
        artifact = model_path / relative
        _regular_file(artifact, "GME model artifact")
        if verify_model_files or not relative.endswith(".safetensors"):
            actual = _sha256(artifact)
            if actual != expected:
                raise GME451SidecarContractError(
                    f"GME model artifact SHA256 mismatch for {relative}: "
                    f"{actual} != {expected}"
                )
    return {
        "manifest": str(path.resolve()),
        "manifest_sha256": actual_sha,
        "overlay_root": str(overlay_root.resolve()),
        "model_path": str(model_path.resolve()),
        "model_files_sha256": dict(model_files),
        "required_versions": dict(versions),
    }


def validate_remote_transport_authorization(
    authorization_path: os.PathLike[str] | str,
    *,
    expected_sha256: str,
    expected_advertised_host: Optional[str] = None,
    expected_port: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate the explicit authorization for authenticated cluster transport.

    The model/overlay seal intentionally remains unchanged.  This second seal
    authorizes only the network placement used by distributed training;
    it cannot relax model identity, receipt binding, bearer authentication, or
    fail-closed behavior.
    """
    path = pathlib.Path(authorization_path)
    if len(str(expected_sha256)) != 64:
        raise GME451SidecarContractError(
            "GME remote-transport authorization SHA256 is not sealed"
        )
    document = _load_json(path, "GME remote-transport authorization")
    actual_sha = _sha256(path)
    if actual_sha != expected_sha256:
        raise GME451SidecarContractError(
            "GME remote-transport authorization SHA256 mismatch: "
            f"{actual_sha} != {expected_sha256}"
        )
    exact = {
        "schema_version": "gme451-authenticated-cluster-transport-v1",
        "status": "SEALED",
        "bind_host": "0.0.0.0",
        "transport": "authenticated-cluster-http-json-v1",
        "authentication": "bearer-token-256-bit",
        "health_authentication_required": True,
        "fallback_allowed": False,
        "proxy_environment_allowed": False,
    }
    for key, expected in exact.items():
        if document.get(key) != expected:
            raise GME451SidecarContractError(
                f"GME remote-transport authorization {key} mismatch"
            )
    host_pattern = document.get("advertised_host_pattern")
    if not isinstance(host_pattern, str) or len(host_pattern) > 256:
        raise GME451SidecarContractError(
            "GME remote-transport advertised-host pattern is invalid"
        )
    try:
        compiled_host_pattern = re.compile(host_pattern)
    except re.error as error:
        raise GME451SidecarContractError(
            f"GME remote-transport advertised-host pattern is invalid: {error}"
        ) from error
    ports = document.get("allowed_ports")
    if (
        not isinstance(ports, list)
        or not ports
        or len(ports) > 256
        or any(not isinstance(port, int) or not 1 <= port <= 65535 for port in ports)
        or len(set(ports)) != len(ports)
    ):
        raise GME451SidecarContractError(
            "GME remote-transport allowed ports are invalid"
        )
    if expected_advertised_host is not None and compiled_host_pattern.fullmatch(
        expected_advertised_host
    ) is None:
        raise GME451SidecarContractError(
            "GME remote-transport advertised host is not authorized: "
            f"{expected_advertised_host!r}"
        )
    if expected_port is not None and expected_port not in ports:
        raise GME451SidecarContractError(
            f"GME remote-transport port is not authorized: {expected_port}"
        )
    return {
        "manifest": str(path.resolve()),
        "manifest_sha256": actual_sha,
        "bind_host": "0.0.0.0",
        "transport": "authenticated-cluster-http-json-v1",
        "advertised_host_pattern": host_pattern,
        "allowed_ports": list(ports),
        "health_authentication_required": True,
    }


def validate_server_receipt(
    receipt_path: os.PathLike[str] | str,
    *,
    overlay_binding: Mapping[str, Any],
    expected_base_url: str,
    expected_gpu_selector: Optional[str] = None,
    require_live_health: bool = True,
    remote_transport_binding: Optional[Mapping[str, Any]] = None,
    expected_slurm_job_id: Optional[str] = None,
    expected_host: Optional[str] = None,
    expected_rank: Optional[int] = None,
    expected_port: Optional[int] = None,
) -> Dict[str, Any]:
    """Bind a live endpoint to the exact sealed, authenticated GME process."""
    path = pathlib.Path(receipt_path)
    if (
        not path.is_file() or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
    ):
        raise GME451SidecarContractError("GME sidecar receipt must be regular mode 0600")
    receipt = _load_json(path, "GME sidecar receipt")
    expected_url = expected_base_url.rstrip("/")
    parsed_url = urllib.parse.urlsplit(expected_url)
    url_host = parsed_url.hostname
    is_local = parsed_url.scheme == "http" and parsed_url.hostname == "127.0.0.1"
    if parsed_url.scheme != "http" or not parsed_url.hostname or parsed_url.port is None:
        raise GME451SidecarContractError("GME expected base URL is invalid")
    if is_local:
        if remote_transport_binding is not None:
            raise GME451SidecarContractError(
                "local GME receipt must not carry remote-transport authorization"
            )
        expected_transport = "localhost-http-json-v1"
        receipt_url_host = "127.0.0.1"
        expected_bind_host = None
    else:
        if remote_transport_binding is None:
            raise GME451SidecarContractError(
                "remote GME receipt requires a sealed transport authorization"
            )
        if (
            remote_transport_binding.get("transport")
            != "authenticated-cluster-http-json-v1"
            or remote_transport_binding.get("health_authentication_required") is not True
        ):
            raise GME451SidecarContractError(
                "remote GME transport binding is incomplete"
            )
        host_pattern = re.compile(
            str(remote_transport_binding.get("advertised_host_pattern", "(?!)"))
        )
        if host_pattern.fullmatch(parsed_url.hostname) is None:
            raise GME451SidecarContractError(
                "remote GME URL host is not authorized"
            )
        if parsed_url.port not in remote_transport_binding.get("allowed_ports", []):
            raise GME451SidecarContractError(
                "remote GME URL port is not authorized"
            )
        expected_transport = "authenticated-cluster-http-json-v1"
        receipt_url_host = parsed_url.hostname
        expected_bind_host = "0.0.0.0"
    checks = {
        "schema_version": "gme451-embedding-sidecar-receipt-v1",
        "status": "READY",
        "transport": expected_transport,
        "base_url": expected_url,
        "host": receipt_url_host,
        "transformers_version": "4.51.3",
        "encoder_class": "GMEEncoder",
        "encoder_name": "gme-qwen2-vl-2b",
        "dimension": 1536,
        "overlay_manifest_sha256": overlay_binding["manifest_sha256"],
        "overlay_root": overlay_binding["overlay_root"],
        "model_path": overlay_binding["model_path"],
        "fallback_allowed": False,
        "version_guard_bypass": False,
        "distributed_environment_absent": True,
        "semantic_startup_check": "PASS",
    }
    for key, expected in checks.items():
        actual = receipt.get(key)
        if actual != expected:
            raise GME451SidecarContractError(
                f"GME receipt {key} mismatch: {actual!r} != {expected!r}"
            )
    if is_local:
        if receipt.get("bind_host") not in (None, "127.0.0.1"):
            raise GME451SidecarContractError("local GME receipt bind host mismatch")
        if receipt.get("transport_authorization_sha256") not in (None, ""):
            raise GME451SidecarContractError(
                "local GME receipt unexpectedly has remote authorization"
            )
    else:
        if receipt.get("bind_host") != expected_bind_host:
            raise GME451SidecarContractError("remote GME receipt bind host mismatch")
        if receipt.get("transport_authorization_sha256") != remote_transport_binding.get(
            "manifest_sha256"
        ):
            raise GME451SidecarContractError(
                "remote GME receipt transport authorization mismatch"
            )
    if expected_gpu_selector is not None and str(receipt.get("gpu_selector")) != str(
        expected_gpu_selector
    ):
        raise GME451SidecarContractError("GME receipt GPU selector mismatch")
    exact_scheduler = {
        "slurm_job_id": expected_slurm_job_id,
        "host": expected_host,
        "slurm_procid": expected_rank,
        "port": expected_port,
    }
    for key, expected in exact_scheduler.items():
        if expected is not None and receipt.get(key) != expected:
            raise GME451SidecarContractError(f"GME receipt {key} binding mismatch")
    if expected_host is not None and url_host != expected_host:
        raise GME451SidecarContractError("GME URL scheduler-host binding mismatch")
    if expected_port is not None and parsed_url.port != expected_port:
        raise GME451SidecarContractError("GME URL scheduler-port binding mismatch")
    gpu_uuid = receipt.get("gpu_uuid")
    if expected_slurm_job_id is not None and (
        not isinstance(gpu_uuid, str) or not gpu_uuid.startswith("GPU-")
    ):
        raise GME451SidecarContractError("GME receipt GPU UUID is invalid")
    report = receipt.get("checkpoint_load_report")
    if not isinstance(report, dict) or not (
        report.get("integrity_ok") is True
        and report.get("loading_info_available") is True
        and report.get("model_parameter_key_count") == 729
        and report.get("missing_parameter_key_count") == 0
        and report.get("unexpected_key_count") == 0
        and report.get("mismatched_key_count") == 0
        and report.get("error_message_count") == 0
    ):
        raise GME451SidecarContractError(
            f"GME receipt checkpoint integrity failed: {report!r}"
        )
    if receipt.get("model_files_sha256") != overlay_binding["model_files_sha256"]:
        raise GME451SidecarContractError("GME receipt model-file binding mismatch")
    boot_id = receipt.get("boot_id")
    if not isinstance(boot_id, str) or len(boot_id) < 32:
        raise GME451SidecarContractError("GME receipt boot_id is invalid")
    if not isinstance(receipt.get("pid"), int) or receipt["pid"] <= 1:
        raise GME451SidecarContractError("GME receipt PID is invalid")
    auth_token = receipt.get("auth_token")
    if (
        not isinstance(auth_token, str)
        or len(auth_token) != 64
        or any(character not in "0123456789abcdef" for character in auth_token)
    ):
        raise GME451SidecarContractError("GME receipt authentication token is invalid")

    if require_live_health:
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            health_request = urllib.request.Request(
                f"{expected_url}/health",
                headers=(
                    {"Authorization": f"Bearer {auth_token}"}
                    if not is_local
                    else {}
                ),
            )
            with opener.open(health_request, timeout=10) as response:
                health = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
            raise GME451SidecarContractError(
                f"GME sidecar health check failed at {expected_url}: {error}"
            ) from error
        if health != {
            "status": "READY",
            "boot_id": boot_id,
            "pid": receipt["pid"],
            "dimension": 1536,
            "transformers_version": "4.51.3",
        }:
            raise GME451SidecarContractError(
                f"GME sidecar health does not match receipt: {health!r}"
            )
    return {
        "status": "PASS",
        "receipt": str(path.resolve()),
        "receipt_sha256": _sha256(path),
        "base_url": expected_url,
        "boot_id": boot_id,
        "pid": receipt["pid"],
        "auth_token": auth_token,
        "transport": expected_transport,
        "transport_authorization_sha256": (
            remote_transport_binding.get("manifest_sha256")
            if remote_transport_binding is not None
            else None
        ),
        "gpu_selector": str(receipt.get("gpu_selector", "")),
        "gpu_uuid": receipt.get("gpu_uuid"),
        "slurm_job_id": receipt.get("slurm_job_id"),
        "slurm_step_id": receipt.get("slurm_step_id"),
        "slurm_procid": receipt.get("slurm_procid"),
        "host": receipt.get("host"),
        "port": receipt.get("port"),
        "overlay_manifest_sha256": overlay_binding["manifest_sha256"],
        "model_path": overlay_binding["model_path"],
        "encoder_class": "GMEEncoder",
        "encoder_name": "gme-qwen2-vl-2b",
        "dimension": 1536,
        "checkpoint_load_report": dict(report),
    }
