"""Fail-closed binding between P-step GRPO and the selected H-step scorer.

The selector's manifest is the authority for which TRAIN/search reward scorer
won.  This module verifies its audit SHA, terminal gates, provenance, and the
byte-identical generation contract before any policy model is loaded.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping

from cluster_hosts import is_service_host


SCHEMA = "memory-line1-proposal-reward-frontier-v1"
AUDIT_SCHEMA = "memory-line1-reward-scorer-audit-v1"
METRIC_ROLE = "train_search_reward_only_not_formal_eval"
EXPECTED_COUNTS = {
    "dialogues": 15,
    "completion_manifests": 15,
    "episodes": 181,
    "qas": 1091,
    "duplicate_episode_keys": 0,
    "empty_answers": 0,
    "visible_control_token_answers": 0,
    "control_token_events": 0,
    "unclosed_thinking_events": 0,
}
BF16_PROVENANCE = {
    "answer_backends": ["vllm-in-process-bfloat16"],
    "answer_precisions": ["bfloat16"],
    "answer_output_extractions": ["strict-single-turn-v1"],
    "answer_contracts": ["strict-single-turn-v1"],
}
BF16_GENERATION = {
    "seed": 42,
    "temperature": 0.0,
    "top_p": 1.0,
    "answer_think": False,
    "answer_num_ctx": 32768,
    "answer_num_predict": 256,
    "answer_backend": "vllm-in-process-bfloat16",
    "answer_precision": "bfloat16",
    "answer_output_extraction": "strict-single-turn-v1",
}
Q4_BLOB_SHA256 = "dec52a44569a2a25341c4e4d3fee25846eed4f6f0b936278e3a3c900bb99d37c"
Q4_PROVENANCE = {
    "answer_backends": ["ollama-0.21.2"],
    "answer_models": ["qwen3.5:9b"],
    "answer_precisions": ["Q4_K_M"],
    "answer_output_extractions": ["97c33a6-legacy"],
    # Generic audit derives this from score_one_qa.answer_output_contract,
    # whereas answer_output_extractions comes from the raw generation receipt.
    "answer_contracts": ["legacy"],
}
Q4_GENERATION = {
    "seed": 42,
    "temperature": 0.0,
    "top_p": 1.0,
    "answer_think": False,
    "answer_num_ctx": 32768,
    "answer_num_predict": 256,
    "answer_backend": "ollama-0.21.2",
    "answer_precision": "Q4_K_M",
    "answer_output_extraction": "97c33a6-legacy",
    "answer_blob_sha256": Q4_BLOB_SHA256,
}


class RewardScorerContractError(RuntimeError):
    """The selected reward scorer is incomplete, changed, or incompatible."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model_integrity_manifest(
    manifest_path: str | Path,
    *,
    expected_sha256: str,
    expected_model_root: str | Path,
    verify_files: bool,
) -> dict[str, Any]:
    """Bind the BF16 scorer to metadata and every actual weight shard."""
    path = Path(manifest_path).expanduser().resolve()
    if sha256(path) != expected_sha256:
        raise RewardScorerContractError("model-integrity manifest SHA mismatch")
    document = _load_object(path, "model-integrity manifest")
    _require_equal(
        document.get("schema_version"),
        "qwen35-9b-bf16-model-integrity-v1",
        "model-integrity schema",
    )
    _require_equal(document.get("status"), "SEALED", "model-integrity status")
    root = Path(str(document.get("model_root") or "")).resolve()
    _require_equal(str(root), str(Path(expected_model_root).resolve()), "model root")
    files = document.get("files")
    if not isinstance(files, list) or len(files) < 8:
        raise RewardScorerContractError("model-integrity file list is incomplete")
    seen = set()
    bound = []
    for row in files:
        if not isinstance(row, dict):
            raise RewardScorerContractError("invalid model-integrity file row")
        relative = str(row.get("path") or "")
        if not relative or relative in seen or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise RewardScorerContractError("unsafe model-integrity relative path")
        seen.add(relative)
        artifact = root / relative
        if not artifact.is_file() or artifact.is_symlink():
            raise RewardScorerContractError(f"model artifact is absent or unsafe: {artifact}")
        _require_equal(artifact.stat().st_size, row.get("bytes"), f"model bytes {relative}")
        expected = str(row.get("sha256") or "")
        if len(expected) != 64:
            raise RewardScorerContractError(f"model SHA is invalid: {relative}")
        if verify_files:
            _require_equal(sha256(artifact), expected, f"model SHA {relative}")
        bound.append({"path": relative, "bytes": artifact.stat().st_size, "sha256": expected})
    shards = [row for row in bound if row["path"].endswith(".safetensors")]
    if len(shards) != 4:
        raise RewardScorerContractError("model-integrity manifest must bind four weight shards")
    return {
        "status": "PASS",
        "manifest": str(path),
        "manifest_sha256": expected_sha256,
        "model_root": str(root),
        "files": bound,
        "files_verified": bool(verify_files),
    }


def validate_authenticated_remote_reward_scorer_receipt(
    receipt_path: str | Path,
    *,
    expected_model_integrity_manifest_sha256: str,
    expected_slurm_job_id: str | None = None,
    expected_host: str | None = None,
    expected_rank: int | None = None,
    expected_port: int | None = None,
) -> dict[str, Any]:
    """Validate remote vLLM auth without returning or logging the secret."""
    path = Path(receipt_path).expanduser().resolve()
    receipt = _load_object(path, "authenticated reward scorer receipt")
    _require_equal(
        receipt.get("transport_security"),
        "authenticated-remote-gateway-v1",
        "transport security",
    )
    _require_equal(
        receipt.get("model_integrity_manifest_sha256"),
        expected_model_integrity_manifest_sha256,
        "model-integrity manifest SHA",
    )
    key_path = Path(str(receipt.get("api_key_file") or "")).resolve()
    if not key_path.is_file() or key_path.is_symlink():
        raise RewardScorerContractError("reward scorer API-key file is absent or unsafe")
    if stat.S_IMODE(key_path.stat().st_mode) != 0o600:
        raise RewardScorerContractError("reward scorer API-key file mode is not 0600")
    api_key = key_path.read_text(encoding="utf-8").strip()
    if len(api_key) != 64 or any(character not in "0123456789abcdef" for character in api_key):
        raise RewardScorerContractError("reward scorer API key is invalid")
    key_sha = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    _require_equal(receipt.get("api_key_sha256"), key_sha, "API-key hash")
    boot_id = receipt.get("gateway_boot_id")
    gateway_pid = receipt.get("gateway_pid")
    nonce = receipt.get("gateway_nonce")
    if not isinstance(boot_id, str) or len(boot_id) != 32:
        raise RewardScorerContractError("reward scorer gateway boot ID is invalid")
    if not isinstance(gateway_pid, int) or gateway_pid <= 1:
        raise RewardScorerContractError("reward scorer gateway PID is invalid")
    if not isinstance(nonce, str) or len(nonce) != 64:
        raise RewardScorerContractError("reward scorer gateway nonce is invalid")
    base_url = str(receipt.get("openai_base_url") or "").rstrip("/")
    parsed_url = urllib.parse.urlsplit(base_url)
    if not is_service_host(parsed_url.hostname or ""):
        raise RewardScorerContractError("reward scorer gateway URL is not a service host")
    if parsed_url.scheme != "http" or parsed_url.hostname is None or parsed_url.port is None:
        raise RewardScorerContractError("reward scorer gateway URL is invalid")
    if expected_host is not None and (
        parsed_url.hostname != expected_host or receipt.get("host") != expected_host
    ):
        raise RewardScorerContractError("reward scorer scheduler-host binding mismatch")
    if expected_port is not None and (
        parsed_url.port != expected_port or receipt.get("port") != expected_port
    ):
        raise RewardScorerContractError("reward scorer scheduler-port binding mismatch")
    exact_scheduler = {
        "slurm_job_id": expected_slurm_job_id,
        "host": expected_host,
        "slurm_procid": expected_rank,
        "port": expected_port,
    }
    for field, expected in exact_scheduler.items():
        if expected is not None and receipt.get(field) != expected:
            raise RewardScorerContractError(f"reward scorer {field} binding mismatch")
    gpu_uuid = (receipt.get("gpu_probe") or {}).get("gpu_uuid")
    if not isinstance(gpu_uuid, str) or not gpu_uuid.startswith("GPU-"):
        raise RewardScorerContractError("reward scorer GPU UUID is invalid")
    health_request = urllib.request.Request(
        f"{base_url.removesuffix('/v1')}/health",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(health_request, timeout=10) as response:
            health = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
        raise RewardScorerContractError(
            f"authenticated reward scorer gateway health failed: {error}"
        ) from error
    if health != {
        "status": "READY",
        "boot_id": boot_id,
        "pid": gateway_pid,
        "upstream_pid": receipt.get("server_pid"),
        "nonce": nonce,
    }:
        raise RewardScorerContractError("reward scorer gateway live boot binding mismatch")
    return {
        "status": "PASS",
        "receipt": str(path),
        "receipt_sha256": sha256(path),
        "openai_base_url": base_url,
        "api_key_file": str(key_path),
        "api_key_sha256": key_sha,
        "model_integrity_manifest_sha256": expected_model_integrity_manifest_sha256,
        "gateway_boot_id": boot_id,
        "gateway_pid": gateway_pid,
        "gateway_nonce": nonce,
        "slurm_job_id": receipt.get("slurm_job_id"),
        "slurm_step_id": receipt.get("slurm_step_id"),
        "slurm_procid": receipt.get("slurm_procid"),
        "host": receipt.get("host"),
        "port": receipt.get("port"),
        "gpu_uuid": gpu_uuid,
    }


def validate_reward_scorer_client_proxy_receipt(
    proxy_receipt_path: str | Path,
    *,
    upstream_receipt_path: str | Path,
    expected_client_base_url: str,
    expected_model_integrity_manifest_sha256: str,
    require_live_health: bool = True,
) -> dict[str, Any]:
    """Bind the frozen unauthenticated client to an authenticated loopback proxy."""
    upstream = validate_authenticated_remote_reward_scorer_receipt(
        upstream_receipt_path,
        expected_model_integrity_manifest_sha256=(
            expected_model_integrity_manifest_sha256
        ),
    )
    path = Path(proxy_receipt_path).expanduser().resolve()
    receipt = _load_object(path, "reward scorer client-proxy receipt")
    expected_url = expected_client_base_url.rstrip("/")
    if not expected_url.startswith("http://127.0.0.1:"):
        raise RewardScorerContractError("reward scorer client proxy must be loopback")
    checks = {
        "schema_version": "reward-scorer-auth-loopback-proxy-v1",
        "status": "READY",
        "client_base_url": expected_url,
        "upstream_base_url": upstream["openai_base_url"],
        "upstream_receipt_sha256": upstream["receipt_sha256"],
        "api_key_sha256": upstream["api_key_sha256"],
    }
    for key, expected in checks.items():
        _require_equal(receipt.get(key), expected, f"client-proxy {key}")
    if require_live_health:
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"{expected_url.removesuffix('/v1')}/health", timeout=10) as response:
                health = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
            raise RewardScorerContractError(
                f"reward scorer client-proxy health failed: {error}"
            ) from error
        if health.get("status") != "READY" or health.get("boot_id") != receipt.get("boot_id"):
            raise RewardScorerContractError("reward scorer client-proxy health mismatch")
    return {
        "status": "PASS",
        "receipt": str(path),
        "receipt_sha256": sha256(path),
        "client_base_url": expected_url,
        "upstream_base_url": upstream["openai_base_url"],
        "api_key_sha256": upstream["api_key_sha256"],
        "boot_id": receipt.get("boot_id"),
    }


def _load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RewardScorerContractError(f"cannot read {label}: {path}: {error}") from error
    if not isinstance(value, dict):
        raise RewardScorerContractError(f"{label} must be one JSON object: {path}")
    return value


def _canonical_sha(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise RewardScorerContractError(
            f"selected reward scorer {label} mismatch: {actual!r} != {expected!r}"
        )


def _model_metadata_receipt(model_root: Path) -> dict[str, Any]:
    if not model_root.is_dir():
        raise RewardScorerContractError(f"selected scorer model is absent: {model_root}")
    required = (
        "config.json",
        "model.safetensors.index.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    )
    files = []
    for name in required:
        path = model_root / name
        if not path.is_file():
            raise RewardScorerContractError(
                f"selected scorer model metadata is incomplete: {path}"
            )
        files.append({"path": name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    index = _load_object(model_root / "model.safetensors.index.json", "model index")
    shards = sorted(set((index.get("weight_map") or {}).values()))
    if not shards:
        raise RewardScorerContractError("selected scorer model index contains no shards")
    shard_files = []
    for name in shards:
        path = model_root / str(name)
        if not path.is_file() or path.stat().st_size <= 0:
            raise RewardScorerContractError(f"selected scorer model shard is absent: {path}")
        # Hashing ~20 GB on every DDP rank would delay startup substantially.
        # The byte hashes of the manifest/config/tokenizer bind the layout; the
        # exact shard names and sizes are recorded for a rank-0 launch receipt.
        shard_files.append({"path": str(name), "bytes": path.stat().st_size})
    return {
        "root": str(model_root),
        "metadata_files": files,
        "weight_shards": shard_files,
        "metadata_contract_sha256": _canonical_sha({"files": files, "shards": shard_files}),
    }


def validate_reward_scorer_manifest(
    manifest_path: str | Path,
    *,
    answerer_backend: str,
    answerer_model_name: str,
    answerer_think: str,
    answerer_num_ctx: int,
    answerer_max_tokens: int | None,
    answerer_image_max_pixels: int,
    seed: int,
    answerer_artifact_path: str | Path | None = None,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate and return a serializable P-step scorer binding receipt."""

    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise RewardScorerContractError(f"reward scorer manifest is absent: {path}")
    manifest_sha = sha256(path)
    if expected_manifest_sha256 is not None:
        expected_manifest_sha256 = str(expected_manifest_sha256)
        if (
            len(expected_manifest_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in expected_manifest_sha256
            )
        ):
            raise RewardScorerContractError(
                "required reward scorer manifest SHA256 must be 64 lowercase hex characters"
            )
        _require_equal(manifest_sha, expected_manifest_sha256, "manifest SHA")
    manifest = _load_object(path, "reward scorer manifest")
    _require_equal(manifest.get("schema_version"), SCHEMA, "manifest schema")
    _require_equal(manifest.get("metric_role"), METRIC_ROLE, "metric role")
    _require_equal(answerer_think, "off", "thinking mode")
    _require_equal(answerer_num_ctx, 32768, "context length")
    _require_equal(answerer_max_tokens, 256, "maximum output tokens")
    _require_equal(answerer_image_max_pixels, 1003520, "image pixel cap")
    _require_equal(seed, 42, "seed")

    audited = manifest.get("audited_candidates")
    if not isinstance(audited, list) or len(audited) != 2:
        raise RewardScorerContractError(
            "reward scorer manifest must bind exactly two terminal candidate audits"
        )
    for row in audited:
        if not isinstance(row, Mapping):
            raise RewardScorerContractError("invalid audited candidate row")
        candidate = Path(str(row.get("audit") or "")).expanduser().resolve()
        if not candidate.is_file() or sha256(candidate) != row.get("audit_sha256"):
            raise RewardScorerContractError(f"candidate audit SHA mismatch: {candidate}")
        if row.get("status") not in {"PASS", "FAIL"}:
            raise RewardScorerContractError(f"candidate audit is not terminal: {candidate}")

    audit_path = Path(str(manifest.get("selected_audit") or "")).expanduser().resolve()
    if not audit_path.is_file():
        raise RewardScorerContractError(f"selected scorer audit is absent: {audit_path}")
    audit_sha = sha256(audit_path)
    _require_equal(audit_sha, manifest.get("selected_audit_sha256"), "audit SHA")
    audit = _load_object(audit_path, "selected scorer audit")
    _require_equal(audit.get("schema_version"), AUDIT_SCHEMA, "audit schema")
    _require_equal(audit.get("metric_role"), METRIC_ROLE, "audit metric role")
    _require_equal(audit.get("status"), "PASS", "audit status")
    checks = audit.get("checks")
    if not isinstance(checks, dict) or not checks or not all(checks.values()):
        raise RewardScorerContractError("selected scorer did not pass every audit gate")
    counts = audit.get("counts") or {}
    for key, expected in EXPECTED_COUNTS.items():
        _require_equal(counts.get(key), expected, f"audit count {key}")
    selected_score = float(manifest.get("selected_episode_macro_f1"))
    audited_score = float((audit.get("aggregates") or {}).get("episode_macro_f1"))
    if not math.isclose(selected_score, audited_score, rel_tol=0.0, abs_tol=1e-15):
        raise RewardScorerContractError("selected score does not match the bound audit")
    _require_equal(
        manifest.get("selected_provenance"), audit.get("provenance"), "provenance binding"
    )
    provenance = audit.get("provenance") or {}
    if provenance == BF16_PROVENANCE | {"answer_models": provenance.get("answer_models")}:
        profile = "bf16-vllm-strict"
        expected_provenance = BF16_PROVENANCE
        expected_generation = BF16_GENERATION
        expected_transport = "vllm-openai"
        output_extraction = "strict-single-turn-v1"
        precision = "bfloat16"
    elif provenance == Q4_PROVENANCE:
        profile = "q4-dec52-ollama-legacy"
        expected_provenance = Q4_PROVENANCE
        expected_generation = Q4_GENERATION
        expected_transport = "ollama"
        output_extraction = "97c33a6-legacy"
        precision = "Q4_K_M"
    else:
        raise RewardScorerContractError(
            "selected scorer provenance is neither the audited BF16/strict nor "
            "exact dec52/Q4/legacy contract"
        )
    for key, expected in expected_provenance.items():
        _require_equal(provenance.get(key), expected, f"provenance {key}")
    _require_equal(answerer_backend, expected_transport, "P-step transport")
    models = provenance.get("answer_models")
    if not isinstance(models, list) or len(models) != 1:
        raise RewardScorerContractError("selected scorer must bind exactly one answer model")
    selected_model = str(models[0])
    if profile == "bf16-vllm-strict":
        model_root = Path(selected_model).expanduser().resolve()
        requested_model = Path(answerer_model_name).expanduser().resolve()
        _require_equal(str(requested_model), str(model_root), "answer model path")
        scorer_identity = _model_metadata_receipt(model_root)
    else:
        _require_equal(answerer_model_name, selected_model, "answer model tag")
        if not answerer_artifact_path:
            raise RewardScorerContractError(
                "selected dec52/Q4 scorer requires --reward-scorer-model-artifact"
            )
        blob = Path(answerer_artifact_path).expanduser().resolve()
        if not blob.is_file() or blob.stat().st_size <= 0:
            raise RewardScorerContractError(f"selected Q4 blob is absent: {blob}")
        _require_equal(blob.name, f"sha256-{Q4_BLOB_SHA256}", "Q4 blob name")
        scorer_identity = {
            "model_tag": selected_model,
            "blob": str(blob),
            "bytes": blob.stat().st_size,
            "required_sha256": Q4_BLOB_SHA256,
            "hash_enforcement": "exact Ollama launcher before server start",
        }

    raw_dir = Path(str(audit.get("raw_dir") or "")).expanduser().resolve()
    if not raw_dir.is_dir():
        raise RewardScorerContractError(f"selected scorer raw directory is absent: {raw_dir}")
    if (raw_dir / "INVALID_FOR_PROPOSAL.json").exists():
        raise RewardScorerContractError("selected scorer raw directory has an INVALID marker")
    raw_paths = sorted(
        candidate for candidate in raw_dir.glob("*.json")
        if not candidate.name.endswith(".complete.json")
    )
    _require_equal(len(raw_paths), 15, "raw dialogue count")
    generations = []
    for raw_path in raw_paths:
        generation = _load_object(raw_path, "selected raw scorer trace").get("generation")
        if not isinstance(generation, dict):
            raise RewardScorerContractError(f"raw scorer trace lacks generation: {raw_path}")
        for key, expected in expected_generation.items():
            _require_equal(generation.get(key), expected, f"raw generation {key}")
        if profile == "bf16-vllm-strict":
            raw_model = str(Path(str(generation.get("answer_model"))).expanduser().resolve())
            expected_model = str(model_root)
        else:
            raw_model = generation.get("answer_model")
            expected_model = selected_model
        _require_equal(raw_model, expected_model, "raw generation model")
        generations.append(generation)
    unique_generations = {
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for row in generations
    }
    _require_equal(len(unique_generations), 1, "raw generation contract cardinality")

    return {
        "schema_version": "memory-line1-p-step-reward-scorer-binding-v1",
        "status": "PASS",
        "manifest": str(path),
        "manifest_sha256": manifest_sha,
        "selected_audit": str(audit_path),
        "selected_audit_sha256": audit_sha,
        "selected_episode_macro_f1": selected_score,
        "selected_h_step_provenance": provenance,
        "selected_raw_dir": str(raw_dir),
        "selected_raw_generation_contract_sha256": _canonical_sha(generations[0]),
        "selected_profile": profile,
        "p_step_transport": expected_transport,
        "contract": {
            "model": selected_model if profile.startswith("q4-") else str(model_root),
            "precision": precision,
            "prompt": (
                "frozen CheckpointScorer prompt + strict-single-turn-v1 constraint"
                if profile == "bf16-vllm-strict"
                else "frozen historical CheckpointScorer prompt"
            ),
            "thinking": False,
            "context_tokens": 32768,
            "maximum_output_tokens": 256,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "output_extraction": output_extraction,
            "image_max_pixels": 1003520,
        },
        "model_identity": scorer_identity,
    }


def validate_reward_scorer_server_receipt(
    binding: Mapping[str, Any],
    receipt_path: str | Path,
    *,
    answerer_base_url: str,
) -> dict[str, Any]:
    """Bind the live scorer transport receipt to the already-validated winner."""

    path = Path(receipt_path).expanduser().resolve()
    receipt = _load_object(path, "reward scorer server receipt")
    _require_equal(receipt.get("status"), "READY", "server status")
    _require_equal(
        receipt.get("reward_scorer_manifest_sha256"),
        binding.get("manifest_sha256"),
        "server manifest SHA",
    )
    profile = binding.get("selected_profile")
    if profile == "bf16-vllm-strict":
        _require_equal(
            receipt.get("schema_version"),
            "memory-line1-vllm-openai-reward-server-v1",
            "server schema",
        )
        endpoint_key = "openai_base_url"
        expected = {
            "model_root": (binding.get("contract") or {}).get("model"),
            "precision": "bfloat16",
            "thinking": False,
            "context_tokens": 32768,
            "maximum_output_tokens_enforced_by_client": 256,
            "temperature_enforced_by_client": 0.0,
            "top_p_enforced_by_client": 1.0,
            "seed": 42,
            "image_max_pixels_enforced_by_client": 1003520,
            "maximum_images_per_request": 20,
            "strict_output_extraction_enforced_by_client": "strict-single-turn-v1",
        }
        _require_equal(
            receipt.get("model_metadata_files"),
            (binding.get("model_identity") or {}).get("metadata_files"),
            "server model metadata",
        )
    elif profile == "q4-dec52-ollama-legacy":
        _require_equal(
            receipt.get("schema_version"),
            "memory-line1-ollama-dec52-reward-server-v1",
            "server schema",
        )
        endpoint_key = "ollama_base_url"
        expected = {
            "model_tag": "qwen3.5:9b",
            "model_blob": (binding.get("model_identity") or {}).get("blob"),
            "model_blob_sha256": Q4_BLOB_SHA256,
            "ollama_binary_sha256": (
                "6a49115196a04f1eec851f5f32e84dfa12f406de551e92d22a738e497945ea3a"
            ),
            "precision": "Q4_K_M",
            "thinking": False,
            "context_tokens": 32768,
            "maximum_output_tokens": 256,
            "temperature": 0.0,
            "seed": 42,
            "output_extraction": "97c33a6-legacy",
            "image_max_pixels_enforced_by_client": 1003520,
        }
    else:
        raise RewardScorerContractError(f"unknown selected profile: {profile!r}")
    for key, value in expected.items():
        _require_equal(receipt.get(key), value, f"server receipt {key}")
    _require_equal(
        str(answerer_base_url).rstrip("/"),
        str(receipt.get(endpoint_key) or "").rstrip("/"),
        "live scorer endpoint",
    )
    return {
        "path": str(path),
        "sha256": sha256(path),
        "schema_version": receipt["schema_version"],
        "endpoint": receipt[endpoint_key],
        "host": receipt.get("host"),
        "port": receipt.get("port"),
        "slurm_job_id": receipt.get("slurm_job_id"),
        "slurm_step_id": receipt.get("slurm_step_id"),
        "gpu_probe": receipt.get("gpu_probe"),
    }
