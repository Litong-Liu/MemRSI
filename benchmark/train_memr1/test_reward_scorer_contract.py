from __future__ import annotations

import hashlib
import json
import os
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from reward_scorer_contract import (
    Q4_BLOB_SHA256,
    RewardScorerContractError,
    validate_authenticated_remote_reward_scorer_receipt,
    validate_model_integrity_manifest,
    validate_reward_scorer_manifest,
    validate_reward_scorer_server_receipt,
)
from authenticated_vllm_remote_gateway import (
    _Handler as GatewayHandler,
    _State as GatewayState,
    redacted_gateway_receipt,
)
from authenticated_vllm_loopback_proxy import (
    _Handler as ProxyHandler,
    _State as ProxyState,
    redacted_proxy_receipt,
)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_fixture(tmp_path: Path) -> tuple[Path, Path]:
    model = tmp_path / "model"
    model.mkdir()
    write_json(model / "config.json", {"dtype": "bfloat16"})
    write_json(model / "tokenizer_config.json", {"chat_template": "frozen"})
    (model / "chat_template.jinja").write_text("{{ messages }}\n")
    write_json(
        model / "model.safetensors.index.json",
        {"weight_map": {"x": "model-00001.safetensors"}},
    )
    (model / "model-00001.safetensors").write_bytes(b"weights")

    artifact = tmp_path / "artifact"
    raw = artifact / "selected" / "raw"
    raw.mkdir(parents=True)
    generation = {
        "seed": 42,
        "temperature": 0.0,
        "top_p": 1.0,
        "answer_think": False,
        "answer_num_ctx": 32768,
        "answer_num_predict": 256,
        "answer_backend": "vllm-in-process-bfloat16",
        "answer_model": str(model.resolve()),
        "answer_precision": "bfloat16",
        "answer_output_extraction": "strict-single-turn-v1",
    }
    for index in range(15):
        write_json(raw / f"dialogue-{index:02d}.json", {"generation": generation})
        write_json(raw / f"dialogue-{index:02d}.complete.json", {"status": "complete"})
    provenance = {
        "answer_backends": ["vllm-in-process-bfloat16"],
        "answer_models": [str(model.resolve())],
        "answer_precisions": ["bfloat16"],
        "answer_output_extractions": ["strict-single-turn-v1"],
        "answer_contracts": ["strict-single-turn-v1"],
    }
    counts = {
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
    selected_audit = artifact / "selected_audit.json"
    write_json(
        selected_audit,
        {
            "schema_version": "memory-line1-reward-scorer-audit-v1",
            "metric_role": "train_search_reward_only_not_formal_eval",
            "status": "PASS",
            "raw_dir": str(raw.resolve()),
            "checks": {"complete": True, "valid": True},
            "counts": counts,
            "aggregates": {"episode_macro_f1": 0.61},
            "provenance": provenance,
        },
    )
    losing_audit = artifact / "losing_audit.json"
    write_json(losing_audit, {"status": "FAIL"})
    manifest = artifact / "reward_scorer_frontier.json"
    write_json(
        manifest,
        {
            "schema_version": "memory-line1-proposal-reward-frontier-v1",
            "metric_role": "train_search_reward_only_not_formal_eval",
            "selected_audit": str(selected_audit.resolve()),
            "selected_audit_sha256": digest(selected_audit),
            "selected_episode_macro_f1": 0.61,
            "selected_provenance": provenance,
            "audited_candidates": [
                {
                    "audit": str(selected_audit.resolve()),
                    "audit_sha256": digest(selected_audit),
                    "status": "PASS",
                },
                {
                    "audit": str(losing_audit.resolve()),
                    "audit_sha256": digest(losing_audit),
                    "status": "FAIL",
                },
            ],
        },
    )
    return manifest, model


def validate(manifest: Path, model: Path, **overrides):
    values = {
        "answerer_backend": "vllm-openai",
        "answerer_model_name": str(model),
        "answerer_think": "off",
        "answerer_num_ctx": 32768,
        "answerer_max_tokens": 256,
        "answerer_image_max_pixels": 1003520,
        "seed": 42,
    }
    values.update(overrides)
    return validate_reward_scorer_manifest(manifest, **values)


def test_selected_bf16_scorer_binds_manifest_audit_and_contract(tmp_path: Path) -> None:
    manifest, model = make_fixture(tmp_path)
    receipt = validate(manifest, model)
    assert receipt["status"] == "PASS"
    assert receipt["manifest_sha256"] == digest(manifest)
    assert receipt["contract"]["output_extraction"] == "strict-single-turn-v1"
    assert receipt["contract"]["image_max_pixels"] == 1003520


def test_required_manifest_sha_prevents_reselection(tmp_path: Path) -> None:
    manifest, model = make_fixture(tmp_path)
    expected = digest(manifest)
    receipt = validate(
        manifest,
        model,
        expected_manifest_sha256=expected,
    )
    assert receipt["manifest_sha256"] == expected
    with pytest.raises(RewardScorerContractError, match="manifest SHA"):
        validate(
            manifest,
            model,
            expected_manifest_sha256="0" * 64,
        )
    with pytest.raises(RewardScorerContractError, match="64 lowercase hex"):
        validate(
            manifest,
            model,
            expected_manifest_sha256="not-a-sha",
        )
    with pytest.raises(RewardScorerContractError, match="64 lowercase hex"):
        validate(
            manifest,
            model,
            expected_manifest_sha256=expected.upper(),
        )


def test_live_server_receipt_is_bound_to_manifest_model_and_endpoint(tmp_path: Path) -> None:
    manifest, model = make_fixture(tmp_path)
    binding = validate(manifest, model)
    endpoint = "http://scorer-node:18000/v1"
    server = tmp_path / "server.json"
    write_json(
        server,
        {
            "schema_version": "memory-line1-vllm-openai-reward-server-v1",
            "status": "READY",
            "reward_scorer_manifest_sha256": binding["manifest_sha256"],
            "openai_base_url": endpoint,
            "model_root": str(model.resolve()),
            "model_metadata_files": binding["model_identity"]["metadata_files"],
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
            "host": "scorer-node",
            "port": 18000,
        },
    )
    value = validate_reward_scorer_server_receipt(
        binding, server, answerer_base_url=endpoint
    )
    assert value["sha256"] == digest(server)
    with pytest.raises(RewardScorerContractError, match="live scorer endpoint"):
        validate_reward_scorer_server_receipt(
            binding, server, answerer_base_url="http://some-other-server:18000/v1"
        )


def test_selected_q4_scorer_requires_exact_legacy_transport_and_blob(tmp_path: Path) -> None:
    manifest, model = make_fixture(tmp_path)
    value = json.loads(manifest.read_text())
    audit_path = Path(value["selected_audit"])
    audit = json.loads(audit_path.read_text())
    provenance = {
        "answer_backends": ["ollama-0.21.2"],
        "answer_models": ["qwen3.5:9b"],
        "answer_precisions": ["Q4_K_M"],
        "answer_output_extractions": ["97c33a6-legacy"],
        "answer_contracts": ["legacy"],
    }
    audit["provenance"] = provenance
    raw = Path(audit["raw_dir"])
    for trace in raw.glob("dialogue-*.json"):
        row = json.loads(trace.read_text())
        if "generation" not in row:
            continue
        row["generation"].update(
            {
                "answer_backend": "ollama-0.21.2",
                "answer_model": "qwen3.5:9b",
                "answer_precision": "Q4_K_M",
                "answer_output_extraction": "97c33a6-legacy",
                "answer_blob_sha256": Q4_BLOB_SHA256,
            }
        )
        write_json(trace, row)
    write_json(audit_path, audit)
    value["selected_audit_sha256"] = digest(audit_path)
    value["selected_provenance"] = provenance
    value["audited_candidates"][0]["audit_sha256"] = digest(audit_path)
    write_json(manifest, value)
    blob = tmp_path / f"sha256-{Q4_BLOB_SHA256}"
    blob.write_bytes(b"sealed q4 fixture")

    receipt = validate(
        manifest,
        model,
        answerer_backend="ollama",
        answerer_model_name="qwen3.5:9b",
        answerer_artifact_path=blob,
    )
    assert receipt["selected_profile"] == "q4-dec52-ollama-legacy"
    assert receipt["contract"]["output_extraction"] == "97c33a6-legacy"
    assert receipt["selected_h_step_provenance"]["answer_contracts"] == ["legacy"]

    with pytest.raises(RewardScorerContractError, match="P-step transport"):
        validate(
            manifest,
            model,
            answerer_backend="vllm-openai",
            answerer_model_name="qwen3.5:9b",
            answerer_artifact_path=blob,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("answerer_backend", "ollama"),
        ("answerer_think", "on"),
        ("answerer_num_ctx", 8192),
        ("answerer_max_tokens", None),
        ("answerer_image_max_pixels", 1234),
        ("seed", 7),
    ],
)
def test_p_step_contract_mismatch_fails_closed(
    tmp_path: Path, field: str, value: object
) -> None:
    manifest, model = make_fixture(tmp_path)
    with pytest.raises(RewardScorerContractError, match="mismatch"):
        validate(manifest, model, **{field: value})


def test_selected_audit_sha_mismatch_fails_closed(tmp_path: Path) -> None:
    manifest, model = make_fixture(tmp_path)
    value = json.loads(manifest.read_text())
    value["selected_audit_sha256"] = "0" * 64
    write_json(manifest, value)
    with pytest.raises(RewardScorerContractError, match="audit SHA"):
        validate(manifest, model)


def test_raw_generation_provenance_drift_fails_closed(tmp_path: Path) -> None:
    manifest, model = make_fixture(tmp_path)
    value = json.loads(manifest.read_text())
    audit = Path(value["selected_audit"])
    raw = Path(json.loads(audit.read_text())["raw_dir"])
    trace = raw / "dialogue-00.json"
    row = json.loads(trace.read_text())
    row["generation"]["answer_num_predict"] = 4096
    write_json(trace, row)
    with pytest.raises(RewardScorerContractError, match="answer_num_predict"):
        validate(manifest, model)


def test_model_integrity_binds_all_four_weight_shards_and_rejects_tamper(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    names = ["config.json", "model.safetensors.index.json", "tokenizer_config.json",
             "chat_template.jinja"] + [f"model-{index:05d}.safetensors" for index in range(4)]
    for index, name in enumerate(names):
        (model / name).write_bytes(f"artifact-{index}".encode())
    files = [{
        "path": name,
        "bytes": (model / name).stat().st_size,
        "sha256": digest(model / name),
    } for name in names]
    manifest = tmp_path / "integrity.json"
    write_json(manifest, {
        "schema_version": "qwen35-9b-bf16-model-integrity-v1",
        "status": "SEALED", "model_root": str(model.resolve()), "files": files,
    })
    receipt = validate_model_integrity_manifest(
        manifest, expected_sha256=digest(manifest),
        expected_model_root=model, verify_files=True,
    )
    assert receipt["files_verified"] is True
    (model / "model-00002.safetensors").write_bytes(b"tampered")
    with pytest.raises(RewardScorerContractError, match="model (bytes|SHA)"):
        validate_model_integrity_manifest(
            manifest, expected_sha256=digest(manifest),
            expected_model_root=model, verify_files=True,
        )


def test_authenticated_gateway_and_loopback_proxy_hide_raw_tokens(capsys) -> None:
    upstream_key = "1" * 64
    client_key = "2" * 64

    class UpstreamHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.headers.get("Authorization") != f"Bearer {upstream_key}":
                self.send_response(401); self.end_headers(); return
            payload = json.dumps({"data": [{"id": "sealed-model"}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload))); self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            return

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), GatewayHandler)
    gateway.daemon_threads = True
    gateway.state = GatewayState(  # type: ignore[attr-defined]
        f"http://127.0.0.1:{upstream.server_port}/v1", upstream_key,
        client_key, "a" * 32, "b" * 64, 12345,
    )
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler)
    proxy.daemon_threads = True
    proxy.state = ProxyState(  # type: ignore[attr-defined]
        f"http://127.0.0.1:{gateway.server_port}/v1", client_key, "c" * 32
    )
    servers = (upstream, gateway, proxy)
    threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in servers]
    for thread in threads:
        thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        gateway_url = f"http://127.0.0.1:{gateway.server_port}/v1/models"
        wrong = urllib.request.Request(
            gateway_url, headers={"Authorization": "Bearer " + "9" * 64}
        )
        with pytest.raises(urllib.error.HTTPError) as error:
            opener.open(wrong, timeout=5)
        assert error.value.code == 401
        request = urllib.request.Request(
            gateway_url, headers={"Authorization": f"Bearer {client_key}"}
        )
        with opener.open(request, timeout=5) as response:
            assert json.load(response)["data"][0]["id"] == "sealed-model"
        with opener.open(
            f"http://127.0.0.1:{proxy.server_port}/v1/models", timeout=5
        ) as response:
            assert json.load(response)["data"][0]["id"] == "sealed-model"
    finally:
        for server in reversed(servers):
            server.shutdown(); server.server_close()
        for thread in threads:
            thread.join(timeout=5)

    fake_receipt = Path("/tmp/upstream-receipt.json")
    gateway_receipt = redacted_gateway_receipt(
        advertised_host="gpu-unit", bind_host="0.0.0.0", port=18000,
        boot_id="a" * 32, pid=os.getpid(), upstream_pid=12345, nonce="b" * 64,
        client_api_key_file=Path("/tmp/key.secret"),
        client_api_key_sha256=hashlib.sha256(client_key.encode()).hexdigest(),
        upstream_api_key_sha256=hashlib.sha256(upstream_key.encode()).hexdigest(),
    )
    proxy_receipt = redacted_proxy_receipt(
        port=20000, upstream_base_url="http://gpu-unit:18000/v1",
        upstream_receipt=fake_receipt, upstream_receipt_sha256="d" * 64,
        api_key_sha256=hashlib.sha256(client_key.encode()).hexdigest(),
        boot_id="c" * 32, pid=os.getpid(),
    )
    persisted = json.dumps([gateway_receipt, proxy_receipt]) + capsys.readouterr().out
    assert upstream_key not in persisted
    assert client_key not in persisted


def test_authenticated_scorer_receipt_binds_scheduler_and_rejects_stale_boot(
    tmp_path: Path, monkeypatch,
) -> None:
    key = "3" * 64
    key_path = tmp_path / "gateway.secret"
    key_path.write_text(key + "\n")
    key_path.chmod(0o600)
    receipt_path = tmp_path / "scorer.json"
    receipt = {
        "transport_security": "authenticated-remote-gateway-v1",
        "model_integrity_manifest_sha256": "a" * 64,
        "api_key_file": str(key_path),
        "api_key_sha256": hashlib.sha256(key.encode()).hexdigest(),
        "gateway_boot_id": "b" * 32,
        "gateway_pid": 2345,
        "gateway_nonce": "c" * 64,
        "server_pid": 1234,
        "openai_base_url": "http://gpu-unit:18000/v1",
        "slurm_job_id": "2058418",
        "slurm_step_id": "7",
        "slurm_procid": 0,
        "host": "gpu-unit",
        "port": 18000,
        "gpu_probe": {"gpu_uuid": "GPU-unit"},
    }
    write_json(receipt_path, receipt)

    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def read(self):
            return json.dumps({
                "status": "READY", "boot_id": receipt["gateway_boot_id"],
                "pid": receipt["gateway_pid"], "upstream_pid": receipt["server_pid"],
                "nonce": receipt["gateway_nonce"],
            }).encode()

    class Opener:
        def open(self, request, timeout):
            assert request.headers["Authorization"] == f"Bearer {key}"
            return Response()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: Opener())
    binding = validate_authenticated_remote_reward_scorer_receipt(
        receipt_path, expected_model_integrity_manifest_sha256="a" * 64,
        expected_slurm_job_id="2058418", expected_host="gpu-unit",
        expected_rank=0, expected_port=18000,
    )
    assert binding["gpu_uuid"] == "GPU-unit"
    with pytest.raises(RewardScorerContractError, match="scheduler-host"):
        validate_authenticated_remote_reward_scorer_receipt(
            receipt_path, expected_model_integrity_manifest_sha256="a" * 64,
            expected_slurm_job_id="2058418", expected_host="gpu-other",
            expected_rank=0, expected_port=18000,
        )

    class StaleResponse(Response):
        def read(self):
            value = json.loads(super().read())
            value["boot_id"] = "d" * 32
            return json.dumps(value).encode()

    class StaleOpener(Opener):
        def open(self, request, timeout): return StaleResponse()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: StaleOpener())
    with pytest.raises(RewardScorerContractError, match="live boot"):
        validate_authenticated_remote_reward_scorer_receipt(
            receipt_path, expected_model_integrity_manifest_sha256="a" * 64,
            expected_slurm_job_id="2058418", expected_host="gpu-unit",
            expected_rank=0, expected_port=18000,
        )
