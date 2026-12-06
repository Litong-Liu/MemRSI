#!/usr/bin/env python3
"""Deterministic gate for audited, session-level expert trajectories."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_DIR = os.path.dirname(THIS_DIR)
REPO_ROOT = os.path.dirname(BENCHMARK_DIR)
for path in (BENCHMARK_DIR, THIS_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from memengine.operation.memory_manager import (  # noqa: E402
    MANAGER_BATCH_JSON_SCHEMA,
    MANAGER_SYSTEM_PROMPT,
    parse_manager_batch_strict,
)
from expert_trajectory_schema import (  # noqa: E402
    EXPERT_AUDIT_SYSTEM_MESSAGE,
    EXPERT_AUDIT_USER_SUFFIX,
    EXPERT_TRAJECTORY_JSON_SCHEMA,
    GENERATION_FORMAT_VERSION,
    INITIAL_SFT_MIXTURE_PERCENT,
    SAMPLE_FAMILIES,
    SCENARIO_TAGS,
    TRAJECTORY_STORAGE_FORMAT,
    validate_action_source_grounding,
    validate_certificate_action_alignment,
    validate_decision_certificate,
    validate_evidence_scope,
    validate_visual_memory_convention,
)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pipeline_code_sha256(retrieval_mode: str) -> str:
    paths = [
        os.path.join(THIS_DIR, "generate_expert_trajectories.py"),
        os.path.join(THIS_DIR, "expert_trajectory_schema.py"),
        os.path.join(BENCHMARK_DIR, "memengine", "operation", "memory_manager.py"),
        os.path.join(THIS_DIR, "episode_memory_env.py"),
        os.path.join(BENCHMARK_DIR, "memengine", "function", "Encoder.py"),
        os.path.join(BENCHMARK_DIR, "memengine", "function", "MultiModalEncoder.py"),
        os.path.join(BENCHMARK_DIR, "memengine", "function", "MultiModalRetrieval.py"),
    ]
    if retrieval_mode in {"planner_gme", "hybrid_gme"}:
        paths.append(
            os.path.join(
                BENCHMARK_DIR, "memengine", "function", "PlannerGMERetrieval.py"
            )
        )
    if retrieval_mode == "hybrid_gme":
        paths.append(
            os.path.join(
                BENCHMARK_DIR, "memengine", "function", "HybridGMERetrieval.py"
            )
        )
    hashes = {
        os.path.relpath(path, REPO_ROOT): _sha256_file(path)
        for path in paths
    }
    return _sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":"))
    )


def _source_image_hash(
    data_dir: str,
    data_name: str,
) -> Dict[str, Any]:
    image_dir = os.path.join(data_dir, "image", data_name)
    paths: List[str] = []
    if os.path.isdir(image_dir):
        for root, _, filenames in os.walk(image_dir):
            paths.extend(os.path.join(root, name) for name in filenames)
    paths.sort()
    digest = hashlib.sha256()
    for path in paths:
        digest.update(os.path.relpath(path, image_dir).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(_sha256_file(path)))
    return {"file_count": len(paths), "sha256": digest.hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory-dir", required=True)
    parser.add_argument(
        "--data-dir",
        default=os.path.join(REPO_ROOT, "data"),
        help="source data directory used to verify dialogue hashes",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["original_gme", "planner_gme", "hybrid_gme"],
        default=None,
    )
    parser.add_argument(
        "--allow-incomplete-dialogues",
        action="store_true",
        help="validate every present dialogue but do not fail when manifest "
             "dialogues have not been generated yet (resumable debug runs)",
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    manifest_path = os.path.join(
        args.trajectory_dir, "_generation_manifest.json"
    )
    if not os.path.exists(manifest_path):
        raise SystemExit(f"[validate] missing {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    expected_prompt_hash = _sha256(MANAGER_SYSTEM_PROMPT.strip())
    expected_schema_hash = _sha256(
        json.dumps(MANAGER_BATCH_JSON_SCHEMA, sort_keys=True, separators=(",", ":"))
    )
    errors: List[str] = []
    if manifest.get("generation_format_version") != GENERATION_FORMAT_VERSION:
        errors.append(
            f"manifest generation_format_version is not "
            f"{GENERATION_FORMAT_VERSION}"
        )
    if manifest.get("trajectory_storage_format") != TRAJECTORY_STORAGE_FORMAT:
        errors.append("manifest trajectory storage format is not current")
    if manifest.get("sample_family") not in SAMPLE_FAMILIES:
        errors.append("manifest sample_family is unsupported")
    if (
        manifest.get("initial_sft_mixture_percent")
        != INITIAL_SFT_MIXTURE_PERCENT
    ):
        errors.append("manifest initial SFT mixture is not 80/15/5")
    fingerprint_identity = dict(manifest)
    recorded_fingerprint = fingerprint_identity.pop(
        "generation_fingerprint", None
    )
    expected_fingerprint = _sha256(
        json.dumps(fingerprint_identity, sort_keys=True, separators=(",", ":"))
    )
    if recorded_fingerprint != expected_fingerprint:
        errors.append("manifest generation fingerprint is internally inconsistent")
    if manifest.get("manager_prompt_sha256") != expected_prompt_hash:
        errors.append("manifest prompt hash does not match current prompt")
    if manifest.get("manager_schema_sha256") != expected_schema_hash:
        errors.append("manifest schema hash does not match current parser")
    expected_expert_schema_hash = _sha256(
        json.dumps(
            EXPERT_TRAJECTORY_JSON_SCHEMA,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    if (
        manifest.get("expert_trajectory_schema_sha256")
        != expected_expert_schema_hash
    ):
        errors.append("manifest expert trajectory schema hash is not current")
    if manifest.get("expert_system_sha256") != _sha256(
        EXPERT_AUDIT_SYSTEM_MESSAGE
    ):
        errors.append("manifest expert audit system message is not current")
    if manifest.get("expert_audit_suffix_sha256") != _sha256(
        EXPERT_AUDIT_USER_SUFFIX
    ):
        errors.append("manifest expert audit user suffix is not current")
    if manifest.get("granularity") != "session":
        errors.append("manifest granularity is not session")
    if args.retrieval_mode and manifest.get("retrieval_mode") != args.retrieval_mode:
        errors.append(
            f"manifest retrieval mode is {manifest.get('retrieval_mode')!r}, "
            f"expected {args.retrieval_mode!r}"
        )
    retrieval_mode = str(manifest.get("retrieval_mode", ""))
    if retrieval_mode in {"original_gme", "planner_gme", "hybrid_gme"}:
        if manifest.get("pipeline_code_sha256") != _pipeline_code_sha256(
            retrieval_mode
        ):
            errors.append("manifest pipeline-code hash does not match current code")
    else:
        errors.append(f"unsupported manifest retrieval mode {retrieval_mode!r}")
    source_hashes = manifest.get("source_dialogue_sha256")
    if not isinstance(source_hashes, dict):
        errors.append("manifest source_dialogue_sha256 is missing")
        source_hashes = {}
    for data_name in list(manifest.get("data_names") or []):
        source_path = os.path.join(
            args.data_dir, "dialog", f"{data_name}.json"
        )
        if not os.path.isfile(source_path):
            errors.append(f"missing source dialogue file: {source_path}")
        elif source_hashes.get(data_name) != _sha256_file(source_path):
            errors.append(f"source dialogue hash mismatch: {data_name}")
    source_image_hashes = manifest.get("source_image_sha256")
    if not isinstance(source_image_hashes, dict):
        errors.append("manifest source_image_sha256 is missing")
        source_image_hashes = {}
    for data_name in list(manifest.get("data_names") or []):
        if source_image_hashes.get(data_name) != _source_image_hash(
            args.data_dir, data_name
        ):
            errors.append(f"source image hash mismatch: {data_name}")

    invalid_sidecars = sorted(
        glob.glob(os.path.join(args.trajectory_dir, "*.invalid.jsonl"))
    )
    if invalid_sidecars:
        errors.append(f"invalid sidecars remain: {invalid_sidecars}")

    files = sorted(glob.glob(os.path.join(args.trajectory_dir, "*.jsonl")))
    files = [path for path in files if not path.endswith(".invalid.jsonl")]
    expected_names = list(manifest.get("data_names") or [])
    found_names: List[str] = []
    action_mix: Counter = Counter()
    type_mix: Counter = Counter()
    family_mix: Counter = Counter()
    sessions = 0
    seen_units = set()
    seen_sample_ids = set()
    prompt_prefix = MANAGER_SYSTEM_PROMPT.strip() + "\n\n"

    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                row: Dict[str, Any] = json.loads(line)
                label = f"{path}:{line_number}"
                name = str(row.get("data_name", ""))
                if name and name not in found_names:
                    found_names.append(name)
                if row.get("generation_fingerprint") != manifest.get(
                    "generation_fingerprint"
                ):
                    errors.append(f"{label}: generation fingerprint mismatch")
                if (
                    row.get("generation_format_version")
                    != GENERATION_FORMAT_VERSION
                ):
                    errors.append(
                        f"{label}: generation format version is not "
                        f"{GENERATION_FORMAT_VERSION}"
                    )
                sample_id = str(row.get("sample_id", "") or "").strip()
                if not sample_id:
                    errors.append(f"{label}: missing sample_id")
                elif sample_id in seen_sample_ids:
                    errors.append(f"{label}: duplicate sample_id {sample_id}")
                if sample_id:
                    seen_sample_ids.add(sample_id)
                if row.get("granularity") != "session":
                    errors.append(f"{label}: non-session row")
                if row.get("retrieval_mode") != manifest.get("retrieval_mode"):
                    errors.append(f"{label}: retrieval mode mismatch")
                sample_family = row.get("sample_family")
                if sample_family != manifest.get("sample_family"):
                    errors.append(f"{label}: sample_family mismatch")
                if sample_family not in SAMPLE_FAMILIES:
                    errors.append(f"{label}: unsupported sample_family")
                else:
                    family_mix[str(sample_family)] += 1
                scenario_tags = row.get("scenario_tags")
                if (
                    not isinstance(scenario_tags, list)
                    or not scenario_tags
                    or any(tag not in SCENARIO_TAGS for tag in scenario_tags)
                    or len(scenario_tags) != len(set(scenario_tags))
                ):
                    errors.append(f"{label}: invalid scenario_tags")
                observation_ids = row.get("observation_ids")
                if not isinstance(observation_ids, list) or not all(
                    isinstance(value, str) and value.strip()
                    for value in observation_ids
                ):
                    errors.append(f"{label}: invalid observation_ids")
                    observation_ids = []
                certificate_errors = validate_decision_certificate(
                    row.get("decision_certificate"),
                    allowed_observation_ids=observation_ids,
                    related_memory_count=(
                        int(row["num_related_memories"])
                        if row.get("num_related_memories") is not None
                        else None
                    ),
                )
                errors.extend(
                    f"{label}: {error}" for error in certificate_errors
                )
                if row.get("bank_provenance") != {
                    "source": "expert",
                    "perturbations": [],
                }:
                    errors.append(f"{label}: invalid bank_provenance")
                if row.get("validation") != {
                    "schema_valid": True,
                    "targets_resolved": True,
                    "source_ids_grounded": True,
                    "visual_convention_valid": True,
                    "execution_exact": True,
                }:
                    errors.append(f"{label}: invalid computed validation flags")
                if not str(row.get("prompt", "")).startswith(prompt_prefix):
                    errors.append(f"{label}: full prompt mismatch")
                if not row.get("valid", False):
                    errors.append(f"{label}: row is not marked valid")
                if not str(row.get("session_id", "")).strip():
                    errors.append(f"{label}: missing session_id")
                if int(row.get("num_observations", 0) or 0) <= 0:
                    errors.append(f"{label}: invalid num_observations")
                key = (name, row.get("unit_index"))
                if key in seen_units:
                    errors.append(f"{label}: duplicate unit {key}")
                seen_units.add(key)

                related_count = row.get("num_related_memories")
                parsed = parse_manager_batch_strict(
                    row.get("completion", ""),
                    related_memory_count=(
                        int(related_count) if related_count is not None else None
                    ),
                )
                if not parsed.valid:
                    errors.append(f"{label}: {parsed.parse_error}")
                    continue
                errors.extend(
                    f"{label}: {error}"
                    for error in validate_certificate_action_alignment(
                        row.get("decision_certificate") or {},
                        parsed.actions,
                    )
                )
                observation_image_ids = row.get("observation_image_ids")
                if not isinstance(observation_image_ids, list) or not all(
                    isinstance(value, str) and value.strip()
                    for value in observation_image_ids
                ) or len(observation_image_ids) != len(
                    set(observation_image_ids)
                ):
                    errors.append(f"{label}: invalid observation_image_ids")
                    observation_image_ids = []
                errors.extend(
                    f"{label}: {error}"
                    for error in validate_visual_memory_convention(
                        parsed.actions,
                        required_observation_image_ids=observation_image_ids,
                    )
                )
                evidence_scope = row.get("evidence_scope")
                scope_errors = validate_evidence_scope(evidence_scope)
                errors.extend(f"{label}: {error}" for error in scope_errors)
                if scope_errors:
                    evidence_scope = {
                        "source_dialogue_ids": [],
                        "source_image_ids": [],
                    }
                errors.extend(
                    f"{label}: {error}"
                    for error in validate_action_source_grounding(
                        parsed.actions,
                        evidence_scope.get("source_dialogue_ids") or [],
                        evidence_scope.get("source_image_ids") or [],
                    )
                )
                expected_operations = [
                    action.operation for action in parsed.actions
                ] or ["NOOP"]
                if row.get("applied_operations") != expected_operations:
                    errors.append(
                        f"{label}: applied_operations does not match completion"
                    )
                if row.get("action_count") != len(parsed.actions):
                    errors.append(f"{label}: action_count does not match completion")
                sessions += 1
                for action in parsed.actions:
                    action_mix[action.operation] += 1
                    if isinstance(action.memory, dict):
                        metadata = action.memory.get("metadata")
                        if isinstance(metadata, dict):
                            type_mix[str(metadata.get("memory_type", ""))] += 1

    missing = [name for name in expected_names if name not in found_names]
    unexpected = [name for name in found_names if name not in expected_names]
    if missing and not args.allow_incomplete_dialogues:
        errors.append(f"missing dialogue outputs: {missing}")
    if unexpected:
        errors.append(f"unexpected dialogue outputs: {unexpected}")
    if sessions == 0:
        errors.append("no valid session samples")

    report = {
        "trajectory_dir": os.path.abspath(args.trajectory_dir),
        "generation_fingerprint": manifest.get("generation_fingerprint"),
        "retrieval_mode": manifest.get("retrieval_mode"),
        "files": files,
        "dialogues": found_names,
        "expected_dialogues": expected_names,
        "missing_dialogues": missing,
        "complete": not missing,
        "sessions": sessions,
        "sample_family_mix": dict(family_mix),
        "initial_sft_mixture_target_percent": INITIAL_SFT_MIXTURE_PERCENT,
        "action_mix": dict(action_mix),
        "memory_type_mix": dict(type_mix),
        "errors": errors,
        "valid": not errors,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(f"[validate] FAILED with {len(errors)} error(s)")


if __name__ == "__main__":
    main()
