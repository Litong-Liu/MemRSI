#!/usr/bin/env python3
"""Convert strict session-level expert trajectories to raw-completion SFT data.

One sample is one complete conversation session. Its completion is a JSON
``actions`` list because one session can justify several memory operations.
The converter accepts one or more audited trajectory pools, requires matching
current prompt/schema contracts, validates certificates separately from the
actions-only target, optionally enforces the initial 80/15/5 family mixture,
checks exact tokenizer lengths, and holds out a whole dialogue.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_DIR = os.path.dirname(THIS_DIR)
REPO_ROOT = os.path.dirname(BENCHMARK_DIR)
for _p in (REPO_ROOT, BENCHMARK_DIR, THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from memengine.operation.memory_manager import (  # noqa: E402
    MANAGER_BATCH_JSON_SCHEMA,
    MANAGER_SYSTEM_PROMPT,
    parse_manager_batch_strict,
)
from expert_trajectory_schema import (  # noqa: E402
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

GENERATION_MANIFEST = "_generation_manifest.json"
SFT_MANIFEST = "_sft_manifest.json"
DEFAULT_VAL_DIALOGUE = "Astronomy_Physics_Scientific_Experiments_Cosmology"
_FULL_PROMPT_PREFIX = MANAGER_SYSTEM_PROMPT.strip() + "\n\n"
_IMAGE_ID_RE = re.compile(r"^[^:/\\]+:IMG_[^:/\\]+$")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_generation_manifest(traj_dir: str) -> Dict[str, Any]:
    path = os.path.join(traj_dir, GENERATION_MANIFEST)
    if not os.path.exists(path):
        raise SystemExit(
            f"[convert] missing {path}. Regenerate this pre-manifest data into "
            "a fresh versioned trajectory directory."
        )
    with open(path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if (
        int(manifest.get("generation_format_version", 0))
        != GENERATION_FORMAT_VERSION
    ):
        raise SystemExit(
            f"[convert] generation manifest is not audited format version "
            f"{GENERATION_FORMAT_VERSION}"
        )
    if manifest.get("trajectory_storage_format") != TRAJECTORY_STORAGE_FORMAT:
        raise SystemExit("[convert] trajectory storage format is not current")
    if manifest.get("sample_family") not in SAMPLE_FAMILIES:
        raise SystemExit("[convert] generation manifest has invalid sample_family")
    if (
        manifest.get("initial_sft_mixture_percent")
        != INITIAL_SFT_MIXTURE_PERCENT
    ):
        raise SystemExit("[convert] generation manifest does not use 80/15/5")
    identity = dict(manifest)
    recorded_fingerprint = identity.pop("generation_fingerprint", None)
    expected_fingerprint = _sha256_text(
        json.dumps(identity, sort_keys=True, separators=(",", ":"))
    )
    if recorded_fingerprint != expected_fingerprint:
        raise SystemExit("[convert] generation manifest fingerprint is inconsistent")
    if not isinstance(manifest.get("source_dialogue_sha256"), dict):
        raise SystemExit("[convert] generation manifest lacks source dialogue hashes")
    if not isinstance(manifest.get("source_image_sha256"), dict):
        raise SystemExit("[convert] generation manifest lacks source image hashes")
    if not manifest.get("pipeline_code_sha256"):
        raise SystemExit("[convert] generation manifest lacks a pipeline-code hash")
    expected_prompt = _sha256_text(MANAGER_SYSTEM_PROMPT.strip())
    expected_schema = _sha256_text(
        json.dumps(MANAGER_BATCH_JSON_SCHEMA, sort_keys=True, separators=(",", ":"))
    )
    if manifest.get("manager_prompt_sha256") != expected_prompt:
        raise SystemExit(
            "[convert] manager prompt hash differs from current inference; regenerate"
        )
    if manifest.get("manager_schema_sha256") != expected_schema:
        raise SystemExit(
            "[convert] manager schema hash differs from the strict parser; regenerate"
        )
    expected_expert_schema = _sha256_text(
        json.dumps(
            EXPERT_TRAJECTORY_JSON_SCHEMA,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    if manifest.get("expert_trajectory_schema_sha256") != expected_expert_schema:
        raise SystemExit(
            "[convert] expert trajectory schema differs from the audit contract"
        )
    if manifest.get("granularity") != "session":
        raise SystemExit(
            f"[convert] expected session trajectories, got "
            f"{manifest.get('granularity')!r}"
        )
    return manifest


def trajectory_paths(traj_dir: str) -> List[str]:
    invalid_sidecars = sorted(
        glob.glob(os.path.join(traj_dir, "*.invalid.jsonl"))
    )
    if invalid_sidecars:
        raise SystemExit(
            f"[convert] invalid trajectory sidecars remain: {invalid_sidecars}"
        )
    paths = sorted(glob.glob(os.path.join(traj_dir, "*.jsonl")))
    paths = [path for path in paths if not path.endswith(".invalid.jsonl")]
    if not paths:
        raise SystemExit(f"[convert] no trajectory JSONL files under {traj_dir}")
    return paths


def load_trajectory_files(
    traj_dir: str,
    manifest: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    paths = trajectory_paths(traj_dir)
    seen_units = set()
    seen_sample_ids = set()
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if (
                    row.get("generation_fingerprint")
                    != manifest["generation_fingerprint"]
                ):
                    raise SystemExit(
                        f"[convert] fingerprint mismatch at {path}:{line_number}"
                    )
                if (
                    row.get("generation_format_version")
                    != GENERATION_FORMAT_VERSION
                ):
                    raise SystemExit(
                        f"[convert] format-version mismatch at {path}:{line_number}"
                    )
                if row.get("sample_family") != manifest.get("sample_family"):
                    raise SystemExit(
                        f"[convert] sample-family mismatch at {path}:{line_number}"
                    )
                sample_id = str(row.get("sample_id", "") or "").strip()
                if not sample_id or sample_id in seen_sample_ids:
                    raise SystemExit(
                        f"[convert] missing/duplicate sample_id at "
                        f"{path}:{line_number}: {sample_id!r}"
                    )
                seen_sample_ids.add(sample_id)
                unit_key = (row.get("data_name"), row.get("unit_index"))
                if unit_key in seen_units:
                    raise SystemExit(
                        f"[convert] duplicate session unit {unit_key} at "
                        f"{path}:{line_number}"
                    )
                seen_units.add(unit_key)
                rows.append(row)
    return rows, paths


def _percentile(values: Sequence[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction)))
    return int(ordered[index])


def _action_mix(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counter: Counter = Counter()
    for row in rows:
        counter.update(row.get("applied_operations") or [])
    return dict(counter)


def _family_mix(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counter = Counter(str(row.get("sample_family", "")) for row in rows)
    return {key: int(value) for key, value in sorted(counter.items()) if key}


def _resolve_observation_images(row: Dict[str, Any]) -> List[Dict[str, str]]:
    """Resolve audited observation image IDs to repository-local image files."""
    data_name = str(row.get("data_name", "") or "").strip()
    image_ids = list(row.get("observation_image_ids") or [])
    if not data_name or os.path.basename(data_name) != data_name:
        raise ValueError(f"unsafe data_name {data_name!r}")

    resolved: List[Dict[str, str]] = []
    for image_id in image_ids:
        if not _IMAGE_ID_RE.fullmatch(image_id):
            raise ValueError(f"unsafe image ID {image_id!r}")
        stem = image_id.replace(":", "_")
        matches: List[str] = []
        for extension in ("jpg", "jpeg", "png", "webp"):
            candidate = os.path.join(
                REPO_ROOT,
                "data",
                "image",
                data_name,
                f"{stem}.{extension}",
            )
            if os.path.isfile(candidate):
                matches.append(candidate)
        if len(matches) != 1:
            raise ValueError(
                f"image {image_id!r} resolved to {len(matches)} files under "
                f"data/image/{data_name}"
            )
        resolved.append(
            {
                "image_id": image_id,
                "path": os.path.relpath(matches[0], REPO_ROOT),
            }
        )
    return resolved


def _select_initial_mixture(
    rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Deterministically select exact 80/15/5 blocks from accepted rows."""
    pools: Dict[str, List[Dict[str, Any]]] = {
        family: [] for family in INITIAL_SFT_MIXTURE_PERCENT
    }
    unexpected = sorted(
        {
            str(row.get("sample_family", ""))
            for row in rows
            if row.get("sample_family") not in pools
        }
    )
    if unexpected:
        raise SystemExit(
            f"[convert] initial mixture cannot contain families: {unexpected}"
        )
    for row in rows:
        pools[str(row["sample_family"])].append(row)

    complete_blocks = min(
        len(pools[family]) // percent
        for family, percent in INITIAL_SFT_MIXTURE_PERCENT.items()
    )
    if complete_blocks <= 0:
        available = {family: len(items) for family, items in pools.items()}
        raise SystemExit(
            "[convert] cannot form one exact 80/15/5 block. Need at least "
            f"{INITIAL_SFT_MIXTURE_PERCENT}; available={available}"
        )

    selected: List[Dict[str, Any]] = []
    for family, percent in INITIAL_SFT_MIXTURE_PERCENT.items():
        ordered = sorted(
            pools[family],
            key=lambda row: _sha256_text(str(row["sample_id"])),
        )
        selected.extend(ordered[: complete_blocks * percent])
    return sorted(
        selected,
        key=lambda row: _sha256_text(str(row["sample_id"]) + ":mixed"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory-dir",
        action="append",
        required=True,
        dest="trajectory_dirs",
        help="repeat for natural, decision-boundary, and stress trajectory pools",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--tokenizer",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="must match the SFT base-model tokenizer",
    )
    parser.add_argument("--max-prompt-length", type=int, default=16384)
    parser.add_argument("--max-completion-length", type=int, default=8192)
    parser.add_argument(
        "--overlength-policy",
        choices=["fail", "drop"],
        default="fail",
        help="fail is safe; drop only after explicitly auditing excluded sessions",
    )
    parser.add_argument(
        "--val-dialogue",
        default=DEFAULT_VAL_DIALOGUE,
        help="complete dialogue held out from SFT training",
    )
    parser.add_argument(
        "--mixture-policy",
        choices=["report", "enforce"],
        default="report",
        help="report keeps every accepted session; enforce deterministically "
             "selects exact 80%% natural / 15%% decision-boundary / 5%% stress "
             "blocks for production SFT",
    )
    parser.add_argument(
        "--include-observation-images",
        action="store_true",
        help="materialize each session's audited observation image IDs and "
             "repository-relative paths for multimodal SFT",
    )
    parser.add_argument(
        "--allow-partial-dialogues",
        action="store_true",
        help="allow an explicitly partial trajectory run while still rejecting "
             "unexpected dialogues and recording the missing dialogues",
    )
    args = parser.parse_args()

    if args.max_prompt_length <= 0 or args.max_completion_length <= 0:
        parser.error("token limits must be positive")
    if not args.val_dialogue:
        parser.error("--val-dialogue is required; random session holdout is forbidden")

    manifests: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    paths: List[str] = []
    seen_sample_ids = set()
    for trajectory_dir in args.trajectory_dirs:
        manifest = load_generation_manifest(trajectory_dir)
        pool_rows, pool_paths = load_trajectory_files(
            trajectory_dir,
            manifest,
        )
        found_names = {str(row.get("data_name", "")) for row in pool_rows}
        expected_names = set(manifest.get("data_names") or [])
        missing_names = sorted(expected_names - found_names)
        unexpected_names = sorted(found_names - expected_names)
        if missing_names:
            if not args.allow_partial_dialogues:
                raise SystemExit(
                    f"[convert] {trajectory_dir} is missing dialogue outputs: "
                    f"{missing_names}"
                )
            print(
                f"[convert] WARNING: explicitly accepting partial trajectory "
                f"directory {trajectory_dir}; missing={missing_names}"
            )
        if unexpected_names:
            raise SystemExit(
                f"[convert] {trajectory_dir} has unexpected dialogues: "
                f"{unexpected_names}"
            )
        duplicates = sorted(
            {
                str(row["sample_id"])
                for row in pool_rows
                if row["sample_id"] in seen_sample_ids
            }
        )
        if duplicates:
            raise SystemExit(
                f"[convert] sample IDs collide across trajectory pools: "
                f"{duplicates[:10]}"
            )
        seen_sample_ids.update(str(row["sample_id"]) for row in pool_rows)
        manifests.append(manifest)
        rows.extend(pool_rows)
        paths.extend(pool_paths)
    print(
        f"[convert] loaded {len(rows)} session samples from {len(paths)} files; "
        f"families={_family_mix(rows)}"
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    kept: List[Dict[str, Any]] = []
    invalid: List[str] = []
    overlength: List[str] = []
    prompt_lengths: List[int] = []
    completion_lengths: List[int] = []

    for row in rows:
        label = f"{row.get('data_name')}:{row.get('session_id')}"
        prompt = row.get("prompt", "")
        completion = row.get("completion", "")
        sample_family = row.get("sample_family")
        if (
            not row.get("valid", False)
            or not prompt
            or not completion
            or row.get("granularity") != "session"
            or not str(row.get("session_id", "")).strip()
        ):
            invalid.append(f"{label}: invalid/empty/non-session row")
            continue
        if sample_family not in SAMPLE_FAMILIES:
            invalid.append(f"{label}: invalid sample_family")
            continue
        scenario_tags = row.get("scenario_tags")
        if (
            not isinstance(scenario_tags, list)
            or not scenario_tags
            or any(tag not in SCENARIO_TAGS for tag in scenario_tags)
            or len(scenario_tags) != len(set(scenario_tags))
        ):
            invalid.append(f"{label}: invalid scenario_tags")
            continue
        observation_ids = row.get("observation_ids")
        if not isinstance(observation_ids, list) or not all(
            isinstance(value, str) and value.strip()
            for value in observation_ids
        ):
            invalid.append(f"{label}: invalid observation_ids")
            continue
        certificate_errors = validate_decision_certificate(
            row.get("decision_certificate"),
            allowed_observation_ids=observation_ids,
            related_memory_count=(
                int(row["num_related_memories"])
                if row.get("num_related_memories") is not None
                else None
            ),
        )
        if certificate_errors:
            invalid.append(f"{label}: {'; '.join(certificate_errors)}")
            continue
        if row.get("bank_provenance") != {
            "source": "expert",
            "perturbations": [],
        }:
            invalid.append(f"{label}: invalid bank_provenance")
            continue
        if row.get("validation") != {
            "schema_valid": True,
            "targets_resolved": True,
            "source_ids_grounded": True,
            "visual_convention_valid": True,
            "execution_exact": True,
        }:
            invalid.append(f"{label}: computed validation flags are not all true")
            continue
        if not prompt.startswith(_FULL_PROMPT_PREFIX):
            raise SystemExit(
                f"[convert] full-prompt parity failure at {label}; regenerate "
                "with the current manager prompt"
            )
        related_count = row.get("num_related_memories")
        parsed = parse_manager_batch_strict(
            completion,
            related_memory_count=(
                int(related_count) if related_count is not None else None
            ),
        )
        if not parsed.valid:
            invalid.append(f"{label}: {parsed.parse_error}")
            continue
        alignment_errors = validate_certificate_action_alignment(
            row.get("decision_certificate") or {},
            parsed.actions,
        )
        if alignment_errors:
            invalid.append(f"{label}: {'; '.join(alignment_errors)}")
            continue
        observation_image_ids = row.get("observation_image_ids")
        if not isinstance(observation_image_ids, list) or not all(
            isinstance(value, str) and value.strip()
            for value in observation_image_ids
        ) or len(observation_image_ids) != len(set(observation_image_ids)):
            invalid.append(f"{label}: invalid observation_image_ids")
            continue
        observation_images: List[Dict[str, str]] = []
        if args.include_observation_images:
            try:
                observation_images = _resolve_observation_images(row)
            except ValueError as exc:
                invalid.append(f"{label}: {exc}")
                continue
        visual_errors = validate_visual_memory_convention(
            parsed.actions,
            required_observation_image_ids=observation_image_ids,
        )
        if visual_errors:
            invalid.append(f"{label}: {'; '.join(visual_errors)}")
            continue
        evidence_scope = row.get("evidence_scope")
        scope_errors = validate_evidence_scope(evidence_scope)
        if scope_errors:
            invalid.append(f"{label}: {'; '.join(scope_errors)}")
            continue
        grounding_errors = validate_action_source_grounding(
            parsed.actions,
            evidence_scope.get("source_dialogue_ids") or [],
            evidence_scope.get("source_image_ids") or [],
        )
        if grounding_errors:
            invalid.append(f"{label}: {'; '.join(grounding_errors)}")
            continue
        expected_operations = [
            action.operation for action in parsed.actions
        ] or ["NOOP"]
        if row.get("applied_operations") != expected_operations:
            invalid.append(
                f"{label}: applied_operations does not match completion"
            )
            continue
        if row.get("action_count") != len(parsed.actions):
            invalid.append(f"{label}: action_count does not match completion")
            continue

        prompt_tokens = len(
            tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
        )
        completion_tokens = len(
            tokenizer(completion, add_special_tokens=False, truncation=False)["input_ids"]
        )
        prompt_lengths.append(prompt_tokens)
        completion_lengths.append(completion_tokens)
        if (
            prompt_tokens > args.max_prompt_length
            or completion_tokens > args.max_completion_length
        ):
            overlength.append(
                f"{label}: prompt={prompt_tokens}, completion={completion_tokens}"
            )
            if args.overlength_policy == "drop":
                continue

        kept.append(
            {
                "prompt": prompt,
                "completion": completion,
                "data_name": row.get("data_name", ""),
                "session_id": row.get("session_id", ""),
                "sample_id": row.get("sample_id", ""),
                "sample_family": sample_family,
                "applied_operations": list(row.get("applied_operations") or []),
                "images": observation_images,
            }
        )

    if invalid:
        preview = "\n  ".join(invalid[:10])
        raise SystemExit(
            f"[convert] {len(invalid)} rows failed strict validation:\n  {preview}"
        )
    if overlength and args.overlength_policy == "fail":
        preview = "\n  ".join(overlength[:10])
        raise SystemExit(
            f"[convert] {len(overlength)} rows exceed the configured SFT limits. "
            "Raise converter and trainer limits together, or explicitly choose "
            f"--overlength-policy drop after review:\n  {preview}"
        )

    train = [row for row in kept if row["data_name"] != args.val_dialogue]
    val = [row for row in kept if row["data_name"] == args.val_dialogue]
    if not val:
        raise SystemExit(
            f"[convert] held-out dialogue {args.val_dialogue!r} is absent. Generate "
            f"it with --extra-dialogues {args.val_dialogue}; random session leakage "
            "is not allowed."
        )
    if not train:
        raise SystemExit("[convert] training split is empty")
    train_family_mix_before = _family_mix(train)
    if args.mixture_policy == "enforce":
        train = _select_initial_mixture(train)

    print(
        "[convert] token lengths "
        f"prompt p50/p90/max={_percentile(prompt_lengths, .5)}/"
        f"{_percentile(prompt_lengths, .9)}/{max(prompt_lengths, default=0)}, "
        f"completion p50/p90/max={_percentile(completion_lengths, .5)}/"
        f"{_percentile(completion_lengths, .9)}/{max(completion_lengths, default=0)}"
    )
    print(
        f"[convert] TRAIN sessions={len(train)} "
        f"families={_family_mix(train)} actions={_action_mix(train)}"
    )
    print(
        f"[convert] VAL   sessions={len(val)} "
        f"families={_family_mix(val)} actions={_action_mix(val)}"
    )

    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "train.jsonl")
    val_path = os.path.join(args.out_dir, "val.jsonl")

    def dump(path: str, items: Sequence[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            for item in items:
                output = {
                    "prompt": item["prompt"],
                    "completion": item["completion"],
                }
                if args.include_observation_images:
                    output["images"] = item["images"]
                handle.write(
                    json.dumps(
                        output,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    dump(train_path, train)
    dump(val_path, val)
    sft_manifest = {
        "source_generation_fingerprints": [
            manifest["generation_fingerprint"] for manifest in manifests
        ],
        "source_trajectory_dirs": [
            os.path.abspath(path) for path in args.trajectory_dirs
        ],
        "tokenizer": args.tokenizer,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "val_dialogue": args.val_dialogue,
        "train_sessions": len(train),
        "val_sessions": len(val),
        "mixture_policy": args.mixture_policy,
        "initial_sft_mixture_target_percent": INITIAL_SFT_MIXTURE_PERCENT,
        "train_family_mix_before_selection": train_family_mix_before,
        "train_family_mix": _family_mix(train),
        "val_family_mix": _family_mix(val),
        "train_action_mix": _action_mix(train),
        "val_action_mix": _action_mix(val),
        "input_mode": (
            "multimodal_observation_images"
            if args.include_observation_images
            else "text_only"
        ),
        "train_examples_with_images": sum(bool(row["images"]) for row in train),
        "val_examples_with_images": sum(bool(row["images"]) for row in val),
        "max_images_per_example": max(
            (len(row["images"]) for row in kept),
            default=0,
        ),
        "allow_partial_dialogues": args.allow_partial_dialogues,
        "missing_dialogues_by_source": {
            os.path.abspath(path): sorted(
                set(manifest.get("data_names") or [])
                - {
                    str(row.get("data_name", ""))
                    for row in rows
                    if row.get("generation_fingerprint")
                    == manifest["generation_fingerprint"]
                }
            )
            for path, manifest in zip(args.trajectory_dirs, manifests)
        },
    }
    with open(os.path.join(args.out_dir, SFT_MANIFEST), "w", encoding="utf-8") as handle:
        json.dump(sft_manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"[convert] wrote {len(train)} train -> {train_path}")
    print(f"[convert] wrote {len(val)} val   -> {val_path}")


if __name__ == "__main__":
    main()
