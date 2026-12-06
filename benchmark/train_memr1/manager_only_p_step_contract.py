"""Fail-closed authorization record for a manager-only training run."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Mapping


AUTHORIZATION_SCHEMA = "manager-only-self-hpo-round2-p-step-authorization-v1"
BASE_COMMIT = "97c33a641d0ddc2c1cb88bcef7ee6a03d4b5db8b"
INITIALIZER_RELATIVE = "artifacts/hf/MemWorld-manager-sft-grpo-mg"
INITIALIZER_ADAPTER_SHA256 = (
    "6b8418b3e68134148e8fff1f9a26fd1608ad37db476451546c12398ccbc72bb5"
)
INITIALIZER_TOKENIZER_SHA256 = (
    "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
)
EPISODES_RELATIVE = "benchmark/episodes/episodes_train15_grpo_session_hierarchical_v1.jsonl"
EPISODES_SHA256 = (
    "83d17cdc04e08056caf7b955886cb3478d5d1adb7f2a38efd57f61be8404657c"
)
SCORER_MANIFEST_SHA256 = (
    "d071258e9b16be8624dc2982b7ea53c4ba337d6be65a27ea837f0346cf3de1d0"
)
FORMAL_EVAL_HARNESS_COMMIT = "e878ec9faaf28df36f50bf262565bf0afbaddb1b"
FORMAL_CONFIG_SHA256 = (
    "d7bb8468229491f9e110bd4d2423ab482187dc42228082c4f8cac373f16c7d4e"
)
H_READY_MANIFEST_SHA256 = (
    "e782a0ae88bb64af4c46d0b34a122a37d88eb498559a544688992c195da2928d"
)
H_SELECTED_CONFIG_SHA256 = (
    "b8a19b1a617d8d0fbe915427e761594b995dd2b00e831439317dffd8825b0dbb"
)
H_SEARCH_EPISODES_SHA256 = (
    "a3591a408f79e2695fc29b919bf207a13b809fd74fcc68ebc0923e713ff31490"
)
REJECTED_H_CANDIDATE = "30552a88135786f516bb77bb29c0b07e90debe42"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")
_MANAGER_ENV = re.compile(r"^MEMORY_R1_[A-Z0-9_]+$")
_FROZEN_ENV_FRAGMENT = re.compile(
    r"ANSWER|RETRIEV|EVIDENCE|SCORER|REWARD|FORMAL|ROUNDING|ENCODER", re.I
)


class ManagerOnlyPStepContractError(RuntimeError):
    """The supplied authorization is incomplete, stale, or out of scope."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _equal(actual: Any, expected: Any, field: str) -> None:
    if actual != expected:
        raise ManagerOnlyPStepContractError(
            f"manager-only P-step {field} mismatch: {actual!r} != {expected!r}"
        )


def _object(document: Mapping[str, Any], field: str) -> Dict[str, Any]:
    value = document.get(field)
    if not isinstance(value, dict):
        raise ManagerOnlyPStepContractError(f"missing {field} object")
    return value


def _sealed_sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ManagerOnlyPStepContractError(f"{field} is not a sealed SHA256")
    return value


def validate_manager_only_p_step_authorization(
    path: str | Path,
    *,
    expected_sha256: str,
    expected_integration_commit: str,
) -> Dict[str, Any]:
    """Validate the exact H winner and frozen P-step recipe or raise."""
    _sealed_sha(expected_sha256, "expected authorization SHA256")
    if not _GIT_SHA.fullmatch(expected_integration_commit):
        raise ManagerOnlyPStepContractError(
            "expected integration commit is not a full Git object name"
        )
    manifest = Path(path)
    if manifest.is_symlink() or not manifest.is_file():
        raise ManagerOnlyPStepContractError(
            f"authorization must be a regular non-symlink file: {manifest}"
        )
    actual_sha256 = file_sha256(manifest)
    _equal(actual_sha256, expected_sha256, "authorization SHA256")
    try:
        document = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ManagerOnlyPStepContractError(
            f"cannot read authorization JSON: {error}"
        ) from error
    if not isinstance(document, dict):
        raise ManagerOnlyPStepContractError("authorization JSON must be an object")

    required = {
        "schema_version": AUTHORIZATION_SCHEMA,
        "status": "AUTHORIZED_FOR_ONE_P_STEP",
        "launch_authorized": True,
        "integration_branch": "line1-manager-only-self-hpo-round2-pstep-v1",
        "integration_commit": expected_integration_commit,
    }
    for field, expected in required.items():
        _equal(document.get(field), expected, field)

    winner = _object(document, "final_h_winner")
    _equal(winner.get("base_commit"), BASE_COMMIT, "final_h_winner.base_commit")
    _equal(winner.get("rounds_complete"), True, "final_h_winner.rounds_complete")
    _equal(winner.get("manager_only"), True, "final_h_winner.manager_only")
    _sealed_sha(winner.get("seal_sha256"), "final_h_winner.seal_sha256")
    if not _GIT_SHA.fullmatch(str(winner.get("commit") or "")):
        raise ManagerOnlyPStepContractError("final_h_winner.commit is not sealed")
    if not winner.get("branch") or not winner.get("seal_path"):
        raise ManagerOnlyPStepContractError("final H winner branch/seal path is missing")
    winner_seal = Path(str(winner["seal_path"]))
    if winner_seal.is_symlink() or not winner_seal.is_file():
        raise ManagerOnlyPStepContractError(
            f"final H winner seal must be a regular non-symlink file: {winner_seal}"
        )
    _equal(
        file_sha256(winner_seal),
        winner["seal_sha256"],
        "final_h_winner live seal SHA256",
    )
    _equal(winner.get("ready_manifest_sha256"), H_READY_MANIFEST_SHA256,
           "final_h_winner.ready_manifest_sha256")
    _equal(winner.get("selected_config_sha256"), H_SELECTED_CONFIG_SHA256,
           "final_h_winner.selected_config_sha256")
    _equal(winner.get("h_search_episodes_sha256"), H_SEARCH_EPISODES_SHA256,
           "final_h_winner.h_search_episodes_sha256")
    _equal(winner.get("rejected_candidate_commit"), REJECTED_H_CANDIDATE,
           "final_h_winner.rejected_candidate_commit")
    for path_field, sha_field in (
        ("ready_manifest_path", "ready_manifest_sha256"),
        ("selected_config_path", "selected_config_sha256"),
    ):
        artifact = Path(str(winner.get(path_field) or ""))
        if artifact.is_symlink() or not artifact.is_file():
            raise ManagerOnlyPStepContractError(
                f"final H {path_field} must be a regular non-symlink file: {artifact}"
            )
        _equal(file_sha256(artifact), winner[sha_field],
               f"final_h_winner live {sha_field}")

    manager_harness = _object(document, "manager_harness")
    _equal(manager_harness.get("training_harness_only"), True,
           "manager_harness.training_harness_only")
    _equal(manager_harness.get("answer_read_changed"), False,
           "manager_harness.answer_read_changed")
    _equal(manager_harness.get("formal_eval_changed"), False,
           "manager_harness.formal_eval_changed")
    runtime_environment = manager_harness.get("runtime_environment")
    if not isinstance(runtime_environment, dict):
        raise ManagerOnlyPStepContractError(
            "manager_harness.runtime_environment must be an exact object"
        )
    for key, value in runtime_environment.items():
        if not isinstance(key, str) or not _MANAGER_ENV.fullmatch(key):
            raise ManagerOnlyPStepContractError(
                f"invalid manager runtime environment key: {key!r}"
            )
        if _FROZEN_ENV_FRAGMENT.search(key):
            raise ManagerOnlyPStepContractError(
                f"manager runtime environment touches frozen read/reward surface: {key}"
            )
        if (
            not isinstance(value, str)
            or "\x00" in value
            or "\n" in value
            or "\t" in value
        ):
            raise ManagerOnlyPStepContractError(
                f"manager runtime environment value must be a single string: {key}"
            )
    _equal(
        runtime_environment,
        {
            "MEMORY_R1_RECONCILIATION_PACKET": "related_v1",
            "MEMORY_R1_PROVENANCE_CLOSURE": "off",
        },
        "manager_harness.runtime_environment",
    )
    _equal(manager_harness.get("provenance_closure_enabled"), False,
           "manager_harness.provenance_closure_enabled")

    initializer = _object(document, "initializer")
    initializer_required = {
        "relative_path": INITIALIZER_RELATIVE,
        "adapter_sha256": INITIALIZER_ADAPTER_SHA256,
        "tokenizer_sha256": INITIALIZER_TOKENIZER_SHA256,
        "lineage": "original_locked_manager_sft_grpo_mg",
        "b2d2_or_e3f8_ablation_checkpoint_allowed": False,
    }
    for field, expected in initializer_required.items():
        _equal(initializer.get(field), expected, f"initializer.{field}")

    recipe = _object(document, "p_step_recipe")
    recipe_required = {
        "dataset": "memgallery",
        "episodes": EPISODES_RELATIVE,
        "episodes_sha256": EPISODES_SHA256,
        "episode_count": 181,
        "policy_training_epochs": 1,
        "expected_optimizer_steps": 23,
        "checkpoint_policy": "unique_epoch_end_only",
        "ddp_world_size": 8,
        "global_episode_groups_per_step": 8,
        "num_generations": 8,
        "global_trajectories_per_full_step": 64,
        "nodes": 2,
        "total_h200_gpus": 16,
        "policy_gpus": 8,
        "bf16_vllm_scorer_gpus": 8,
        "learning_rate": 1e-5,
        "beta": 0.03,
        "reward_version": "r3",
        "granularity": "session",
        "prefix_policy": "greedy_manager",
        "prefix_refresh": "epoch",
        "credit_assignment": "session",
    }
    for field, expected in recipe_required.items():
        _equal(recipe.get(field), expected, f"p_step_recipe.{field}")

    scorer = _object(document, "reward_scorer")
    scorer_required = {
        "manifest_sha256": SCORER_MANIFEST_SHA256,
        "backend": "vllm-openai",
        "precision": "bfloat16",
        "server_receipt_required_per_rank": True,
        "ollama_or_q4_fallback_allowed": False,
        "reselection_allowed": False,
    }
    for field, expected in scorer_required.items():
        _equal(scorer.get(field), expected, f"reward_scorer.{field}")

    train_read = _object(document, "training_reward_read")
    train_read_required = {
        "lineage": "pre-existing-97c33-plus-d071",
        "retriever": "GME cosine Top-10",
        "evidence": "record-level only; no full-round evidence merge",
        "formal_parity_read_imported": False,
        "phantom_citation_shaping_enabled": False,
        "answer_read_ablation_checkpoint_used": False,
    }
    for field, expected in train_read_required.items():
        _equal(train_read.get(field), expected, f"training_reward_read.{field}")

    formal = _object(document, "formal_post_evaluation")
    formal_required = {
        "training_branch_eligible": False,
        "excluded_harness_commit": FORMAL_EVAL_HARNESS_COMMIT,
        "default_config_sha256": FORMAL_CONFIG_SHA256,
        "retriever": "GME cosine Top-10",
        "evidence": "full related original rounds merged/deduplicated in source order",
        "training_read_claimed_identical": False,
    }
    for field, expected in formal_required.items():
        _equal(formal.get(field), expected, f"formal_post_evaluation.{field}")

    capacity = _object(document, "capacity_plan")
    _equal(capacity.get("requested_h200_capacity"), 48, "capacity_plan.requested_h200_capacity")
    _equal(capacity.get("training_h200_gpus"), 16, "capacity_plan.training_h200_gpus")
    _equal(capacity.get("non_training_h200_gpus"), 32,
           "capacity_plan.non_training_h200_gpus")
    _equal(
        capacity.get("non_training_purpose"),
        "H-step paired evaluation before seal and formal validation after checkpoint",
        "capacity_plan.non_training_purpose",
    )
    _equal(
        capacity.get("reason"),
        "trainer is validated only for world8/G8; world-size or rollout-service changes would alter or unvalidate on-policy semantics",
        "capacity_plan.reason",
    )

    return {
        "schema_version": "manager-only-self-hpo-round2-p-step-binding-v1",
        "status": "PASS",
        "authorization": str(manifest.resolve()),
        "authorization_sha256": actual_sha256,
        "integration_commit": expected_integration_commit,
        "winner": winner,
        "manager_harness": manager_harness,
        "initializer": initializer,
        "p_step_recipe": recipe,
        "reward_scorer": scorer,
        "training_reward_read": train_read,
        "formal_post_evaluation": formal,
        "capacity_plan": capacity,
    }
