#!/usr/bin/env python3
"""
train_manager_grpo_episodes.py — State-Conditioned GRPO (SC-GRPO) trainer for the
memory manager, plus the credit-assignment modes of the evolution rounds
(see docs/TRAINING.md and docs/EVOLUTION.md).

WHY A CUSTOM LOOP (not TRL GRPOTrainer)
---------------------------------------
The prompt at turn t+1 depends on the memory bank produced by the manager's
action at turn t (related-memory retrieval from the LIVE bank). TRL generates
completions from STATIC dataset prompts and cannot interleave generation with
environment steps. So we drive generation + environment + GRPO update by hand.
The pieces that ARE reusable live in episode_rollout.py / episode_memory_env.py;
this file adds the gradient update.

ONE OPTIMIZER STEP = ONE EPISODE = ONE GRPO GROUP
-------------------------------------------------
    1. rollout_episode(): G rollouts of the episode from the IDENTICAL prefix
       bank (episode_rollout.py). Each turn: batched generate over the G live
       prompts -> apply each action to its own bank.
    2. compute_episode_rewards(): R_g = meanF1_g * (1 - lambda_len*length_frac_g)
       through the frozen reader (episode_memory_env.CheckpointScorer).
    3. group_advantages(): A_g = (R_g - mean_G) / (std_G + eps)   [plain GRPO]
    4. Per-decision validity gate:
           A_{g,t} = min(A_g, 0) - lambda_valid     if turn t is INVALID
                   = A_g                              otherwise
       "invalid" = action_log["valid_action"] is False, which covers BOTH
       unparseable/missing-field JSON AND semantically invalid actions
       (e.g. UPDATE/DELETE whose target indices do not resolve). The min(.,0)
       guarantees an invalid completion is never REINFORCED by a winning
       rollout; the -lambda adds a consistent push away from invalid output.
    5. Loss over every (prompt, completion) pair of the group:
           per_token_loss = -(ratio * A_{g,t}) + beta * KL_k3
           ratio = exp(logp - logp.detach())          # ==1 in value, carries grad
           KL_k3 = exp(logp_ref - logp) - (logp_ref - logp) - 1   # >=0, Schulman
       logp_ref is the BASE model (LoRA adapter disabled) — no second 7B copy.
       Loss is token-mean over the whole group, gradient-accumulated across the
       G*T pairs (each pair: 1 policy forward w/ grad + 1 ref forward no-grad,
       backward immediately to free the graph), then ONE optimizer step.

ON-POLICY / DROPOUT NOTE
------------------------
We sample and immediately update (mu=1 inner step), so the importance ratio is
1 in value and no PPO clipping is needed (the ratio trick above just routes the
gradient). For the recomputed logp to match the sampling distribution, LoRA
dropout DEFAULTS TO 0.0 here (so train() and eval() are identical); raise it
only if you understand the resulting train/sample mismatch.

DEVICE PLACEMENT
----------------
Single-node runs place the policy with device_map=auto. The distributed
(--ddp) path exposes exactly one policy GPU per rank and reaches the BF16
answer scorer and the GME sidecar over the network.

USAGE: see docs/TRAINING.md (SC-GRPO) and docs/EVOLUTION.md (credit modes).
--smoke runs a few episodes for one epoch and exits.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import pathlib
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_DIR = os.path.dirname(THIS_DIR)
REPO_ROOT = os.path.dirname(BENCHMARK_DIR)
RUN_DIR = os.path.join(BENCHMARK_DIR, "run")
for _p in (REPO_ROOT, BENCHMARK_DIR, RUN_DIR, THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from episode_memory_env import CheckpointScorer, read_episodes_jsonl  # noqa: E402
from action_counterfactuals import (  # noqa: E402
    compare_semantic_banks,
    leave_one_action_out_trace,
)
from action_difference_rewards import (  # noqa: E402
    CoalitionScoreCacheEntry,
    OrderedPrefixScoreCacheEntry,
    attach_coalition_diagnostics,
    attach_ordered_prefix_diagnostics,
    difference_diagnostic_rows,
    score_bounded_action_differences,
    score_ordered_prefix_deletion_paths,
    score_provenance_coalition_interactions,
)
from episode_rollout import (  # noqa: E402
    EpisodeRollout,
    TurnRecord,
    compute_episode_rewards,
    group_advantages,
    rollforward_dialogue_prefixes,
    rollout_episode,
    rollout_chunked_session_episode,
    rollout_session_episode,
)
from memory_ops import json_safe  # noqa: E402
from memengine.operation import manager_pixels  # noqa: E402  (OPTIONAL pixel_instruction mode)
from gradient_accumulation import rescale_partial_window_gradients  # noqa: E402
from hierarchical_credit import (  # noqa: E402
    action_field_spans,
    attribute_action_coalitions_from_actions,
    attribute_actions,
    compose_hierarchical_advantages,
    compose_v3_field_advantages,
    gate_action_attributions,
    group_action_mass_conserving_field_token_advantages,
    group_mean_conserving_field_token_advantages,
    prepare_v3_rollout_credit,
    token_advantages,
    valid_for_action_span_credit,
    valid_for_policy_credit,
)
from sft_field_objective import (  # noqa: E402
    decision_field_token_groups_from_offsets,
    field_normalized_sft_loss,
)
from loao_action_credit import (  # noqa: E402
    apply_state_transition_trunk_branch_credit,
    compare_action_routing_to_baseline,
    group_center_loao_scores,
    project_action_mass_to_tokens,
    route_adaptive_final_state_anchored_loao,
    route_final_state_anchored_loao,
    route_group_centered_fallback,
)
from prefix_cache_contract import load_prefix_cache, write_prefix_cache  # noqa: E402
from learning_objective_contract import (  # noqa: E402
    FIXTURE_ABS_TOLERANCE,
    KL_DENOMINATOR_FIXTURE,
    KL_K3_FIXTURE,
    REWARD_FIXTURE,
    canonical_sha256,
    deterministic_kl_fixtures,
    objective_source_identity,
    validate_contract_document,
)


QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT = (
    "final_state_anchored_loao_v1_with_per_qa_sign_coherence"
)
PROVENANCE_COALITION_CREDIT_ASSIGNMENT = (
    "final_state_anchored_loao_v1_with_provenance_coalition_interaction"
)
ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT = (
    "fixed_order_canonical_ordered_prefix_omission_path_v3"
)
STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT = (
    "final_state_anchored_loao_v1_with_state_transition_trunk_branch"
)


LOAO_CREDIT_ASSIGNMENTS = frozenset({
    "loao_action_v1",
    "loao_group_fallback_v1",
    "final_state_anchored_loao_v1",
    "final_state_anchored_loao_v1_with_operation_priority",
    "final_state_anchored_loao_v1_with_adaptive_boundaries",
    "final_state_anchored_loao_v1_with_density_aware_adaptive_boundaries",
    "final_state_anchored_loao_v1_with_confidence_aware_shrinkage",
    "final_state_anchored_loao_v1_with_support_confined_variance_control",
    QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT,
    PROVENANCE_COALITION_CREDIT_ASSIGNMENT,
    ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT,
    STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT,
})

FINAL_STATE_ANCHORED_LOAO_ASSIGNMENTS = frozenset({
    "final_state_anchored_loao_v1",
    "final_state_anchored_loao_v1_with_operation_priority",
    "final_state_anchored_loao_v1_with_adaptive_boundaries",
    "final_state_anchored_loao_v1_with_density_aware_adaptive_boundaries",
    "final_state_anchored_loao_v1_with_confidence_aware_shrinkage",
    "final_state_anchored_loao_v1_with_support_confined_variance_control",
    QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT,
    PROVENANCE_COALITION_CREDIT_ASSIGNMENT,
    ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT,
    STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT,
})

ADAPTIVE_BOUNDARY_LOAO_ASSIGNMENTS = frozenset({
    "final_state_anchored_loao_v1_with_adaptive_boundaries",
    "final_state_anchored_loao_v1_with_density_aware_adaptive_boundaries",
    "final_state_anchored_loao_v1_with_confidence_aware_shrinkage",
    "final_state_anchored_loao_v1_with_support_confined_variance_control",
    QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT,
    PROVENANCE_COALITION_CREDIT_ASSIGNMENT,
    ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT,
    STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT,
})


SFT_REPLAY_SCHEDULE_MODES = ("legacy_target_bucket", "v6_sequence")


def linked_ordered_prefix_activation_evidence(
    *,
    candidate_scores: Sequence[Sequence[Optional[float]]],
    baseline_scores: Sequence[Sequence[Optional[float]]],
    operations_by_pair: Sequence[Sequence[str]],
    candidate_weights: Sequence[Sequence[Optional[float]]],
    baseline_weights: Sequence[Sequence[Optional[float]]],
    ordered_components_by_pair: Sequence[Sequence[Sequence[int]]],
    pair_rollout_indices: Sequence[int],
    epsilon: float = 1e-6,
) -> Dict[str, Any]:
    """Link score-contrast and routed-weight evidence to one segment.

    Segment construction exactly mirrors the retained R9 router: each UPDATE or
    DELETE closes the segment containing that action.  A complete ordered path
    activates only when all component actions occupy the same logical segment
    and that component has both a centered-score contrast change and a final
    routed-weight change above ``epsilon`` on that same rollout/segment.
    """
    lengths = {
        len(candidate_scores),
        len(baseline_scores),
        len(operations_by_pair),
        len(candidate_weights),
        len(baseline_weights),
        len(ordered_components_by_pair),
        len(pair_rollout_indices),
    }
    if len(lengths) != 1:
        raise ValueError("ordered-prefix linked-evidence pair counts differ")
    if not math.isfinite(float(epsilon)) or epsilon <= 0.0:
        raise ValueError("ordered-prefix linked-evidence epsilon must be positive")
    complete_components = 0
    linked_components = 0
    complete_rollouts: set[int] = set()
    linked_rollouts: set[int] = set()
    contrast_max = 0.0
    routed_max = 0.0
    evidence_rows: list[dict[str, Any]] = []
    for pair_index, (
        candidate_pair,
        baseline_pair,
        operations,
        candidate_routed,
        baseline_routed,
        components,
        rollout_raw,
    ) in enumerate(zip(
        candidate_scores,
        baseline_scores,
        operations_by_pair,
        candidate_weights,
        baseline_weights,
        ordered_components_by_pair,
        pair_rollout_indices,
    )):
        action_counts = {
            len(candidate_pair), len(baseline_pair), len(operations),
            len(candidate_routed), len(baseline_routed),
        }
        if len(action_counts) != 1:
            raise ValueError("ordered-prefix linked-evidence action counts differ")
        if isinstance(rollout_raw, bool) or not isinstance(rollout_raw, int):
            raise ValueError("ordered-prefix linked-evidence rollout must be integer")
        rollout_index = int(rollout_raw)
        segment_by_action: list[int] = []
        segment_index = 0
        for operation in operations:
            segment_by_action.append(segment_index)
            if str(operation).upper() in {"UPDATE", "DELETE"}:
                segment_index += 1
        segment_actions: dict[int, list[int]] = {}
        for action_index, segment in enumerate(segment_by_action):
            segment_actions.setdefault(segment, []).append(action_index)
        seen_components: set[tuple[int, ...]] = set()
        for component_raw in components:
            component = tuple(int(value) for value in component_raw)
            if component in seen_components:
                raise ValueError("ordered-prefix linked component is duplicated")
            seen_components.add(component)
            if (
                len(component) < 2
                or component != tuple(sorted(component))
                or len(set(component)) != len(component)
                or any(index < 0 or index >= len(operations) for index in component)
            ):
                raise ValueError("ordered-prefix linked component is malformed")
            component_segments = {segment_by_action[index] for index in component}
            if len(component_segments) != 1:
                continue
            segment = next(iter(component_segments))
            indices = [
                index for index in segment_actions[segment]
                if candidate_pair[index] is not None
            ]
            if not indices:
                raise RuntimeError("ordered-prefix component segment has no scores")
            if any(
                (candidate_pair[index] is None) != (baseline_pair[index] is None)
                or (candidate_routed[index] is None)
                != (baseline_routed[index] is None)
                for index in range(len(operations))
            ):
                raise RuntimeError(
                    "ordered-prefix candidate and exact-R9 structural masks differ"
                )
            if any(
                candidate_pair[index] is None
                or candidate_routed[index] is None
                for index in component
            ):
                raise RuntimeError("ordered-prefix component lost a routed action")
            candidate_values = [float(candidate_pair[index]) for index in indices]
            baseline_values = [float(baseline_pair[index]) for index in indices]
            if any(
                not math.isfinite(value)
                for value in candidate_values + baseline_values
            ):
                raise ValueError("ordered-prefix linked scores must be finite")
            candidate_mean = statistics.fmean(candidate_values)
            baseline_mean = statistics.fmean(baseline_values)
            component_contrasts = {
                index: abs(
                    (float(candidate_pair[index]) - candidate_mean)
                    - (float(baseline_pair[index]) - baseline_mean)
                )
                for index in component
            }
            component_weights = {
                index: abs(
                    float(candidate_routed[index])
                    - float(baseline_routed[index])
                )
                for index in component
            }
            local_contrast = max(component_contrasts.values(), default=0.0)
            local_routed = max(component_weights.values(), default=0.0)
            contrast_max = max(contrast_max, local_contrast)
            routed_max = max(routed_max, local_routed)
            complete_components += 1
            complete_rollouts.add(rollout_index)
            linked = local_contrast > epsilon and local_routed > epsilon
            if linked:
                linked_components += 1
                linked_rollouts.add(rollout_index)
            evidence_rows.append({
                "pair_index": pair_index,
                "rollout_index": rollout_index,
                "logical_segment_index": segment,
                "ordered_component": list(component),
                "centered_score_contrast_delta_max": local_contrast,
                "routed_weight_delta_max": local_routed,
                "linked_effective": linked,
            })
    return {
        "complete_same_segment_component_count": complete_components,
        "complete_same_segment_trajectory_count": len(complete_rollouts),
        "linked_effective_component_count": linked_components,
        "linked_effective_trajectory_count": len(linked_rollouts),
        "centered_score_contrast_delta_max": contrast_max,
        "routed_weight_delta_max": routed_max,
        "effectiveness_epsilon": float(epsilon),
        "same_rollout_same_segment": True,
        "evidence": evidence_rows,
    }


def file_sha256(path: str) -> str:
    """Return the byte-exact digest used to seal replay inputs."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_prefix_cache_source_binding_reuse(
    *,
    cache_path: str,
    current_binding: Mapping[str, Any],
    source_code_root: str,
    expected_source_commit: str,
    expected_source_tree: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Validate and reuse the immutable binding embedded by Round 1.

    Round 2 changes two whole Python files, but only post-prefix paths within
    them.  File-level binding hashes consequently differ even though the
    prefix snapshots themselves are immutable inputs.  This gate checks the
    embedded binding against the sealed source commit and requires every
    current binding field to match except the two explicitly reviewed files.
    No cache bytes are copied or regenerated.
    """
    source_root = os.path.realpath(source_code_root)
    if not os.path.isdir(source_root):
        raise ValueError("prefix-cache source code root is not a directory")
    try:
        source_commit = subprocess.check_output(
            ["git", "-C", source_root, "rev-parse", "HEAD^{commit}"], text=True
        ).strip()
        source_tree = subprocess.check_output(
            ["git", "-C", source_root, "rev-parse", "HEAD^{tree}"], text=True
        ).strip()
        tracked_status = subprocess.check_output(
            ["git", "-C", source_root, "status", "--porcelain", "--untracked-files=no"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"cannot verify prefix-cache source commit: {error}") from error
    if source_commit != expected_source_commit or source_tree != expected_source_tree:
        raise ValueError("prefix-cache source commit/tree mismatch")
    if tracked_status:
        raise ValueError("prefix-cache source code root has tracked modifications")

    try:
        with open(cache_path, "r", encoding="utf-8") as handle:
            source_binding = json.load(handle).get("binding")
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot inspect prefix-cache source binding: {error}") from error
    if not isinstance(source_binding, dict):
        raise ValueError("prefix cache has no embedded source binding")

    source_files = {
        "episode_rollout": "benchmark/train_memr1/episode_rollout.py",
        "episode_memory_env": "benchmark/train_memr1/episode_memory_env.py",
        "memory_ops": "benchmark/train_memr1/memory_ops.py",
        "run_bench": "benchmark/run/run_bench.py",
        "manager_executor": "benchmark/memengine/operation/memory_manager.py",
        "multimodal_encoder": "benchmark/memengine/function/MultiModalEncoder.py",
        "default_manager_answer_setting": (
            "experiment_configs/default_manager_answer_setting_v1.json"
        ),
    }
    source_hashes = source_binding.get("prefix_affecting_code_sha256")
    current_hashes = current_binding.get("prefix_affecting_code_sha256")
    if not isinstance(source_hashes, dict) or not isinstance(current_hashes, dict):
        raise ValueError("prefix cache lacks prefix-affecting code hashes")
    if set(source_hashes) != set(source_files) or set(current_hashes) != set(source_files):
        raise ValueError("prefix-affecting code hash inventory mismatch")
    for name, relative_path in source_files.items():
        path = os.path.join(source_root, relative_path)
        if not os.path.isfile(path) or os.path.islink(path):
            raise ValueError(f"unsafe prefix-cache source file: {name}")
        if file_sha256(path) != source_hashes[name]:
            raise ValueError(f"prefix-cache source file hash mismatch: {name}")

    source_noncode = copy.deepcopy(source_binding)
    current_noncode = copy.deepcopy(current_binding)
    source_noncode.pop("prefix_affecting_code_sha256", None)
    current_noncode.pop("prefix_affecting_code_sha256", None)
    # Prefix caches predating the vLLM builder did not record a backend
    # contract. Their source-commit validation remains byte-for-byte legacy;
    # newly built caches bind the vLLM client and orchestration implementation.
    if "prefix_generation_backend" not in source_noncode:
        current_noncode.pop("prefix_generation_backend", None)
    else:
        source_backend = source_noncode.get("prefix_generation_backend")
        current_backend = current_noncode.get("prefix_generation_backend")
        if not isinstance(source_backend, dict) or not isinstance(
            current_backend, dict
        ):
            raise ValueError("prefix generation backend binding is malformed")
        # Learning-harness evolution changes post-prefix credit routing inside
        # this trainer file.  The cache already binds every function that can
        # alter prefix bytes plus the unchanged vLLM client implementation.
        # Permit only the whole-file orchestration digest to differ; all other
        # backend fields remain byte-for-byte compared below.
        source_trainer_sha = source_backend.pop(
            "trainer_orchestration_sha256", None
        )
        current_trainer_sha = current_backend.pop(
            "trainer_orchestration_sha256", None
        )
        if not source_trainer_sha or not current_trainer_sha:
            raise ValueError("prefix trainer orchestration digest is missing")
    if source_noncode != current_noncode:
        raise ValueError("current prefix semantic binding differs from source cache")
    changed_files = sorted(
        name for name in source_files if source_hashes[name] != current_hashes[name]
    )
    # MultiModalEncoder's only delta is fail-closed, bounded HTTP-error
    # diagnostics for the remote GME sidecar.  It cannot alter successful
    # prefix embeddings or any cached prefix bytes.
    allowed_changed_files = [
        "episode_memory_env", "episode_rollout", "multimodal_encoder",
    ]
    if any(name not in allowed_changed_files for name in changed_files):
        raise ValueError(
            f"unreviewed prefix-affecting file changed: {changed_files}"
        )
    return dict(source_binding), {
        "schema_version": "lhe-prefix-cache-source-reuse-v1",
        "status": "PASS",
        "cache_realpath": os.path.realpath(cache_path),
        "cache_sha256": file_sha256(cache_path),
        "source_code_root_realpath": source_root,
        "source_commit": source_commit,
        "source_tree": source_tree,
        "changed_file_hashes": changed_files,
        "allowed_changed_file_hashes": allowed_changed_files,
        "source_trainer_orchestration_sha256": (
            source_trainer_sha
            if "prefix_generation_backend" in source_binding else None
        ),
        "current_trainer_orchestration_sha256": (
            current_trainer_sha
            if "prefix_generation_backend" in source_binding else None
        ),
        "binding_sha256": hashlib.sha256(json.dumps(
            source_binding, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest(),
    }


def build_sft_replay_schedule(
    rows: List[Dict[str, Any]], *, steps: int, mode: str
) -> List[Dict[str, Any]]:
    """Dispatch replay scheduling without changing the historical default."""
    if mode == "legacy_target_bucket":
        from audit_v3_decision_replay_recipe import build_schedule

        return build_schedule(rows, steps=steps)
    if mode == "v6_sequence":
        from audit_v6_sequence_replay_recipe import build_sequence_schedule

        return build_sequence_schedule(rows, steps=steps)
    raise ValueError(f"unsupported SFT replay schedule mode: {mode!r}")

REF_ADAPTER_NAME = "ref"


def ddp_enabled() -> bool:
    return dist.is_available() and dist.is_initialized()


def ddp_rank() -> int:
    return dist.get_rank() if ddp_enabled() else 0


def ddp_world_size() -> int:
    return dist.get_world_size() if ddp_enabled() else 1


def policy_core(model: Any) -> Any:
    return model.module if isinstance(model, DistributedDataParallel) else model


def ddp_print(*values: Any, **kwargs: Any) -> None:
    if ddp_rank() == 0:
        print(*values, **kwargs)


def init_ddp_if_requested(args: argparse.Namespace) -> None:
    if not args.ddp:
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise RuntimeError("WORLD_SIZE>1 requires --ddp; refusing duplicate runs")
        return
    required = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        raise RuntimeError(f"--ddp requires environment variables: {missing}")
    if int(os.environ["WORLD_SIZE"]) != args.ddp_expected_world_size:
        raise RuntimeError(
            f"expected world={args.ddp_expected_world_size}, got {os.environ['WORLD_SIZE']}"
        )
    visible_devices = torch.cuda.device_count()
    if visible_devices != args.ddp_gpus_per_rank:
        raise RuntimeError(
            f"rank {os.environ['RANK']} expected {args.ddp_gpus_per_rank} visible GPUs, "
            f"found {visible_devices}"
        )
    try:
        local_rank = int(os.environ["LOCAL_RANK"])
    except ValueError as error:
        raise RuntimeError(
            f"LOCAL_RANK must be an integer, got {os.environ['LOCAL_RANK']!r}"
        ) from error
    if visible_devices == 1 and local_rank != 0:
        raise RuntimeError(
            "single-visible-policy DDP requires LOCAL_RANK=0 after CUDA masking; "
            f"global RANK={os.environ['RANK']} received LOCAL_RANK={local_rank}"
        )
    require_net_only_contract = (
        getattr(args, "require_manager_only_p_step_binding", False)
        or getattr(args, "credit_assignment", None) in LOAO_CREDIT_ASSIGNMENTS
    )
    if visible_devices == 1 and require_net_only_contract:
        if os.environ.get("NCCL_P2P_DISABLE") != "1":
            raise RuntimeError(
                "official single-visible-policy DDP requires NCCL_P2P_DISABLE=1"
            )
        if os.environ.get("NCCL_SHM_DISABLE") != "1":
            raise RuntimeError(
                "official single-visible-policy DDP requires NCCL_SHM_DISABLE=1"
            )
        if os.environ.get("NCCL_NET_DISABLE") not in (None, "", "0"):
            raise RuntimeError(
                "official single-visible-policy DDP requires NCCL NET enabled"
            )
    # Prefix construction and reward scoring happen before the next backward;
    # episode lengths differ substantially across ranks. The default 10-minute
    # process-group timeout is therefore invalid for this synchronous trainer.
    # Slurm gives every rank an isolated, renumbered one-policy-GPU namespace.
    # LOCAL_RANK=0 and NET-only NCCL transport are established before group
    # creation, so NCCL cannot probe the hidden paired scorer GPU.
    torch.cuda.set_device(0)
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        timeout=datetime.timedelta(hours=12),
        device_id=torch.device("cuda:0"),
    )


def wrap_ddp(model: Any) -> Any:
    if not ddp_enabled():
        return model
    # The validated two-GPU rank keeps the policy/model-parallel device_map and
    # local scorer semantics. DDP with device_ids=None supports a module whose
    # parameters span both GPUs and synchronizes its trainable LoRA gradients.
    return DistributedDataParallel(
        model,
        device_ids=None,
        output_device=None,
        broadcast_buffers=False,
        find_unused_parameters=False,
    )


def resolve_smoke_prefix_policy(
    prefix_policy: str, *, smoke: bool, credit_assignment: str
) -> tuple[str, bool]:
    """Keep hierarchical mechanics smokes from spending an hour on prefixes."""
    if (
        smoke
        and credit_assignment in {
            "hierarchical_v1", "hierarchical_v2", "hierarchical_v3"
        }
        and prefix_policy == "greedy_manager"
    ):
        return "blind_add", True
    return prefix_policy, False


def validate_loao_service_scheduler_binding(
    *,
    policy_rank: int,
    scorer_service_rank: int,
    scorer_port: int,
    gme_service_rank: int,
    gme_scheduler_procid: int,
    gme_port: int,
    smoke: bool,
) -> None:
    """Separate logical service index from truthful Slurm identity in smoke."""
    if (
        scorer_service_rank != policy_rank
        or gme_service_rank != policy_rank
        or scorer_port != 18000 + policy_rank
        or gme_port != 19000 + policy_rank
    ):
        raise ValueError("LOAO scorer/GME rank-port binding mismatch")
    if smoke:
        if policy_rank != 0 or gme_scheduler_procid != 1:
            raise ValueError(
                "LOAO smoke requires logical GME service index 0 on truthful "
                "scheduler procid 1"
            )
    elif gme_scheduler_procid != policy_rank:
        raise ValueError(
            "formal LOAO requires GME scheduler procid equal policy/service rank"
        )


# =============================================================================
# 1. Policy + tokenizer
# =============================================================================

def load_policy_and_tokenizer(args: argparse.Namespace):
    from peft import LoraConfig, PeftModel, get_peft_model

    dtype = torch.bfloat16 if args.bf16 else torch.float32
    if args.policy_arch == "qwen2vl":
        # The post-SFT manager: Qwen2-VL-7B trained caption-only, so prompts are
        # plain text and the vision tower never runs. The processor's tokenizer
        # is the one the SFT targets were built with.
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(
            args.model_name_or_path, trust_remote_code=True
        )
        tokenizer = processor.tokenizer
        print(f"[train] Loading Qwen2-VL policy: {args.model_name_or_path}")
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            args.model_name_or_path,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="sdpa",
        )
    elif args.policy_arch == "qwen3_5":
        # Qwen3.5 stack (transformers>=5.x). Caption-only raw-text prompts, the
        # vision tower never runs; hybrid linear-attention layers use the
        # fla/causal-conv1d fast path when available on the GPU node.
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path, trust_remote_code=True
        )
        if manager_pixels.enabled():
            # OPTIONAL pixel_instruction mode: the vision tower DOES run. Use the processor's own
            # tokenizer so text and image inputs are built by one object.
            processor = manager_pixels.get_processor(args.model_name_or_path)
            manager_pixels.set_active_processor(processor)
            tokenizer = processor.tokenizer
            print(f"[train] pixel_instruction mode: manager sees pixels "
                  f"(<= {manager_pixels.image_max_pixels()} px per image)")
        print(f"[train] Loading Qwen3.5 policy: {args.model_name_or_path}")
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model_name_or_path,
            dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
            # Round 01 selected the Transformers SDPA path implicitly.  Pin
            # the same path explicitly so the reliability smoke and formal
            # run cannot silently evade an SDPA failure via eager/flash.
            attn_implementation="sdpa",
        )
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path, trust_remote_code=True
        )
        print(f"[train] Loading policy: {args.model_name_or_path}")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.init_adapter_path:
        # Resume the SFT LoRA as the trainable policy AND load a frozen second
        # copy as the KL reference: disable_adapter() would anchor to the RAW
        # base model, and pulling the policy back toward pre-SFT behavior is
        # exactly wrong after an SFT bootstrap. --ref_adapter_path pins the
        # reference independently of the resume point, so chained continuations
        # (ckpt-N -> ckpt-M -> ...) keep ONE stable anchor (the SFT policy)
        # instead of letting the anchor drift forward with every restart.
        ref_path = args.ref_adapter_path or args.init_adapter_path
        print(f"[train] Resuming policy adapter: {args.init_adapter_path}")
        print(f"[train] KL reference adapter:   {ref_path}")
        model = PeftModel.from_pretrained(
            model, args.init_adapter_path, is_trainable=True
        )
        model.load_adapter(ref_path, adapter_name=REF_ADAPTER_NAME)
        model.set_adapter("default")
        # The SFT adapter config carries its training-time lora_dropout (0.05).
        # Zero every dropout so the train() logp forward matches the eval()
        # sampling forward exactly (on-policy requirement, module docstring).
        n_zeroed = 0
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout) and module.p:
                module.p = 0.0
                n_zeroed += 1
        if n_zeroed:
            print(f"[train] zeroed {n_zeroed} dropout modules from the resumed adapter")
    else:
        lora = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,   # default 0.0 (see module docstring)
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[x.strip() for x in args.lora_target_modules.split(",") if x.strip()],
        )
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    return model, tokenizer


def ref_completion_logprobs(
    model: Any,
    tokenizer: Any,
    prompt: str,
    completion: str,
    device: torch.device,
    max_prompt_length: int,
    use_ref_adapter: bool,
    image_paths: Optional[List[str]] = None,
) -> Optional[torch.Tensor]:
    """
    Reference (KL-anchor) log-probs: the frozen SFT adapter copy when the run
    resumed one, else the raw base weights via disable_adapter().
    """
    core = policy_core(model)
    if use_ref_adapter:
        try:
            core.set_adapter(REF_ADAPTER_NAME)
            with torch.no_grad():
                return completion_token_logprobs(
                    core, tokenizer, prompt, completion, device, max_prompt_length,
                    image_paths=image_paths,
                )
        finally:
            core.set_adapter("default")
    with torch.no_grad(), core.disable_adapter():
        return completion_token_logprobs(
            core, tokenizer, prompt, completion, device, max_prompt_length,
            image_paths=image_paths,
        )


# =============================================================================
# 2. Per-token completion log-probs
# =============================================================================

def completion_token_logprobs(
    model: Any,
    tokenizer: Any,
    prompt: str,
    completion: str,
    device: torch.device,
    max_prompt_length: int,
    image_paths: Optional[List[str]] = None,
) -> Optional[torch.Tensor]:
    """
    Per-token log-probs of `completion` given `prompt`, [n_completion_tokens].

    ``image_paths`` (pixel_instruction mode only): the prompt contains one vision placeholder per
    path; the processor expands them to image tokens and the image tensors are passed to the
    model, reproducing exactly the inputs generation saw. None/[] -> unchanged text-only path.

    Tokenizes prompt and completion SEPARATELY and concatenates the ids — the
    same construction as generation (which appended sampled tokens to the
    prompt ids), so the completion token positions are exact (no boundary-merge
    drift). Over-length prompts fail rather than losing the instructions.
    Returns None if the completion has zero tokens.
    """
    vision_kwargs: Dict[str, Any] = {}
    if image_paths:
        enc = manager_pixels.build_inputs(manager_pixels.active_processor(), [prompt], [list(image_paths)])
        prompt_ids = enc["input_ids"][0].tolist()
        vision_kwargs = {k: v.to(device) for k, v in enc.items()
                         if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
        prompt_mm = enc.get("mm_token_type_ids")
    else:
        prompt_ids = tokenizer(
            prompt, add_special_tokens=True, truncation=False
        ).input_ids
        prompt_mm = None
    if len(prompt_ids) > max_prompt_length:
        raise ValueError(
            f"manager prompt has {len(prompt_ids)} tokens, exceeding "
            f"max_prompt_length={max_prompt_length}"
        )
    comp_ids = tokenizer(completion, add_special_tokens=False).input_ids
    if len(comp_ids) == 0:
        return None

    input_ids = torch.tensor([prompt_ids + comp_ids], device=device)
    attn = torch.ones_like(input_ids)
    if prompt_mm is not None:
        # completion tokens are plain text (type 0); M-RoPE needs the full-length type vector
        pad = torch.zeros((1, len(comp_ids)), dtype=prompt_mm.dtype)
        vision_kwargs["mm_token_type_ids"] = torch.cat([prompt_mm[:1], pad], dim=1).to(device)

    # Only the completion positions are scored, so never materialize
    # full-sequence logits: on a ~32k-token pair the [L-1, V] fp32
    # log-softmax below is a ~20 GiB allocation (OOM on 80 GiB H100s,
    # job 12884642). logits_to_keep makes the lm_head skip the prompt
    # positions too; the fallback slice is for models without the kwarg
    # (row-wise softmax makes the sliced math bit-identical either way).
    keep = len(comp_ids) + 1
    try:
        out = model(input_ids=input_ids, attention_mask=attn,
                    logits_to_keep=keep, **vision_kwargs)
    except TypeError:
        out = model(input_ids=input_ids, attention_mask=attn, **vision_kwargs)
    logits = out.logits[0][-keep:]               # [keep, V] last positions
    # token at position i is predicted by logits[i-1]
    logp_all = torch.log_softmax(logits[:-1].float(), dim=-1)   # [C, V]
    targets = input_ids[0, -len(comp_ids):]                     # [C]
    token_logp = logp_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [C]
    return token_logp


def collect_action_difference_diagnostic(
    *,
    scorer: CheckpointScorer,
    episode_row: Dict[str, Any],
    rollouts: List[Any],
    max_ablations: int,
    retention_qa_group: Optional[List[Dict[str, Any]]] = None,
    retention_per_qa_by_rollout: Optional[
        List[Optional[List[Dict[str, Any]]]]
    ] = None,
    include_retention: bool = False,
    max_answer_qa_calls_per_rollout: Optional[int] = None,
    selection_strategy: str = "evidence_priority_v1",
    coalition_interaction: bool = False,
    max_coalition_answer_qa_calls_per_rollout: int = 16,
    ordered_prefix_path: bool = False,
    max_ordered_prefix_scorer_calls_per_rollout: int = 4,
    max_ordered_prefix_answer_qa_calls_per_rollout: int = 64,
    ordered_prefix_scorer_identity: str = "",
    ordered_prefix_scorer_version: str = "",
    state_transition_additive_trunk: bool = False,
    max_state_transition_scorer_calls_per_rollout: int = 1,
    max_state_transition_answer_qa_calls_per_rollout: int = 16,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collect bounded fixed-action pairs for session or chunk decisions.

    A one-decision session reuses its already-computed final QA scores exactly
    as before.  A chunked trajectory scores each online post-chunk state with
    the same frozen answer/F1 scorer, then compares leave-one-action-out banks
    at that same temporal boundary.  This keeps each intervention causal and
    avoids comparing an early chunk to a later full-session state.
    """
    if include_retention:
        if max_ablations != 2:
            raise ValueError(
                "balanced current/retention diagnostic requires total max_ablations=2"
            )
        if retention_per_qa_by_rollout is None \
                or len(retention_per_qa_by_rollout) != len(rollouts):
            raise ValueError("retention score rows must align with rollouts")
    if coalition_interaction and (
        max_coalition_answer_qa_calls_per_rollout < 1
        or max_coalition_answer_qa_calls_per_rollout > 16
    ):
        raise ValueError("coalition answer-QA budget must be in [1, 16]")
    if coalition_interaction and (
        include_retention or any(len(rollout.turns) != 1 for rollout in rollouts)
    ):
        raise ValueError(
            "coalition interaction requires one session decision and current "
            "QA channel per rollout"
        )
    if coalition_interaction and ordered_prefix_path:
        raise ValueError("coalition and ordered-prefix modes are mutually exclusive")
    if ordered_prefix_path and (
        max_ordered_prefix_scorer_calls_per_rollout != 4
        or max_ordered_prefix_answer_qa_calls_per_rollout != 64
    ):
        raise ValueError(
            "ordered-prefix mode requires exact additional budgets 4 scorer/64 QA"
        )
    if ordered_prefix_path and (
        include_retention or any(len(rollout.turns) != 1 for rollout in rollouts)
    ):
        raise ValueError(
            "ordered-prefix path requires one session decision and current QA "
            "channel per rollout"
        )
    if ordered_prefix_path and (
        not str(ordered_prefix_scorer_identity).strip()
        or not str(ordered_prefix_scorer_version).strip()
    ):
        raise ValueError("ordered-prefix scorer identity/version is required")
    if state_transition_additive_trunk and (
        coalition_interaction or ordered_prefix_path or include_retention
    ):
        raise ValueError(
            "state-transition additive trunk scoring is a standalone current-"
            "channel mechanism"
        )
    if state_transition_additive_trunk and (
        max_state_transition_scorer_calls_per_rollout != 1
        or max_state_transition_answer_qa_calls_per_rollout != 16
    ):
        raise ValueError(
            "state-transition additive trunk scoring requires exact budgets "
            "1 scorer/16 answer-QA calls per rollout"
        )
    retention_qas = list(retention_qa_group or [])
    rows: List[Dict[str, Any]] = []
    skipped: Counter = Counter()
    eligible_actions = 0
    budget_selected_actions = 0
    selected_actions = 0
    scorer_calls = 0
    answer_qa_calls = 0
    eligible_qas_skipped_by_budget = 0
    channel_pairs: Counter = Counter()
    channel_calls: Counter = Counter()
    full_replay_match_kinds: Counter = Counter()
    online_final_match_kinds: Counter = Counter()
    trace_admitted_rollouts = 0
    trace_processing_failed_rollouts = 0
    decision_count = 0
    full_state_scorer_calls = 0
    eligible_operation_distribution: Counter = Counter()
    budget_selected_operation_distribution: Counter = Counter()
    scored_operation_distribution: Counter = Counter()
    nonzero_marginal_operation_distribution: Counter = Counter()
    coalition_cache: Dict[str, CoalitionScoreCacheEntry] = {}
    coalition_candidate_components = 0
    coalition_scored_components = 0
    coalition_fallback_components = 0
    coalition_effective_components = 0
    coalition_scorer_calls = 0
    coalition_answer_qa_calls = 0
    coalition_cache_hits = 0
    coalition_score_conservation_residual_max = 0.0
    coalition_component_rows: List[Dict[str, Any]] = []
    ordered_prefix_cache: Dict[str, OrderedPrefixScoreCacheEntry] = {}
    ordered_prefix_candidate_components = 0
    ordered_prefix_scored_components = 0
    ordered_prefix_fallback_components = 0
    ordered_prefix_effective_components = 0
    ordered_prefix_scorer_calls = 0
    ordered_prefix_answer_qa_calls = 0
    ordered_prefix_cache_hits = 0
    ordered_prefix_telescoping_residual_max = 0.0
    ordered_prefix_component_rows: List[Dict[str, Any]] = []
    state_transition_candidate_rollouts = 0
    state_transition_scored_rollouts = 0
    state_transition_scorer_calls = 0
    state_transition_answer_qa_calls = 0
    state_transition_rows = 0
    identity = (
        f"{episode_row.get('data_name')}:{episode_row.get('sample_id')}:"
        f"{episode_row.get('episode_index')}"
    )
    for rollout_position, rollout in enumerate(rollouts):
        rollout_coalition_answer_qa_calls = 0
        rollout_ordered_prefix_scorer_calls = 0
        rollout_ordered_prefix_answer_qa_calls = 0
        if include_retention and len(rollout.turns) != 1:
            raise ValueError(
                "retention difference diagnostic is only defined for one session decision"
            )
        for turn_position, turn in enumerate(rollout.turns):
            decision_count += 1
            trace = turn.executor_trace
            if trace is None:
                skipped["canonical_executor_trace_missing"] += 1
                continue
            if not trace.credit_eligible:
                skipped[
                    f"trace_ineligible:{trace.credit_ineligibility_reason}"
                ] += 1
                continue
            trace_admitted_rollouts += 1
            try:
                interventions = leave_one_action_out_trace(trace)
                full_replay_match_kinds[
                    interventions.full_replay_match_kind
                ] += 1
                replay_comparison = compare_semantic_banks(
                    trace.post_records(), interventions.full_records
                )
                if not replay_comparison["equal"]:
                    raise RuntimeError(
                        "replayed decision bank differs from sealed online bank: "
                        f"{replay_comparison['kind']}"
                    )
                online_final_match_kinds[
                    str(replay_comparison["kind"])
                ] += 1

                if len(rollout.turns) == 1:
                    current_per_qa = list(rollout.per_qa)
                else:
                    full_state = scorer.score_group(
                        records=trace.post_records(),
                        qa_group=list(episode_row["qa_group"]),
                        speaker_a=episode_row["speaker_a"],
                        speaker_b=episode_row["speaker_b"],
                    )
                    current_per_qa = list(full_state.get("per_qa") or [])
                    full_state_scorer_calls += 1

                channels: list[
                    tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], int]
                ] = [(
                    "current",
                    list(episode_row["qa_group"]),
                    current_per_qa,
                    1 if include_retention else max_ablations,
                )]
                if include_retention and retention_qas:
                    retention_scores = retention_per_qa_by_rollout[rollout_position]
                    if retention_scores is None:
                        raise ValueError(
                            "retention QAs exist but rollout scores are missing"
                        )
                    channels.append((
                        "retention", retention_qas, list(retention_scores), 1,
                    ))

                any_selected = False
                for channel, qa_group, per_qa, channel_limit in channels:
                    attributions = attribute_action_coalitions_from_actions(
                        trace.action_payloads(),
                        qa_group,
                        per_qa,
                        qa_channel=channel,
                    )
                    batch = score_bounded_action_differences(
                        scorer=scorer,
                        interventions=interventions,
                        attributions=attributions,
                        qa_group=qa_group,
                        full_per_qa=per_qa,
                        speaker_a=episode_row["speaker_a"],
                        speaker_b=episode_row["speaker_b"],
                        max_ablations=channel_limit,
                        max_answer_qa_calls=max_answer_qa_calls_per_rollout,
                        selection_strategy=selection_strategy,
                    )
                    if (
                        selection_strategy == "state_modifying_first_v1"
                        and not batch.operation_priority_gate_passed
                    ):
                        # This is an implementation invariant, not a noisy-data
                        # failure.  Keep it outside the recoverable trace-error
                        # classes so training fails closed before mutation.
                        raise AssertionError(
                            "operation-priority atomic selector gate failed"
                        )
                    channel_rows = difference_diagnostic_rows(
                        episode_identity=identity,
                        rollout_index=int(rollout.rollout_index),
                        attributions=attributions,
                        batch=batch,
                        qa_channel=channel,
                    )
                    for row in channel_rows:
                        row["state_transition_additive_trunk_channel"] = False
                    additive_rows: List[Dict[str, Any]] = []
                    if state_transition_additive_trunk:
                        if channel != "current":
                            raise RuntimeError(
                                "state-transition trunk scorer left current channel"
                            )
                        selected_operations = {
                            str(attributions[index].operation).upper()
                            for index in batch.selected_actions
                        }
                        if not selected_operations.intersection(
                            {"UPDATE", "DELETE"}
                        ):
                            additive_batch = score_bounded_action_differences(
                                scorer=scorer,
                                interventions=interventions,
                                attributions=attributions,
                                qa_group=qa_group,
                                full_per_qa=per_qa,
                                speaker_a=episode_row["speaker_a"],
                                speaker_b=episode_row["speaker_b"],
                                max_ablations=(
                                    max_state_transition_scorer_calls_per_rollout
                                ),
                                max_answer_qa_calls=(
                                    max_state_transition_answer_qa_calls_per_rollout
                                ),
                                selection_strategy="state_modifying_only_v1",
                            )
                            if additive_batch.eligible_actions:
                                state_transition_candidate_rollouts += 1
                            additive_rows = difference_diagnostic_rows(
                                episode_identity=identity,
                                rollout_index=int(rollout.rollout_index),
                                attributions=attributions,
                                batch=additive_batch,
                                qa_channel=channel,
                            )
                            base_action_ids = {
                                int(row["action_index"]) for row in channel_rows
                            }
                            if any(
                                int(row["action_index"]) in base_action_ids
                                for row in additive_rows
                            ):
                                raise RuntimeError(
                                    "additive state-transition scorer duplicated a "
                                    "base singleton action"
                                )
                            for row in additive_rows:
                                row[
                                    "state_transition_additive_trunk_channel"
                                ] = True
                            if additive_rows:
                                state_transition_scored_rollouts += 1
                            state_transition_scorer_calls += (
                                additive_batch.scorer_calls
                            )
                            state_transition_answer_qa_calls += (
                                additive_batch.answer_qa_calls
                            )
                            state_transition_rows += len(additive_rows)
                            channel_rows.extend(additive_rows)
                    if coalition_interaction:
                        remaining_coalition_qa_budget = max(
                            0,
                            max_coalition_answer_qa_calls_per_rollout
                            - rollout_coalition_answer_qa_calls,
                        )
                        coalition_batch = (
                            score_provenance_coalition_interactions(
                                scorer=scorer,
                                trace=trace,
                                interventions=interventions,
                                attributions=attributions,
                                singleton_batch=batch,
                                qa_group=qa_group,
                                full_per_qa=per_qa,
                                speaker_a=episode_row["speaker_a"],
                                speaker_b=episode_row["speaker_b"],
                                qa_channel=channel,
                                max_components=2,
                                max_answer_qa_calls=(
                                    remaining_coalition_qa_budget
                                ),
                                effectiveness_epsilon=1e-6,
                                cache=coalition_cache,
                            )
                        )
                        channel_rows = attach_coalition_diagnostics(
                            channel_rows, coalition_batch
                        )
                        rollout_coalition_answer_qa_calls += (
                            coalition_batch.answer_qa_calls
                        )
                        coalition_candidate_components += (
                            coalition_batch.candidate_component_count
                        )
                        coalition_scored_components += (
                            coalition_batch.scored_component_count
                        )
                        coalition_fallback_components += (
                            coalition_batch.fallback_component_count
                        )
                        coalition_effective_components += (
                            coalition_batch.effective_component_count
                        )
                        coalition_scorer_calls += coalition_batch.scorer_calls
                        coalition_answer_qa_calls += (
                            coalition_batch.answer_qa_calls
                        )
                        coalition_cache_hits += coalition_batch.cache_hits
                        for component in coalition_batch.components:
                            coalition_score_conservation_residual_max = max(
                                coalition_score_conservation_residual_max,
                                float(component.score_conservation_residual),
                            )
                            detail = asdict(component)
                            detail.update({
                                "episode_identity": identity,
                                "rollout_index": int(rollout.rollout_index),
                                "turn_position": int(turn_position),
                                "turn_index": int(turn.turn_index),
                                "qa_channel": channel,
                            })
                            coalition_component_rows.append(detail)
                    elif ordered_prefix_path:
                        remaining_path_scorer_budget = max(
                            0,
                            max_ordered_prefix_scorer_calls_per_rollout
                            - rollout_ordered_prefix_scorer_calls,
                        )
                        remaining_path_qa_budget = max(
                            0,
                            max_ordered_prefix_answer_qa_calls_per_rollout
                            - rollout_ordered_prefix_answer_qa_calls,
                        )
                        path_batch = score_ordered_prefix_deletion_paths(
                            scorer=scorer,
                            trace=trace,
                            interventions=interventions,
                            attributions=attributions,
                            singleton_batch=batch,
                            qa_group=qa_group,
                            full_per_qa=per_qa,
                            speaker_a=episode_row["speaker_a"],
                            speaker_b=episode_row["speaker_b"],
                            qa_channel=channel,
                            scorer_identity=ordered_prefix_scorer_identity,
                            scorer_version=ordered_prefix_scorer_version,
                            max_scorer_calls=remaining_path_scorer_budget,
                            max_answer_qa_calls=remaining_path_qa_budget,
                            effectiveness_epsilon=1e-6,
                            cache=ordered_prefix_cache,
                        )
                        channel_rows = attach_ordered_prefix_diagnostics(
                            channel_rows, path_batch
                        )
                        rollout_ordered_prefix_scorer_calls += (
                            path_batch.scorer_calls
                        )
                        rollout_ordered_prefix_answer_qa_calls += (
                            path_batch.answer_qa_calls
                        )
                        ordered_prefix_candidate_components += (
                            path_batch.candidate_component_count
                        )
                        ordered_prefix_scored_components += (
                            path_batch.scored_component_count
                        )
                        ordered_prefix_fallback_components += (
                            path_batch.fallback_component_count
                        )
                        ordered_prefix_effective_components += (
                            path_batch.effective_component_count
                        )
                        ordered_prefix_scorer_calls += path_batch.scorer_calls
                        ordered_prefix_answer_qa_calls += (
                            path_batch.answer_qa_calls
                        )
                        ordered_prefix_cache_hits += path_batch.cache_hits
                        for component in path_batch.components:
                            ordered_prefix_telescoping_residual_max = max(
                                ordered_prefix_telescoping_residual_max,
                                float(component.telescoping_residual),
                            )
                            detail = asdict(component)
                            detail.update({
                                "episode_identity": identity,
                                "rollout_index": int(rollout.rollout_index),
                                "turn_position": int(turn_position),
                                "turn_index": int(turn.turn_index),
                                "qa_channel": channel,
                            })
                            ordered_prefix_component_rows.append(detail)
                    for row in channel_rows:
                        row["turn_position"] = int(turn_position)
                        row["turn_index"] = int(turn.turn_index)
                    rows.extend(channel_rows)
                    eligible_actions += len(batch.eligible_actions)
                    budget_selected_actions += len(batch.budget_selected_actions)
                    selected_actions += len(batch.selected_actions)
                    scorer_calls += batch.scorer_calls
                    answer_qa_calls += batch.answer_qa_calls
                    eligible_qas_skipped_by_budget += (
                        batch.eligible_qas_skipped_by_budget
                    )
                    channel_pairs[channel] += len(channel_rows)
                    channel_calls[channel] += batch.scorer_calls
                    eligible_operation_distribution.update(
                        batch.eligible_operation_distribution
                    )
                    budget_selected_operation_distribution.update(
                        batch.budget_selected_operation_distribution
                    )
                    scored_operation_distribution.update(
                        batch.scored_operation_distribution
                    )
                    nonzero_marginal_operation_distribution.update(
                        batch.nonzero_marginal_operation_distribution
                    )
                    any_selected = any_selected or bool(
                        batch.selected_actions or additive_rows
                    )
                    if not batch.selected_actions and not additive_rows:
                        skipped[
                            f"{channel}:no_provenance_linked_bank_changing_action"
                        ] += 1
                if not any_selected:
                    skipped["no_selected_action_in_any_channel"] += 1
            except (ValueError, RuntimeError) as error:
                trace_processing_failed_rollouts += 1
                reason = f"{type(error).__name__}:{str(error)[:160]}"
                skipped[reason] += 1
    return rows, {
        "enabled": True,
        "logging_only_no_difference_gradient": True,
        "rollouts": len(rollouts),
        "decisions": decision_count,
        "paired_rows": len(rows),
        "selection_strategy": selection_strategy,
        "eligible_actions": eligible_actions,
        "budget_selected_actions": budget_selected_actions,
        "selected_actions": selected_actions,
        "scorer_calls": scorer_calls,
        "total_scorer_calls": (
            scorer_calls + coalition_scorer_calls + ordered_prefix_scorer_calls
            + state_transition_scorer_calls
        ),
        "full_state_scorer_calls": full_state_scorer_calls,
        "answer_qa_calls": answer_qa_calls,
        "total_answer_qa_calls": (
            answer_qa_calls + coalition_answer_qa_calls
            + ordered_prefix_answer_qa_calls + state_transition_answer_qa_calls
        ),
        "max_answer_qa_calls_per_rollout": max_answer_qa_calls_per_rollout,
        "eligible_qas_skipped_by_budget": eligible_qas_skipped_by_budget,
        "eligible_operation_distribution": dict(sorted(
            eligible_operation_distribution.items()
        )),
        "budget_selected_operation_distribution": dict(sorted(
            budget_selected_operation_distribution.items()
        )),
        "scored_operation_distribution": dict(sorted(
            scored_operation_distribution.items()
        )),
        "nonzero_marginal_operation_distribution": dict(sorted(
            nonzero_marginal_operation_distribution.items()
        )),
        "operation_priority_gate_passed": True,
        "max_ablations_per_rollout": max_ablations,
        "include_retention": bool(include_retention),
        "per_channel_max_ablations": (
            {"current": 1, "retention": 1}
            if include_retention else {"current": max_ablations}
        ),
        "channel_pairs": dict(sorted(channel_pairs.items())),
        "channel_scorer_calls": dict(sorted(channel_calls.items())),
        "full_replay_match_kinds": dict(sorted(full_replay_match_kinds.items())),
        "online_final_match_kinds": dict(sorted(online_final_match_kinds.items())),
        "trace_admitted_rollouts": trace_admitted_rollouts,
        "trace_admitted_decisions": trace_admitted_rollouts,
        "full_replay_matched_rollouts": sum(full_replay_match_kinds.values()),
        "online_final_matched_rollouts": sum(online_final_match_kinds.values()),
        "trace_processing_failed_rollouts": trace_processing_failed_rollouts,
        "coalition_interaction_enabled": bool(coalition_interaction),
        "coalition_candidate_component_count": coalition_candidate_components,
        "coalition_scored_component_count": coalition_scored_components,
        "coalition_fallback_component_count": coalition_fallback_components,
        "coalition_effective_component_count": coalition_effective_components,
        "coalition_effective_trajectory_count": len({
            int(row["rollout_index"])
            for row in coalition_component_rows
            if row.get("effective")
        }),
        "coalition_scorer_calls": coalition_scorer_calls,
        "coalition_answer_qa_calls": coalition_answer_qa_calls,
        "max_coalition_scorer_calls_per_rollout": 2,
        "max_coalition_answer_qa_calls_per_rollout": (
            max_coalition_answer_qa_calls_per_rollout
        ),
        "coalition_cache_hits": coalition_cache_hits,
        "coalition_score_conservation_residual_max": (
            coalition_score_conservation_residual_max
        ),
        "coalition_stop_gradient_metadata": bool(coalition_interaction),
        "coalition_components": coalition_component_rows,
        "ordered_prefix_path_enabled": bool(ordered_prefix_path),
        "ordered_prefix_candidate_component_count": (
            ordered_prefix_candidate_components
        ),
        "ordered_prefix_scored_component_count": ordered_prefix_scored_components,
        "ordered_prefix_fallback_component_count": (
            ordered_prefix_fallback_components
        ),
        "ordered_prefix_score_changed_component_count": (
            ordered_prefix_effective_components
        ),
        "ordered_prefix_score_changed_trajectory_count": len({
            int(row["rollout_index"])
            for row in ordered_prefix_component_rows
            if row.get("effective")
        }),
        "ordered_prefix_scorer_calls": ordered_prefix_scorer_calls,
        "ordered_prefix_answer_qa_calls": ordered_prefix_answer_qa_calls,
        "max_ordered_prefix_scorer_calls_per_rollout": (
            max_ordered_prefix_scorer_calls_per_rollout
        ),
        "max_ordered_prefix_answer_qa_calls_per_rollout": (
            max_ordered_prefix_answer_qa_calls_per_rollout
        ),
        "ordered_prefix_cache_hits": ordered_prefix_cache_hits,
        "ordered_prefix_telescoping_residual_max": (
            ordered_prefix_telescoping_residual_max
        ),
        "ordered_prefix_stop_gradient_metadata": bool(ordered_prefix_path),
        "ordered_prefix_components": ordered_prefix_component_rows,
        "state_transition_additive_trunk_enabled": bool(
            state_transition_additive_trunk
        ),
        "state_transition_candidate_rollout_count": (
            state_transition_candidate_rollouts
        ),
        "state_transition_scored_rollout_count": state_transition_scored_rollouts,
        "state_transition_additive_row_count": state_transition_rows,
        "state_transition_scorer_calls": state_transition_scorer_calls,
        "state_transition_answer_qa_calls": state_transition_answer_qa_calls,
        "max_state_transition_scorer_calls_per_rollout": (
            max_state_transition_scorer_calls_per_rollout
        ),
        "max_state_transition_answer_qa_calls_per_rollout": (
            max_state_transition_answer_qa_calls_per_rollout
        ),
        "state_transition_stop_gradient_metadata": bool(
            state_transition_additive_trunk
        ),
        "skipped": dict(sorted(skipped.items())),
    }


# =============================================================================
# 3. One training step (one episode = one GRPO group)
# =============================================================================

def accumulate_episode(
    model: Any,
    tokenizer: Any,
    scorer: CheckpointScorer,
    episode_row: Dict[str, Any],
    data_dir: str,
    args: argparse.Namespace,
    accum_steps: int,
    prefix_records: Optional[List[Dict[str, Any]]] = None,
    external_generation: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Roll out ONE episode, score it, and ACCUMULATE its gradient (backward) into
    model.grad. Does NOT zero_grad or step — the caller does that every
    `accum_steps` episodes (gradient accumulation across GRPO groups, to cut the
    per-episode noise of single-group updates).

    Each pair's loss is divided by (this episode's total completion tokens *
    accum_steps), so the gradient accumulated over the window is the MEAN of the
    per-episode token-mean losses — scale is O(1) regardless of accum_steps.
    """
    core = policy_core(model)
    device = next(core.parameters()).device

    # ---- 1. rollouts (generation under eval/no_grad; use_cache on) -----------
    core.eval()
    core.config.use_cache = True
    t_gen0 = time.time()
    if args.granularity == "session":
        rollouts = rollout_session_episode(
            model=core,
            tokenizer=tokenizer,
            episode_row=episode_row,
            cache=scorer.cache,
            data_dir=data_dir,
            num_generations=args.num_generations,
            related_topk=args.related_topk,
            max_prompt_text_chars=args.max_prompt_text_chars,
            max_prompt_length=args.max_prompt_length,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stop_after_json=not args.no_stop_after_json,
            prefix_policy=args.prefix_policy,
            prefix_records=prefix_records,
            loop_guard=not args.no_loop_guard,
            loop_guard_dup_stop=args.loop_guard_dup_stop,
            loop_guard_op_cap=args.loop_guard_op_cap,
            top_p=args.top_p,
            capture_counterfactual_state=(
                args.difference_diagnostic
                or args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS
            ),
            external_generation=external_generation,
        )
    elif args.granularity == "chunked_session":
        rollouts = rollout_chunked_session_episode(
            model=core,
            tokenizer=tokenizer,
            episode_row=episode_row,
            cache=scorer.cache,
            data_dir=data_dir,
            num_generations=args.num_generations,
            chunk_turns=args.session_chunk_turns,
            related_topk=args.related_topk,
            max_prompt_text_chars=args.max_prompt_text_chars,
            max_prompt_length=args.max_prompt_length,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stop_after_json=not args.no_stop_after_json,
            prefix_policy=args.prefix_policy,
            prefix_records=prefix_records,
            loop_guard=not args.no_loop_guard,
            loop_guard_dup_stop=args.loop_guard_dup_stop,
            loop_guard_op_cap=args.loop_guard_op_cap,
            top_p=args.top_p,
            capture_counterfactual_state=(
                args.difference_diagnostic
                or args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS
            ),
            external_generation=external_generation,
        )
    else:
        rollouts = rollout_episode(
            model=core,
            tokenizer=tokenizer,
            episode_row=episode_row,
            cache=scorer.cache,
            data_dir=data_dir,
            num_generations=args.num_generations,
            related_topk=args.related_topk,
            max_prompt_length=args.max_prompt_length,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stop_after_json=not args.no_stop_after_json,
            capture_counterfactual_state=(
                args.difference_diagnostic
                or args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS
            ),
        )
    t_gen = time.time() - t_gen0

    # ---- 2. rewards (frozen reader + behavior shaping) ------------------------
    t_score0 = time.time()
    compute_episode_rewards(
        scorer=scorer,
        episode_row=episode_row,
        rollouts=rollouts,
        length_penalty=args.length_penalty,
        max_new_tokens=args.max_new_tokens,
        reward_form=args.reward_form,
        truncation_penalty=args.truncation_penalty,
        duplicate_penalty=args.duplicate_penalty,
        no_eos_penalty=args.no_eos_penalty,
        phantom_image_penalty=args.phantom_image_penalty,
        wording_penalty=args.wording_penalty,
        category_balance_weight=args.category_balance_weight,
        name_targets_source=args.name_targets_source,
    )
    # reward version r4: add the two image terms ON TOP of the unchanged reward above
    r4 = getattr(args, "_r4_image_rewards", None)
    if r4 is not None:
        from image_rewards_r4 import apply_r4_image_rewards
        apply_r4_image_rewards(r4, episode_row, rollouts,
                               lambda_ground=args.r4_lambda_ground,
                               lambda_contrast=args.r4_lambda_contrast)

    # Optional conversation-level retention return. These QAs come only from
    # earlier sessions and are never placed in the manager prompt.
    conversation_rewards: Optional[List[float]] = None
    retention_per_qa_by_rollout: List[Optional[List[Dict[str, Any]]]] = [
        None for _ in rollouts
    ]
    retention_qas = list(episode_row.get("retention_qa_group") or [])
    if args.credit_assignment in {
        "hierarchical_v1", "hierarchical_v2", "hierarchical_v3"
    } and retention_qas:
        conversation_rewards = []
        for rollout_index, ro in enumerate(rollouts):
            retention = scorer.score_group(
                records=ro.final_records,
                qa_group=retention_qas,
                speaker_a=episode_row["speaker_a"],
                speaker_b=episode_row["speaker_b"],
            )
            conversation_rewards.append(float(retention["mean_f1"]))
            retention_per_qa_by_rollout[rollout_index] = list(
                retention.get("per_qa") or []
            )
            ro.behavior["conversation_f1"] = float(retention["mean_f1"])
            ro.behavior["num_retention_qas"] = len(retention_qas)
    t_score = time.time() - t_score0

    rewards = [ro.reward for ro in rollouts]
    advantages = group_advantages(rewards)       # A_g, one per rollout

    turn_attributions_by_rollout: List[List[List[Any]]] = []
    turn_validity_by_rollout: List[List[bool]] = []
    turn_span_validity_by_rollout: List[List[bool]] = []
    attributions_by_rollout: List[List[Any]] = []
    hierarchical_mode = args.credit_assignment in {"hierarchical_v1", "hierarchical_v2"}
    if not args.credit_assignment == "hierarchical_v3":
        for ro in rollouts:
            rollout_turn_attributions = []
            rollout_turn_validity = []
            rollout_span_validity = []
            flattened = []
            for turn in ro.turns:
                turn_attributions = attribute_actions(
                    turn.completion,
                    episode_row["qa_group"],
                    ro.per_qa,
                    mask_unscored=(args.credit_assignment == "hierarchical_v2"),
                )
                span_projection_valid = (
                    not hierarchical_mode
                    or valid_for_action_span_credit(
                        turn.completion, len(turn_attributions)
                    )
                )
                policy_credit_valid = span_projection_valid and valid_for_policy_credit(
                    turn.action_log,
                    turn.behavior,
                    stopped_by_guard=bool(turn.stopped_by_guard),
                )
                # Invalid/salvaged actions retain positional alignment but cannot
                # affect the normalization statistics of valid action credit.
                if hierarchical_mode and not policy_credit_valid:
                    turn_attributions = list(gate_action_attributions(
                        turn_attributions, valid=False
                    ))
                rollout_turn_attributions.append(turn_attributions)
                rollout_turn_validity.append(policy_credit_valid)
                rollout_span_validity.append(span_projection_valid)
                flattened.extend(turn_attributions)
            turn_attributions_by_rollout.append(rollout_turn_attributions)
            turn_validity_by_rollout.append(rollout_turn_validity)
            turn_span_validity_by_rollout.append(rollout_span_validity)
            attributions_by_rollout.append(flattened)
    hierarchical_credit = None
    if args.credit_assignment in {"hierarchical_v1", "hierarchical_v2"}:
        hierarchical_credit = compose_hierarchical_advantages(
            session_advantages=advantages,
            attributions=attributions_by_rollout,
            conversation_rewards=conversation_rewards,
            session_weight=args.credit_session_weight,
            action_weight=args.credit_action_weight,
            conversation_weight=args.credit_conversation_weight,
            drop_zero_variance_components=(args.credit_assignment == "hierarchical_v2"),
        )

    v3_prepared_by_rollout = []
    v3_composition = None
    if args.credit_assignment == "hierarchical_v3":
        if args.granularity != "session" or any(len(ro.turns) != 1 for ro in rollouts):
            raise RuntimeError(
                "hierarchical_v3 requires one whole-session completion per rollout"
            )
        # Natural online episodes have no operation/target labels. A producer may
        # opt into decision credit only by publishing this explicit contract.
        contract = episode_row.get("credit_contract") or {}
        expected_operation = contract.get("expected_primary_operation")
        required_targets = contract.get("required_update_target_indices")
        for rollout_index, ro in enumerate(rollouts):
            turn = ro.turns[0]
            action_log = dict(turn.action_log or {})
            related_memory_count = action_log.get("related_memory_count")
            if (
                isinstance(related_memory_count, bool)
                or not isinstance(related_memory_count, int)
                or related_memory_count < 0
            ):
                # Old/malformed executor logs cannot safely define target ranges.
                action_log["valid_action"] = False
                related_memory_count = 0
            prepared = prepare_v3_rollout_credit(
                completion=turn.completion,
                action_log=action_log,
                behavior=turn.behavior,
                current_qa_group=episode_row["qa_group"],
                current_per_qa=ro.per_qa,
                retention_qa_group=retention_qas,
                retention_per_qa=retention_per_qa_by_rollout[rollout_index],
                related_memory_count=related_memory_count,
                stopped_by_guard=bool(turn.stopped_by_guard),
                expected_primary_operation=expected_operation,
                required_update_target_indices=required_targets,
            )
            v3_prepared_by_rollout.append(prepared)
        v3_composition = compose_v3_field_advantages(
            session_advantages=advantages,
            content_scores=[row.content_scores for row in v3_prepared_by_rollout],
            decision_scores=[row.decision_scores for row in v3_prepared_by_rollout],
            conversation_rewards=conversation_rewards,
            session_weight=args.v3_session_weight,
            content_weight=args.v3_content_weight,
            conversation_weight=args.v3_conversation_weight,
            decision_weight=args.v3_decision_weight,
            content_normalization=args.v3_content_normalization,
        )

    difference_rows: List[Dict[str, Any]] = []
    difference_summary: Dict[str, Any] = {
        "enabled": False,
        "logging_only_no_difference_gradient": True,
    }
    if args.difference_diagnostic or args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS:
        difference_start = time.time()
        difference_rows, difference_summary = collect_action_difference_diagnostic(
            scorer=scorer,
            episode_row=episode_row,
            rollouts=rollouts,
            max_ablations=(
                args.loao_max_ablations_per_rollout
                if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS
                else args.difference_diagnostic_max_ablations
            ),
            retention_qa_group=retention_qas,
            retention_per_qa_by_rollout=retention_per_qa_by_rollout,
            include_retention=(
                args.difference_diagnostic_include_retention
                if args.difference_diagnostic else False
            ),
            max_answer_qa_calls_per_rollout=(
                args.loao_max_answer_qa_calls_per_rollout
                if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS
                else None
            ),
            selection_strategy=(
                "state_modifying_first_v1"
                if args.credit_assignment
                == "final_state_anchored_loao_v1_with_operation_priority"
                else "evidence_priority_v1"
            ),
            coalition_interaction=(
                args.credit_assignment
                == PROVENANCE_COALITION_CREDIT_ASSIGNMENT
            ),
            max_coalition_answer_qa_calls_per_rollout=getattr(
                args,
                "loao_max_coalition_answer_qa_calls_per_rollout",
                16,
            ),
            ordered_prefix_path=(
                args.credit_assignment == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT
            ),
            max_ordered_prefix_scorer_calls_per_rollout=getattr(
                args,
                "loao_max_ordered_prefix_scorer_calls_per_rollout",
                4,
            ),
            max_ordered_prefix_answer_qa_calls_per_rollout=getattr(
                args,
                "loao_max_ordered_prefix_answer_qa_calls_per_rollout",
                64,
            ),
            ordered_prefix_scorer_identity=str(
                getattr(args, "reward_scorer_manifest_sha256", None) or ""
            ),
            ordered_prefix_scorer_version=str(
                getattr(
                    args,
                    "reward_scorer_model_integrity_manifest_sha256",
                    None,
                ) or ""
            ),
            state_transition_additive_trunk=(
                args.credit_assignment
                == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
            ),
            max_state_transition_scorer_calls_per_rollout=1,
            max_state_transition_answer_qa_calls_per_rollout=16,
        )
        difference_seconds = time.time() - difference_start
        difference_summary["seconds"] = round(difference_seconds, 3)
        if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS:
            difference_summary["logging_only_no_difference_gradient"] = False
            difference_summary["used_for_policy_gradient"] = True
        t_score += difference_seconds

    loao_result = None
    loao_projection = None
    loao_group_fallback = None
    loao_final_state_anchored = None
    loao_round09_baseline = None
    loao_coalition_routing_comparison = None
    loao_ordered_prefix_routing_comparison = None
    loao_ordered_prefix_activation_evidence = None
    loao_trunk_branch_routing_comparison = None
    loao_routed_action_advantages = None
    loao_field_spans_by_pair: List[Tuple[Any, ...]] = []
    loao_pair_rollout_indices: List[int] = []
    if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS:
        score_rows: Dict[Tuple[int, int, int], float] = {}
        qa_delta_rows: Dict[Tuple[int, int, int], Tuple[float, ...]] = {}
        qa_sign_coherence_credit = (
            args.credit_assignment == QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT
        )
        coalition_interaction_credit = (
            args.credit_assignment == PROVENANCE_COALITION_CREDIT_ASSIGNMENT
        )
        ordered_prefix_path_credit = (
            args.credit_assignment == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT
        )
        trunk_branch_credit = (
            args.credit_assignment
            == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
        )
        coalition_singleton_score_rows: Dict[
            Tuple[int, int, int, str], float
        ] = {}
        coalition_adjusted_score_rows: Dict[
            Tuple[int, int, int, str], float
        ] = {}
        ordered_prefix_singleton_score_rows: Dict[
            Tuple[int, int, int, str], float
        ] = {}
        ordered_prefix_path_score_rows: Dict[
            Tuple[int, int, int, str], float
        ] = {}
        ordered_prefix_components_by_decision: Dict[
            Tuple[int, int], set[Tuple[int, ...]]
        ] = {}
        for row in difference_rows:
            if row.get("qa_channel") != "current":
                continue
            key = (
                int(row["rollout_index"]),
                int(row.get("turn_position", 0)),
                int(row["action_index"]),
            )
            if key in score_rows:
                raise RuntimeError(f"duplicate current-channel LOAO score for {key}")
            singleton_score = float(row["difference_score"])
            score_rows[key] = singleton_score
            if coalition_interaction_credit:
                channel_key = (*key, "current")
                adjusted_raw = row.get("coalition_adjusted_score")
                if (
                    adjusted_raw is None
                    or row.get("coalition_stop_gradient_metadata") is not True
                    or float(row.get("singleton_difference_score", math.nan))
                    != singleton_score
                ):
                    raise RuntimeError(
                        f"misaligned coalition LOAO metadata for {channel_key}"
                    )
                adjusted_score = float(adjusted_raw)
                if not math.isfinite(adjusted_score):
                    raise RuntimeError(
                        f"nonfinite coalition LOAO metadata for {channel_key}"
                    )
                coalition_singleton_score_rows[channel_key] = singleton_score
                coalition_adjusted_score_rows[channel_key] = adjusted_score
                score_rows[key] = adjusted_score
            if ordered_prefix_path_credit:
                channel_key = (*key, "current")
                path_raw = row.get("ordered_prefix_path_score")
                if (
                    path_raw is None
                    or row.get("ordered_prefix_stop_gradient_metadata") is not True
                    or float(row.get(
                        "ordered_prefix_singleton_score", math.nan,
                    )) != singleton_score
                ):
                    raise RuntimeError(
                        f"misaligned ordered-prefix LOAO metadata for {channel_key}"
                    )
                path_score = float(path_raw)
                if not math.isfinite(path_score):
                    raise RuntimeError(
                        f"nonfinite ordered-prefix LOAO metadata for {channel_key}"
                    )
                ordered_prefix_singleton_score_rows[channel_key] = singleton_score
                ordered_prefix_path_score_rows[channel_key] = path_score
                score_rows[key] = path_score
                component_raw = row.get(
                    "ordered_prefix_component_action_indices"
                )
                fallback_reason = row.get(
                    "ordered_prefix_component_fallback_reason"
                )
                if component_raw is not None and fallback_reason is None:
                    if not isinstance(component_raw, list):
                        raise RuntimeError(
                            f"malformed ordered-prefix component for {channel_key}"
                        )
                    component = tuple(int(value) for value in component_raw)
                    ordered_prefix_components_by_decision.setdefault(
                        (key[0], key[1]), set()
                    ).add(component)
            if qa_sign_coherence_credit:
                deltas_raw = row.get("per_qa_deltas")
                qa_indices = row.get("eligible_qa_indices")
                if (
                    not isinstance(deltas_raw, list)
                    or not isinstance(qa_indices, list)
                    or not deltas_raw
                    or len(deltas_raw) != len(qa_indices)
                    or len(set(qa_indices)) != len(qa_indices)
                    or any(
                        isinstance(index, bool)
                        or not isinstance(index, int)
                        or index < 0
                        for index in qa_indices
                    )
                    or row.get("per_qa_deltas_stop_gradient") is not True
                ):
                    raise RuntimeError(
                        f"misaligned per-QA LOAO metadata for {key}"
                    )
                deltas = tuple(float(value) for value in deltas_raw)
                if any(not math.isfinite(value) for value in deltas):
                    raise RuntimeError(
                        f"nonfinite per-QA LOAO metadata for {key}"
                    )
                qa_delta_rows[key] = deltas

        scores_by_pair: List[List[Optional[float]]] = []
        qa_deltas_by_pair: List[List[Optional[Tuple[float, ...]]]] = []
        coalition_singleton_scores_by_pair: List[List[Optional[float]]] = []
        ordered_prefix_singleton_scores_by_pair: List[
            List[Optional[float]]
        ] = []
        ordered_prefix_components_by_pair: List[List[Tuple[int, ...]]] = []
        operations_by_pair: List[List[str]] = []
        trace_action_keys: set[Tuple[int, int, int]] = set()
        for rollout_group_index, rollout in enumerate(rollouts):
            rollout_index = int(rollout.rollout_index)
            for turn_position, turn in enumerate(rollout.turns):
                trace = turn.executor_trace
                if trace is None or not trace.credit_eligible:
                    spans = ()
                    operations = []
                else:
                    spans = tuple(trace.action_field_spans)
                    operations = list(trace.operations())
                    if len(operations) != len(spans):
                        raise RuntimeError(
                            "eligible canonical trace lost its action/span bijection"
                        )
                loao_field_spans_by_pair.append(spans)
                loao_pair_rollout_indices.append(rollout_group_index)
                operations_by_pair.append(operations)
                pair_keys = [
                    (
                        rollout_index, turn_position, action_index
                    )
                    for action_index in range(len(spans))
                ]
                trace_action_keys.update(pair_keys)
                scores_by_pair.append([
                    score_rows.get(key) for key in pair_keys
                ])
                if qa_sign_coherence_credit:
                    qa_deltas_by_pair.append([
                        qa_delta_rows.get(key) for key in pair_keys
                    ])
                if coalition_interaction_credit:
                    coalition_singleton_scores_by_pair.append([
                        coalition_singleton_score_rows.get((*key, "current"))
                        for key in pair_keys
                    ])
                if ordered_prefix_path_credit:
                    ordered_prefix_singleton_scores_by_pair.append([
                        ordered_prefix_singleton_score_rows.get((*key, "current"))
                        for key in pair_keys
                    ])
                    ordered_prefix_components_by_pair.append(sorted(
                        ordered_prefix_components_by_decision.get(
                            (rollout_index, turn_position), set()
                        )
                    ))
        if qa_sign_coherence_credit and set(qa_delta_rows) != set(score_rows):
            raise RuntimeError(
                "per-QA LOAO metadata and scalar scores lost keyed alignment"
            )
        if qa_sign_coherence_credit and not set(score_rows).issubset(
            trace_action_keys
        ):
            raise RuntimeError(
                "per-QA LOAO metadata references an absent trace action"
            )
        if coalition_interaction_credit:
            if (
                set(coalition_singleton_score_rows)
                != set(coalition_adjusted_score_rows)
            ):
                raise RuntimeError(
                    "coalition singleton and adjusted scores lost keyed alignment"
                )
            expected_coalition_score_keys = {
                (*key, "current") for key in score_rows
            }
            if set(coalition_adjusted_score_rows) != expected_coalition_score_keys:
                raise RuntimeError(
                    "coalition metadata and current-channel scalar scores lost "
                    "keyed alignment"
                )
            coalition_trace_keys = {
                (*key, "current") for key in trace_action_keys
            }
            if not set(coalition_adjusted_score_rows).issubset(
                coalition_trace_keys
            ):
                raise RuntimeError(
                    "coalition LOAO metadata references an absent trace action"
                )
        if ordered_prefix_path_credit:
            if (
                set(ordered_prefix_singleton_score_rows)
                != set(ordered_prefix_path_score_rows)
            ):
                raise RuntimeError(
                    "ordered-prefix singleton and path scores lost keyed alignment"
                )
            expected_path_score_keys = {
                (*key, "current") for key in score_rows
            }
            if set(ordered_prefix_path_score_rows) != expected_path_score_keys:
                raise RuntimeError(
                    "ordered-prefix metadata and current-channel scores lost "
                    "keyed alignment"
                )
            path_trace_keys = {
                (*key, "current") for key in trace_action_keys
            }
            if not set(ordered_prefix_path_score_rows).issubset(path_trace_keys):
                raise RuntimeError(
                    "ordered-prefix LOAO metadata references an absent trace action"
                )
        loao_result = group_center_loao_scores(
            scores_by_pair,
            operations_by_pair,
            min_scored_actions=args.loao_min_scored_actions,
            min_scored_fraction=args.loao_min_scored_fraction,
            zero_var_eps=args.loao_zero_var_eps,
            advantage_clip=args.loao_adv_clip,
        )
        if args.credit_assignment == "loao_group_fallback_v1":
            loao_group_fallback = route_group_centered_fallback(
                local_action_advantages=loao_result.action_advantages,
                pair_rollout_indices=loao_pair_rollout_indices,
                rollout_group_advantages=advantages,
                local_credit_active=loao_result.active,
            )
            loao_routed_action_advantages = (
                loao_group_fallback.action_advantages
            )
        elif args.credit_assignment in FINAL_STATE_ANCHORED_LOAO_ASSIGNMENTS:
            if args.granularity != "session" or any(
                len(rollout.turns) != 1 for rollout in rollouts
            ):
                raise RuntimeError(
                    f"{args.credit_assignment} requires exactly one "
                    "whole-session decision per trajectory"
                )
            if args.credit_assignment in ADAPTIVE_BOUNDARY_LOAO_ASSIGNMENTS:
                loao_final_state_anchored = (
                    route_adaptive_final_state_anchored_loao(
                        marginal_scores=scores_by_pair,
                        operations_by_pair=operations_by_pair,
                        pair_rollout_indices=loao_pair_rollout_indices,
                        rollout_group_advantages=advantages,
                        min_directional_actions=4,
                        normalization_epsilon=1e-6,
                        conservation_tolerance=1e-4,
                        segment_mass_allocation=(
                            "scored_action_count"
                            if args.credit_assignment
                            == "final_state_anchored_loao_v1_with_density_aware_adaptive_boundaries"
                            else "equal_active_segments"
                        ),
                        confidence_shrinkage_constant=(
                            4.0
                            if args.credit_assignment
                            == "final_state_anchored_loao_v1_with_confidence_aware_shrinkage"
                            else None
                        ),
                        support_confined_variance_control=(
                            args.credit_assignment in {
                                "final_state_anchored_loao_v1_with_support_confined_variance_control",
                                QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT,
                                PROVENANCE_COALITION_CREDIT_ASSIGNMENT,
                                ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT,
                                STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT,
                            }
                        ),
                        per_qa_deltas_by_pair=(
                            qa_deltas_by_pair
                            if qa_sign_coherence_credit else None
                        ),
                        qa_sign_coherence_credit=qa_sign_coherence_credit,
                    )
                )
                if trunk_branch_credit:
                    loao_round09_baseline = loao_final_state_anchored
                    loao_final_state_anchored = (
                        apply_state_transition_trunk_branch_credit(
                            round09=loao_round09_baseline,
                            marginal_scores=scores_by_pair,
                            operations_by_pair=operations_by_pair,
                            pair_rollout_indices=loao_pair_rollout_indices,
                            rollout_group_advantages=advantages,
                            trunk_fraction=0.5,
                            normalization_epsilon=1e-6,
                            conservation_tolerance=1e-4,
                        )
                    )
                    loao_trunk_branch_routing_comparison = (
                        compare_action_routing_to_baseline(
                            candidate=(
                                loao_final_state_anchored.action_advantages
                            ),
                            baseline=loao_round09_baseline.action_advantages,
                            pair_rollout_indices=loao_pair_rollout_indices,
                            normalization_epsilon=1e-6,
                        )
                    )
                if coalition_interaction_credit or ordered_prefix_path_credit:
                    baseline_scores = (
                        coalition_singleton_scores_by_pair
                        if coalition_interaction_credit
                        else ordered_prefix_singleton_scores_by_pair
                    )
                    loao_round09_baseline = (
                        route_adaptive_final_state_anchored_loao(
                            marginal_scores=baseline_scores,
                            operations_by_pair=operations_by_pair,
                            pair_rollout_indices=loao_pair_rollout_indices,
                            rollout_group_advantages=advantages,
                            min_directional_actions=4,
                            normalization_epsilon=1e-6,
                            conservation_tolerance=1e-4,
                            segment_mass_allocation="equal_active_segments",
                            support_confined_variance_control=True,
                        )
                    )
                    loao_coalition_routing_comparison = (
                        compare_action_routing_to_baseline(
                            candidate=(
                                loao_final_state_anchored.action_advantages
                            ),
                            baseline=loao_round09_baseline.action_advantages,
                            pair_rollout_indices=loao_pair_rollout_indices,
                            normalization_epsilon=1e-6,
                        )
                    )
                    if ordered_prefix_path_credit:
                        loao_ordered_prefix_routing_comparison = (
                            loao_coalition_routing_comparison
                        )
                        loao_coalition_routing_comparison = None
                        loao_ordered_prefix_activation_evidence = (
                            linked_ordered_prefix_activation_evidence(
                                candidate_scores=scores_by_pair,
                                baseline_scores=(
                                    ordered_prefix_singleton_scores_by_pair
                                ),
                                operations_by_pair=operations_by_pair,
                                candidate_weights=(
                                    loao_final_state_anchored.action_advantages
                                ),
                                baseline_weights=(
                                    loao_round09_baseline.action_advantages
                                ),
                                ordered_components_by_pair=(
                                    ordered_prefix_components_by_pair
                                ),
                                pair_rollout_indices=loao_pair_rollout_indices,
                                epsilon=1e-6,
                            )
                        )
            else:
                loao_final_state_anchored = route_final_state_anchored_loao(
                    marginal_scores=scores_by_pair,
                    pair_rollout_indices=loao_pair_rollout_indices,
                    rollout_group_advantages=advantages,
                    min_directional_actions=4,
                    normalization_epsilon=1e-6,
                    conservation_tolerance=1e-4,
                )
            loao_routed_action_advantages = (
                loao_final_state_anchored.action_advantages
            )
        else:
            loao_routed_action_advantages = loao_result.action_advantages

    # ---- 3. per-decision advantages with the validity gate -------------------
    # Build the flat list of (prompt, completion, advantage_gt) pairs.
    # The decoded completion text has special tokens stripped, so a rollout's
    # own EOS would otherwise never appear in the scored tokens and the STOP
    # decision — the thing the no-EOS penalty exists to train — would get no
    # gradient. Re-append the EOS token to pairs whose rollout emitted it.
    eos_text = tokenizer.eos_token or ""
    pairs: List[Tuple[str, str, float, Optional[Tuple[float, ...]], List[str]]] = []
    v3_pair_payloads: List[Optional[Tuple[Any, Any]]] = []
    op_counter: Counter = Counter()
    n_invalid = 0
    n_span_projection_invalid = 0
    loao_pair_index = 0
    for g, ro in enumerate(rollouts):
        a_g = advantages[g]
        action_cursor = 0
        for turn_index, turn in enumerate(ro.turns):
            if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS:
                spans = loao_field_spans_by_pair[loao_pair_index]
                n_turn_actions = len(spans)
                valid = bool(spans)
                a_gt = 0.0
                action_advantages = None
                v3_payload = None
                if not valid:
                    n_span_projection_invalid += 1
                    n_invalid += 1
            elif args.credit_assignment == "hierarchical_v3":
                prepared = v3_prepared_by_rollout[g]
                valid = prepared.valid_for_credit
                n_turn_actions = len(prepared.field_spans)
                if not valid:
                    n_span_projection_invalid += 1
                turn_credit = v3_composition.rollouts[g] if valid else None
                if valid:
                    a_gt = turn_credit.syntax_advantage
                    action_advantages = None
                    v3_payload = (prepared, turn_credit)
                else:
                    a_gt = min(a_g, 0.0) - args.validity_penalty
                    action_advantages = None
                    v3_payload = None
                    n_invalid += 1
            else:
                turn_attributions = turn_attributions_by_rollout[g][turn_index]
                n_turn_actions = len(turn_attributions)
                span_projection_valid = turn_span_validity_by_rollout[g][turn_index]
                if not span_projection_valid:
                    n_span_projection_invalid += 1
                valid = turn_validity_by_rollout[g][turn_index]
                v3_payload = None
                if valid:
                    if hierarchical_credit is None:
                        a_gt = a_g
                        action_advantages = None
                    else:
                        a_gt = hierarchical_credit[g].syntax_advantage
                        action_advantages = hierarchical_credit[g].action_advantages[
                            action_cursor : action_cursor + n_turn_actions
                        ]
                else:
                    a_gt = min(a_g, 0.0) - args.validity_penalty
                    action_advantages = None
                    n_invalid += 1
            action_cursor += n_turn_actions
            # Session mode emits a BATCH per decision; count each applied op so the
            # distribution is meaningful (episode mode has one op per turn).
            applied = turn.action_log.get("applied_operations")
            if applied:
                for op in applied:
                    op_counter[op or "?"] += 1
            else:
                op_counter[turn.action_log.get("applied_operation") or "?"] += 1
            comp_text = turn.completion + (
                eos_text if getattr(turn, "emitted_eos", False) else ""
            )
            pairs.append((
                turn.prompt,
                comp_text,
                a_gt,
                action_advantages,
                list(getattr(turn, "image_paths", []) or []),
            ))
            v3_pair_payloads.append(v3_payload)
            loao_pair_index += int(
                args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS
            )
    if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS and (
        loao_pair_index != len(loao_field_spans_by_pair)
    ):
        raise RuntimeError("LOAO completion pairs and trace spans lost alignment")

    # ---- 4. loss + single optimizer step -------------------------------------
    # First pass: count completion tokens for token-mean normalization.
    tokenizer.truncation_side = "left"
    pair_comp_lens = []
    pair_prompt_lens = []
    pair_token_advantages: List[Optional[List[float]]] = []
    offsets_by_completion = []
    for prompt, completion, a_gt, action_advantages, image_paths in pairs:
        if image_paths:
            prompt_inputs = manager_pixels.build_inputs(
                manager_pixels.active_processor(), [prompt], [list(image_paths)]
            )
            pair_prompt_lens.append(int(prompt_inputs["input_ids"].shape[1]))
        else:
            try:
                prompt_encoding = tokenizer(
                    prompt, add_special_tokens=True, truncation=False
                )
            except TypeError:  # minimal test tokenizers; never the sealed one
                prompt_encoding = tokenizer(prompt, add_special_tokens=True)
            pair_prompt_lens.append(len(prompt_encoding.input_ids))
        encoded = tokenizer(
            completion,
            add_special_tokens=False,
            return_offsets_mapping=(
                args.credit_assignment == "hierarchical_v3"
                or args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS
            ),
        )
        pair_comp_lens.append(len(encoded.input_ids))
        if (
            args.credit_assignment == "hierarchical_v3"
            or args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS
        ):
            offsets_by_completion.append(list(encoded.offset_mapping))
            pair_token_advantages.append(None)
        else:
            pair_token_advantages.append(
                token_advantages(
                    tokenizer, completion, a_gt, action_advantages,
                    conserve_action_mean=(args.credit_assignment == "hierarchical_v2"),
                )
                if action_advantages is not None
                else None
            )
    if args.credit_assignment == "hierarchical_v3":
        field_spans_by_completion = []
        syntax_advantages = []
        decision_advantages = []
        content_advantages = []
        decision_masks = []
        content_masks = []
        for pair, payload in zip(pairs, v3_pair_payloads):
            syntax_advantages.append(float(pair[2]))
            if payload is None:
                field_spans_by_completion.append(())
                decision_advantages.append(())
                content_advantages.append(())
                decision_masks.append(())
                content_masks.append(())
            else:
                prepared, credit = payload
                field_spans_by_completion.append(prepared.field_spans)
                decision_advantages.append(credit.decision_advantages)
                content_advantages.append(credit.content_advantages)
                decision_masks.append(credit.decision_masks)
                content_masks.append(credit.content_masks)
        v3_projector = (
            group_action_mass_conserving_field_token_advantages
            if args.v3_field_projection == "action_mass"
            else group_mean_conserving_field_token_advantages
        )
        pair_token_advantages = v3_projector(
            offsets_by_completion=offsets_by_completion,
            field_spans_by_completion=field_spans_by_completion,
            syntax_advantages=syntax_advantages,
            decision_advantages=decision_advantages,
            content_advantages=content_advantages,
            decision_masks=decision_masks,
            content_masks=content_masks,
        )
    elif args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS:
        assert loao_result is not None
        assert loao_routed_action_advantages is not None
        loao_projection = project_action_mass_to_tokens(
            offsets_by_completion=offsets_by_completion,
            field_spans_by_completion=loao_field_spans_by_pair,
            action_advantages=loao_routed_action_advantages,
        )
        pair_token_advantages = [
            list(values) for values in loao_projection.token_advantages
        ]
    total_tokens = max(1, sum(pair_comp_lens))
    loao_policy_denominator = (
        max(
            1,
            (
                loao_final_state_anchored.active_trajectory_count
                if loao_final_state_anchored is not None
                else loao_projection.scored_actions
            ),
        )
        if loao_projection is not None else None
    )

    model.train()
    core.config.use_cache = False                # required by grad checkpointing
    # NOTE: no zero_grad here — gradients accumulate across the window; the
    # caller zeroed before the window started.

    sum_loss = 0.0
    sum_kl = 0.0
    sum_pg = 0.0
    sum_pg_abs_advantage_mass = 0.0
    sum_policy_logp = 0.0
    sum_reference_logp = 0.0
    counted = 0
    policy_logprob_dtypes: set[str] = set()
    reference_logprob_dtypes: set[str] = set()
    for pair_position, (
        (prompt, completion, a_gt, _, image_paths), n_comp, token_credit
    ) in enumerate(zip(pairs, pair_comp_lens, pair_token_advantages)):
        if n_comp == 0:
            if ddp_enabled():
                raise RuntimeError(
                    "DDP rollout produced a zero-token completion; refusing to "
                    "desynchronize the fixed G backward-collective schedule"
                )
            continue

        # Chunk counts vary by session and therefore by DDP rank.  Suppress
        # reducer collectives for every local decision except the final one;
        # the final backward synchronizes the sum of all local chunk gradients.
        # This preserves one group-level collective per rank without padding or
        # silently dropping chunks.  Historical one-session-decision runs keep
        # their original one-collective-per-G-pair behavior.
        backward_context = (
            model.no_sync()
            if (
                args.granularity == "chunked_session"
                and isinstance(model, DistributedDataParallel)
                and pair_position < len(pairs) - 1
            )
            else contextlib.nullcontext()
        )
        with backward_context:
            logp = completion_token_logprobs(
                model, tokenizer, prompt, completion, device,
                args.max_prompt_length, image_paths=image_paths,
            )
            if logp is None:
                if ddp_enabled():
                    raise RuntimeError(
                        "DDP policy completion produced no log-probabilities; "
                        "refusing to desynchronize the fixed G backward-collective "
                        "schedule"
                    )
                continue

            ref_logp = ref_completion_logprobs(
                model, tokenizer, prompt, completion, device,
                args.max_prompt_length,
                use_ref_adapter=bool(args.init_adapter_path),
                image_paths=image_paths,
            )
            ref_logp = ref_logp.detach()

            # Align lengths defensively (tokenization is deterministic, but guard).
            if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS and (
                int(logp.shape[0]) != n_comp or int(ref_logp.shape[0]) != n_comp
            ):
                raise RuntimeError(
                    "LOAO action-mass routing requires exact policy/reference/token "
                    f"length equality: policy={int(logp.shape[0])} "
                    f"reference={int(ref_logp.shape[0])} completion={n_comp}"
                )
            n = min(logp.shape[0], ref_logp.shape[0])
            logp_n, ref_n = logp[:n], ref_logp[:n]
            policy_logprob_dtypes.add(str(logp_n.dtype))
            reference_logprob_dtypes.add(str(ref_n.dtype))
            if token_credit is None:
                advantage_n = torch.full_like(logp_n, float(a_gt))
            else:
                if len(token_credit) != n_comp:
                    raise RuntimeError(
                        f"token-credit length {len(token_credit)} != completion "
                        f"length {n_comp}"
                    )
                advantage_n = torch.tensor(
                    token_credit[:n], device=logp_n.device, dtype=logp_n.dtype
                )

            ratio = torch.exp(logp_n - logp_n.detach())  # ==1, carries grad
            delta = ref_n - logp_n
            per_token_kl = torch.exp(delta) - delta - 1.0  # k3, >=0
            if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS:
                # GC-LOAO assigns one conserved unit of gradient mass per scored
                # action, independent of its payload length. KL remains the same
                # completion-token mean as the control.
                pg_loss = (-(ratio * advantage_n)).sum() / (
                    loao_policy_denominator * accum_steps
                )
                kl_loss = args.beta * per_token_kl.sum() / (
                    total_tokens * accum_steps
                )
                loss_pair = (pg_loss + kl_loss) * float(
                    getattr(args, "_rl_loss_scale", 1.0)
                )
            else:
                per_token_loss = -(ratio * advantage_n) + args.beta * per_token_kl
                # Token-mean over this episode's group, then averaged over the
                # accumulation window. Backward now to free the graph.
                loss_pair = (
                    per_token_loss.sum()
                    / (total_tokens * accum_steps)
                    * float(getattr(args, "_rl_loss_scale", 1.0))
                )
            loss_pair.backward()

        sum_loss += float(loss_pair.detach())
        sum_kl += float(per_token_kl.sum().detach())
        sum_pg += float((-(ratio.detach() * advantage_n)).sum())
        sum_pg_abs_advantage_mass += float(advantage_n.detach().abs().sum())
        sum_policy_logp += float(logp_n.detach().sum())
        sum_reference_logp += float(ref_n.detach().sum())
        counted += n

    # ---- 5. metrics (NO clip/step here — caller steps every accum_steps) ------
    n_ro = max(1, len(rollouts))
    turn_token_counts = [
        int(turn.num_completion_tokens)
        for rollout in rollouts
        for turn in rollout.turns
    ]
    rollout_token_counts = [
        sum(int(turn.num_completion_tokens) for turn in rollout.turns)
        for rollout in rollouts
    ]
    prompt_token_counts = [
        int(getattr(turn, "prompt_num_tokens", 0) or 0)
        for rollout in rollouts
        for turn in rollout.turns
    ]
    padded_prompt_token_counts = [
        int(getattr(turn, "padded_prompt_num_tokens", 0) or 0)
        for rollout in rollouts
        for turn in rollout.turns
    ]
    full_sequence_token_counts = [
        padded + completion
        for padded, completion in zip(padded_prompt_token_counts, turn_token_counts)
    ]
    behavior_summary = {
        "trunc_frac": sum(ro.behavior.get("trunc_frac", 0.0) for ro in rollouts) / n_ro,
        "dup_frac": sum(ro.behavior.get("dup_frac", 0.0) for ro in rollouts) / n_ro,
        "no_eos_frac": sum(ro.behavior.get("no_eos_frac", 0.0) for ro in rollouts) / n_ro,
        "phantom_frac": sum(ro.behavior.get("phantom_frac", 0.0) for ro in rollouts) / n_ro,
        "phantom_refs": sum(ro.behavior.get("phantom_refs", 0) for ro in rollouts),
        "total_image_refs": sum(ro.behavior.get("total_image_refs", 0) for ro in rollouts),
        "guard_stops": sum(ro.behavior.get("guard_stops", 0) for ro in rollouts),
        "duplicates_dropped": sum(ro.behavior.get("duplicates_dropped", 0) for ro in rollouts),
        "num_actions": sum(ro.behavior.get("num_actions", 0) for ro in rollouts),
        "completion_tokens_mean": (
            statistics.fmean(rollout_token_counts) if rollout_token_counts else 0.0
        ),
        "completion_tokens_max": max(rollout_token_counts, default=0),
        "completion_tokens_per_pair": turn_token_counts,
        "prompt_tokens_per_pair": prompt_token_counts,
        "padded_prompt_tokens_per_pair": padded_prompt_token_counts,
        "full_sequence_tokens_per_pair": full_sequence_token_counts,
        "prompt_tokens_max": max(prompt_token_counts, default=0),
        "padded_prompt_tokens_max": max(padded_prompt_token_counts, default=0),
        "full_sequence_tokens_max": max(full_sequence_token_counts, default=0),
        "max_new_tokens_hit_frac": (
            sum(tokens >= args.max_new_tokens for tokens in turn_token_counts)
            / max(1, len(turn_token_counts))
        ),
        "length_frac_mean": statistics.fmean(
            [float(ro.length_frac) for ro in rollouts]
        ),
        # v2 reward terms (None-safe means; None when the term is off/no targets)
        "macro_f1": (lambda v: sum(v) / len(v) if v else None)(
            [ro.behavior.get("macro_f1") for ro in rollouts if ro.behavior.get("macro_f1") is not None]),
        "name_coverage": (lambda v: sum(v) / len(v) if v else None)(
            [ro.behavior.get("name_coverage") for ro in rollouts if ro.behavior.get("name_coverage") is not None]),
        "name_targets": max((ro.behavior.get("name_targets") or 0) for ro in rollouts),
    } if any(ro.behavior for ro in rollouts) else {}
    if r4 is not None:
        # r4 components, logged separately: existing (QA + penalties), grounding, contrast,
        # and the two compatibility means whose GAP should grow during training.
        from image_rewards_r4 import R4_LOG_KEYS, R4_SUM_KEYS
        behavior_summary["reward_version"] = "r4"
        for key in R4_LOG_KEYS:
            vals = [ro.behavior.get(key) for ro in rollouts if ro.behavior.get(key) is not None]
            behavior_summary[key] = (sum(vals) / len(vals)) if vals else None
        for key in R4_SUM_KEYS:
            behavior_summary[key] = sum(int(ro.behavior.get(key) or 0) for ro in rollouts)
        # per-rollout components, so the logs show WHICH term produced the within-group spread
        # (the group-relative advantage only sees differences between the G rollouts)
        behavior_summary["r4_per_rollout"] = [
            {"existing": ro.behavior.get("reward_existing"), "ground": ro.behavior.get("r_ground"),
             "contrast": ro.behavior.get("r_contrast"), "image_memories": ro.behavior.get("image_memories")}
            for ro in rollouts]
        behavior_summary["judge_calls_total"] = int(getattr(r4.judge, "calls", 0))
        behavior_summary["judge_seconds_total"] = round(float(getattr(r4.judge, "seconds", 0.0)), 1)

    credit_summary: Dict[str, Any] = {"mode": args.credit_assignment}
    if hierarchical_credit is not None:
        flat_attributions = [item for rollout in attributions_by_rollout for item in rollout]
        local_scores = [
            float(item.local_score)
            for item in flat_attributions
            if item.local_score is not None
        ]
        local_score_std = statistics.pstdev(local_scores) if len(local_scores) > 1 else 0.0
        conversation_reward_std = (
            statistics.pstdev(conversation_rewards)
            if conversation_rewards is not None and len(conversation_rewards) > 1
            else 0.0
        )
        action_active = bool(local_scores) and (
            args.credit_assignment != "hierarchical_v2" or local_score_std > 1e-8
        )
        conversation_active = conversation_rewards is not None and (
            args.credit_assignment != "hierarchical_v2"
            or conversation_reward_std > 1e-8
        )
        active_weight = (
            args.credit_session_weight
            + (args.credit_action_weight if action_active else 0.0)
            + (args.credit_conversation_weight if conversation_active else 0.0)
        )
        operation_diagnostics = {}
        for operation in ("ADD", "UPDATE", "DELETE", "NOOP"):
            rows = [item for item in flat_attributions if item.operation == operation]
            operation_diagnostics[operation] = {
                "count": len(rows),
                "eligible": sum(item.local_score is not None for item in rows),
                "masked": sum(item.local_score is None for item in rows),
                "duplicates": sum(item.is_duplicate for item in rows),
                "retrieved": sum(item.used_by_retrieval for item in rows),
            }
        credit_summary.update({
            "weights": {
                "session": args.credit_session_weight,
                "action": args.credit_action_weight,
                "conversation": args.credit_conversation_weight,
            },
            "actions": len(flat_attributions),
            "actions_with_clue_credit": sum(bool(item.clue_qa_indices) for item in flat_attributions),
            "actions_used_by_retrieval": sum(item.used_by_retrieval for item in flat_attributions),
            "actions_with_local_score": sum(item.local_score is not None for item in flat_attributions),
            "actions_masked_without_counterfactual": sum(
                item.local_score is None for item in flat_attributions
            ),
            "duplicate_actions": sum(item.is_duplicate for item in flat_attributions),
            "span_projection_invalid_completions": n_span_projection_invalid,
            "action_clue_coverage": (
                sum(bool(item.clue_qa_indices) for item in flat_attributions)
                / max(1, len(flat_attributions))
            ),
            "action_retrieval_use": (
                sum(item.used_by_retrieval for item in flat_attributions)
                / max(1, len(flat_attributions))
            ),
            "retention_qas": len(retention_qas),
            "conversation_rewards": conversation_rewards,
            "local_score_std": local_score_std,
            "conversation_reward_std": conversation_reward_std,
            "component_active": {
                "session": True,
                "action": action_active,
                "conversation": conversation_active,
            },
            "effective_weights": {
                "session": args.credit_session_weight / active_weight,
                "action": (
                    args.credit_action_weight / active_weight if action_active else 0.0
                ),
                "conversation": (
                    args.credit_conversation_weight / active_weight
                    if conversation_active else 0.0
                ),
            },
            "operations": operation_diagnostics,
        })
    elif loao_result is not None:
        loao_stats = loao_result.to_dict()
        loao_stats.pop("action_advantages", None)
        if loao_final_state_anchored is not None:
            # The historical group-centered LOAO pool remains useful as a
            # diagnostic, but R4 activation is defined by the conserved
            # final-state router rather than that historical group gate.
            loao_stats["local_group_centered_active"] = loao_stats.pop("active")
            loao_stats["local_group_centered_gate_reason"] = loao_stats.pop(
                "gate_reason"
            )
        projection_stats = (
            loao_projection.to_dict() if loao_projection is not None else {}
        )
        projection_stats.pop("token_advantages", None)
        fallback_stats: Dict[str, Any] = {}
        if loao_group_fallback is not None:
            fallback_stats = loao_group_fallback.to_dict()
            fallback_stats.pop("action_advantages", None)
            fallback_stats.update({
                # Keep sparse local-estimator metrics distinct from dense
                # gradient-routing metrics.  The fallback must not be reported
                # as if every action had an answer counterfactual.
                "local_scored_action_count": loao_result.scored_action_count,
                "local_scored_action_fraction": loao_result.scored_action_fraction,
                "routed_action_fraction": (
                    loao_group_fallback.routed_action_count
                    / max(1, loao_group_fallback.total_action_count)
                ),
                "active": (
                    loao_result.active
                    or loao_group_fallback.fallback_abs_advantage_mass
                    > args.loao_zero_var_eps
                ),
            })
        anchored_stats: Dict[str, Any] = {}
        if loao_final_state_anchored is not None:
            anchored_stats = loao_final_state_anchored.to_dict()
            anchored_stats.pop("action_advantages", None)
            anchored_stats.update({
                "estimator": args.credit_assignment,
                "trajectory_advantage_mass_conserved": True,
                "invalid_or_unscored_actions_masked": True,
                "extra_policy_rollouts": 0,
                "extra_scorer_calls_vs_loao_action_v1": int(
                    difference_summary.get("coalition_scorer_calls", 0)
                    + difference_summary.get("ordered_prefix_scorer_calls", 0)
                    + difference_summary.get("state_transition_scorer_calls", 0)
                ),
                "counterfactual_selection_strategy": (
                    "state_modifying_first_v1"
                    if args.credit_assignment
                    == "final_state_anchored_loao_v1_with_operation_priority"
                    else (
                        "evidence_priority_v1_plus_one_additive_state_transition"
                        if trunk_branch_credit
                        else "evidence_priority_v1"
                    )
                ),
            })
        coalition_stats: Dict[str, Any] = {}
        if coalition_interaction_credit:
            if (
                loao_round09_baseline is None
                or loao_coalition_routing_comparison is None
            ):
                raise RuntimeError(
                    "coalition mode lost its exact Round-09 routing baseline"
                )
            comparison_stats = loao_coalition_routing_comparison.to_dict()
            coalition_stats = {
                "provenance_coalition_interaction_active": True,
                "coalition_candidate_component_count": int(
                    difference_summary.get(
                        "coalition_candidate_component_count", 0
                    )
                ),
                "coalition_scored_component_count": int(
                    difference_summary.get("coalition_scored_component_count", 0)
                ),
                "coalition_fallback_component_count": int(
                    difference_summary.get(
                        "coalition_fallback_component_count", 0
                    )
                ),
                "coalition_effective_component_count": int(
                    difference_summary.get(
                        "coalition_effective_component_count", 0
                    )
                ),
                "coalition_effective_trajectory_count": int(
                    difference_summary.get(
                        "coalition_effective_trajectory_count", 0
                    )
                ),
                "coalition_scorer_calls": int(
                    difference_summary.get("coalition_scorer_calls", 0)
                ),
                "coalition_answer_qa_calls": int(
                    difference_summary.get("coalition_answer_qa_calls", 0)
                ),
                "coalition_cache_hits": int(
                    difference_summary.get("coalition_cache_hits", 0)
                ),
                "coalition_score_conservation_residual_max": float(
                    difference_summary.get(
                        "coalition_score_conservation_residual_max", 0.0
                    )
                ),
                "coalition_stop_gradient_metadata": bool(
                    difference_summary.get(
                        "coalition_stop_gradient_metadata", False
                    )
                ),
                "coalition_round09_baseline_conservation_residual_max": (
                    loao_round09_baseline.conservation_residual_max
                ),
                "coalition_round09_baseline_segment_conservation_residual_max": (
                    loao_round09_baseline.segment_conservation_residual_max
                ),
                "coalition_round09_baseline_zero_mask_residual_max": (
                    loao_round09_baseline
                    .support_confined_zero_mask_residual_max
                ),
                "coalition_final_weight_difference_max": comparison_stats[
                    "weight_difference_max"
                ],
                "coalition_final_weight_difference_abs_sum": comparison_stats[
                    "weight_difference_abs_sum"
                ],
                "coalition_changed_action_weight_count": comparison_stats[
                    "changed_action_count"
                ],
                "coalition_changed_weight_trajectory_count": comparison_stats[
                    "changed_trajectory_count"
                ],
                "coalition_final_weights_effectively_changed_vs_round09": (
                    comparison_stats["effectively_changed"]
                ),
                "coalition_round09_masks_exact": comparison_stats[
                    "masks_exact"
                ],
                "coalition_effectiveness_epsilon": comparison_stats[
                    "normalization_epsilon"
                ],
                "coalition_max_scorer_calls_per_rollout": 2,
                "coalition_max_answer_qa_calls_per_rollout": getattr(
                    args,
                    "loao_max_coalition_answer_qa_calls_per_rollout",
                    16,
                ),
            }
        ordered_prefix_stats: Dict[str, Any] = {}
        if ordered_prefix_path_credit:
            if (
                loao_round09_baseline is None
                or loao_ordered_prefix_routing_comparison is None
                or loao_ordered_prefix_activation_evidence is None
            ):
                raise RuntimeError(
                    "ordered-prefix mode lost its exact Round-09 routing baseline"
                )
            path_comparison = loao_ordered_prefix_routing_comparison.to_dict()
            path_evidence = dict(loao_ordered_prefix_activation_evidence)
            ordered_prefix_stats = {
                "ordered_prefix_path_active": True,
                "ordered_prefix_candidate_component_count": int(
                    difference_summary.get(
                        "ordered_prefix_candidate_component_count", 0
                    )
                ),
                "ordered_prefix_scored_component_count": int(
                    difference_summary.get(
                        "ordered_prefix_scored_component_count", 0
                    )
                ),
                "ordered_prefix_fallback_component_count": int(
                    difference_summary.get(
                        "ordered_prefix_fallback_component_count", 0
                    )
                ),
                "ordered_prefix_score_changed_component_count": int(
                    difference_summary.get(
                        "ordered_prefix_score_changed_component_count", 0
                    )
                ),
                "ordered_prefix_score_changed_trajectory_count": int(
                    difference_summary.get(
                        "ordered_prefix_score_changed_trajectory_count", 0
                    )
                ),
                "ordered_prefix_linked_effective_component_count": int(
                    path_evidence["linked_effective_component_count"]
                ),
                "ordered_prefix_linked_effective_trajectory_count": int(
                    path_evidence["linked_effective_trajectory_count"]
                ),
                "ordered_prefix_complete_same_segment_component_count": int(
                    path_evidence["complete_same_segment_component_count"]
                ),
                "ordered_prefix_complete_same_segment_trajectory_count": int(
                    path_evidence["complete_same_segment_trajectory_count"]
                ),
                "ordered_prefix_centered_score_contrast_delta_max": float(
                    path_evidence["centered_score_contrast_delta_max"]
                ),
                "ordered_prefix_scorer_calls": int(
                    difference_summary.get("ordered_prefix_scorer_calls", 0)
                ),
                "ordered_prefix_answer_qa_calls": int(
                    difference_summary.get("ordered_prefix_answer_qa_calls", 0)
                ),
                "ordered_prefix_cache_hits": int(
                    difference_summary.get("ordered_prefix_cache_hits", 0)
                ),
                "ordered_prefix_telescoping_residual_max": float(
                    difference_summary.get(
                        "ordered_prefix_telescoping_residual_max", math.inf
                    )
                ),
                "ordered_prefix_stop_gradient_metadata": bool(
                    difference_summary.get(
                        "ordered_prefix_stop_gradient_metadata", False
                    )
                ),
                "ordered_prefix_scores_finite": True,
                "ordered_prefix_same_rollout_same_segment": bool(
                    path_evidence["same_rollout_same_segment"]
                ),
                "ordered_prefix_activation_evidence": path_evidence["evidence"],
                "ordered_prefix_round09_baseline_conservation_residual_max": (
                    loao_round09_baseline.conservation_residual_max
                ),
                "ordered_prefix_round09_baseline_segment_conservation_residual_max": (
                    loao_round09_baseline.segment_conservation_residual_max
                ),
                "ordered_prefix_round09_baseline_zero_mask_residual_max": (
                    loao_round09_baseline
                    .support_confined_zero_mask_residual_max
                ),
                "ordered_prefix_candidate_zero_mask_residual_max": (
                    loao_final_state_anchored
                    .support_confined_zero_mask_residual_max
                ),
                "ordered_prefix_final_weight_difference_max": path_comparison[
                    "weight_difference_max"
                ],
                "ordered_prefix_final_weight_difference_abs_sum": path_comparison[
                    "weight_difference_abs_sum"
                ],
                "ordered_prefix_changed_action_weight_count": path_comparison[
                    "changed_action_count"
                ],
                "ordered_prefix_changed_weight_trajectory_count": path_comparison[
                    "changed_trajectory_count"
                ],
                "ordered_prefix_final_weights_effectively_changed_vs_round09": (
                    path_comparison["effectively_changed"]
                ),
                "ordered_prefix_round09_masks_exact": path_comparison[
                    "masks_exact"
                ],
                "ordered_prefix_effectiveness_epsilon": path_comparison[
                    "normalization_epsilon"
                ],
                "ordered_prefix_max_scorer_calls_per_rollout": getattr(
                    args,
                    "loao_max_ordered_prefix_scorer_calls_per_rollout",
                    4,
                ),
                "ordered_prefix_max_answer_qa_calls_per_rollout": getattr(
                    args,
                    "loao_max_ordered_prefix_answer_qa_calls_per_rollout",
                    64,
                ),
                "ordered_prefix_max_total_scorer_calls_per_rollout": 8,
                "ordered_prefix_max_total_answer_qa_calls_per_rollout": 80,
            }
        trunk_branch_stats: Dict[str, Any] = {}
        if trunk_branch_credit:
            if (
                loao_round09_baseline is None
                or loao_trunk_branch_routing_comparison is None
            ):
                raise RuntimeError(
                    "trunk/branch mode lost its independent Round-09 baseline"
                )
            trunk_comparison = loao_trunk_branch_routing_comparison.to_dict()
            trunk_branch_stats = {
                "state_transition_additive_trunk_enabled": bool(
                    difference_summary.get(
                        "state_transition_additive_trunk_enabled", False
                    )
                ),
                "state_transition_additive_candidate_rollout_count": int(
                    difference_summary.get(
                        "state_transition_candidate_rollout_count", 0
                    )
                ),
                "state_transition_additive_scored_rollout_count": int(
                    difference_summary.get(
                        "state_transition_scored_rollout_count", 0
                    )
                ),
                "state_transition_additive_row_count": int(
                    difference_summary.get(
                        "state_transition_additive_row_count", 0
                    )
                ),
                "state_transition_scorer_calls": int(
                    difference_summary.get("state_transition_scorer_calls", 0)
                ),
                "state_transition_answer_qa_calls": int(
                    difference_summary.get(
                        "state_transition_answer_qa_calls", 0
                    )
                ),
                "state_transition_stop_gradient_metadata": bool(
                    difference_summary.get(
                        "state_transition_stop_gradient_metadata", False
                    )
                ),
                "state_transition_round09_baseline_conservation_residual_max": (
                    loao_round09_baseline.conservation_residual_max
                ),
                "state_transition_round09_baseline_segment_residual_max": (
                    loao_round09_baseline.segment_conservation_residual_max
                ),
                "state_transition_final_weight_difference_max": (
                    trunk_comparison["weight_difference_max"]
                ),
                "state_transition_final_weight_difference_abs_sum": (
                    trunk_comparison["weight_difference_abs_sum"]
                ),
                "state_transition_changed_action_weight_count": (
                    trunk_comparison["changed_action_count"]
                ),
                "state_transition_changed_weight_trajectory_count": (
                    trunk_comparison["changed_trajectory_count"]
                ),
                "state_transition_final_weights_effectively_changed_vs_round09": (
                    trunk_comparison["effectively_changed"]
                ),
                "state_transition_comparison_masks_exact": trunk_comparison[
                    "masks_exact"
                ],
                "state_transition_effectiveness_epsilon": trunk_comparison[
                    "normalization_epsilon"
                ],
                "state_transition_max_additional_scorer_calls_per_rollout": 1,
                "state_transition_max_additional_answer_qa_calls_per_rollout": 16,
                "state_transition_max_total_scorer_calls_per_rollout": 5,
                "state_transition_max_total_answer_qa_calls_per_rollout": 32,
            }
        credit_summary.update({
            **loao_stats,
            **projection_stats,
            **fallback_stats,
            **anchored_stats,
            **coalition_stats,
            **ordered_prefix_stats,
            **trunk_branch_stats,
            "normalization_scope": (
                (
                    (
                        "per_trajectory_final_session_advantage_partitioned_by_"
                        "scored_action_count_across_operation_triggered_active_"
                        "segments_then_conserved_within_each_segment"
                        if args.credit_assignment
                        == "final_state_anchored_loao_v1_with_density_aware_adaptive_boundaries"
                        else (
                            "per_trajectory_final_session_advantage_partitioned_"
                            "equally_across_operation_triggered_active_segments_"
                            "then_split_50_50_between_the_single_state_transition_"
                            "trunk_and_nonzero_same_sign_round09_branch_support"
                            if args.credit_assignment
                            == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
                            else (
                            "per_trajectory_final_session_advantage_partitioned_"
                            "equally_across_operation_triggered_active_segments_"
                            "after_fixed_order_ordered_prefix_path_scores_then_"
                            "exact_round09_support_confined_routing"
                            if args.credit_assignment
                            == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT
                            else (
                            "per_trajectory_final_session_advantage_partitioned_"
                            "equally_across_operation_triggered_active_segments_"
                            "after_symmetric_provenance_component_joint_vs_"
                            "singleton_nonadditivity_adjustment_then_exact_"
                            "round09_support_confined_routing"
                            if args.credit_assignment
                            == PROVENANCE_COALITION_CREDIT_ASSIGNMENT
                            else (
                            "per_trajectory_final_session_advantage_partitioned_"
                            "equally_across_operation_triggered_active_segments_"
                            "with_per_qa_sign_coherence_reweighting_only_in_the_"
                            "round09_directional_component"
                            if args.credit_assignment
                            == QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT
                            else (
                                "per_trajectory_final_session_advantage_partitioned_"
                                "equally_across_operation_triggered_active_segments_"
                                "with_parameter_free_variance_control_confined_to_"
                                "the_sign_matched_directional_support"
                                if args.credit_assignment
                                == "final_state_anchored_loao_v1_with_support_confined_variance_control"
                                else (
                                    "per_trajectory_final_session_advantage_partitioned_"
                                    "equally_across_operation_triggered_active_segments_"
                                    "with_n_over_n_plus_4_confidence_shrinkage_of_"
                                    "directional_loao_deviations"
                                    if args.credit_assignment
                                    == "final_state_anchored_loao_v1_with_confidence_aware_shrinkage"
                                    else (
                                        "per_trajectory_final_session_advantage_"
                                        "partitioned_equally_across_operation_"
                                        "triggered_active_segments_then_conserved_"
                                        "within_each_segment"
                                    )
                                )
                            )
                            )
                        )
                        )
                        )
                    )
                    if args.credit_assignment in ADAPTIVE_BOUNDARY_LOAO_ASSIGNMENTS
                    else (
                        "per_trajectory_final_session_advantage_conserved_across_"
                        "exact_replay_scored_actions"
                    )
                )
                if loao_final_state_anchored is not None
                else (
                    "local_loao_or_group_centered_trajectory_fallback_per_strict_"
                    "action_across_one_G8_group"
                    if loao_group_fallback is not None
                    else (
                        "all_scored_actions_across_all_chunks_in_one_G8_trajectory_group"
                        if args.granularity == "chunked_session"
                        else "all_scored_actions_in_one_G8_episode_group"
                    )
                )
            ),
            "policy_gradient_denominator": loao_policy_denominator,
            "max_ablations_per_rollout": args.loao_max_ablations_per_rollout,
            "min_scored_actions": args.loao_min_scored_actions,
            "min_scored_fraction": args.loao_min_scored_fraction,
            "zero_var_eps": args.loao_zero_var_eps,
            "advantage_clip": args.loao_adv_clip,
            "unscored_actions_remain_masked": loao_group_fallback is None,
            "session_scalar_advantage_used_for_gradient": (
                loao_group_fallback is not None
                or loao_final_state_anchored is not None
            ),
            "policy_gradient_abs_advantage_mass": sum_pg_abs_advantage_mass,
        })
    elif v3_composition is not None:
        valid_prepared = [row for row in v3_prepared_by_rollout if row.valid_for_credit]
        content_scores = [
            float(value)
            for row in valid_prepared
            for value in row.content_scores
            if value is not None
        ]
        decision_scores = [
            float(value)
            for row in valid_prepared
            for value in row.decision_scores
            if value is not None
        ]
        retention_localized_actions = sum(
            any(
                contribution.qa_channel == "retention"
                and contribution.reward_contribution is not None
                for contribution in attribution.contributions
            )
            for row in valid_prepared
            for attribution in row.content_attributions
        )
        conversation_reward_std = (
            statistics.pstdev(conversation_rewards)
            if conversation_rewards is not None and len(conversation_rewards) > 1
            else 0.0
        )
        causality_warning = None
        if conversation_reward_std > 1e-8 and retention_localized_actions == 0:
            causality_warning = (
                "retention reward varies but no current action has localized "
                "retention clue evidence"
            )
        requested = v3_composition.requested_weights
        effective = v3_composition.effective_weights
        credit_summary.update({
            "weights": {
                "session": requested.session,
                "content": requested.content,
                "conversation": requested.conversation,
                "decision": requested.decision,
            },
            "effective_weights": {
                "session": effective.session,
                "content": effective.content,
                "conversation": effective.conversation,
                "decision": effective.decision,
            },
            "active_channels": list(v3_composition.active_channels),
            "field_projection": args.v3_field_projection,
            "content_normalization": args.v3_content_normalization,
            "prepared_rollouts_valid": len(valid_prepared),
            "prepared_rollouts_invalid": len(v3_prepared_by_rollout) - len(valid_prepared),
            "span_projection_invalid_completions": n_span_projection_invalid,
            "actions": sum(len(row.field_spans) for row in valid_prepared),
            "content_actions_scored": len(content_scores),
            "decision_actions_scored": len(decision_scores),
            "current_scored_qas": sum(row.current_scored_qas for row in valid_prepared),
            "retention_scored_qas": sum(row.retention_scored_qas for row in valid_prepared),
            "retention_localized_actions": retention_localized_actions,
            "conversation_rewards": conversation_rewards,
            "conversation_reward_std": conversation_reward_std,
            "retention_causality_warning": causality_warning,
            "parse_errors": dict(Counter(
                row.parse_error or "unknown"
                for row in v3_prepared_by_rollout
                if not row.valid_for_credit
            )),
        })

    reward_std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
    return {
        "data_name": episode_row["data_name"],
        "episode_index": episode_row["episode_index"],
        "start_turn": episode_row.get("start_turn"),
        "num_turns": episode_row["num_turns"],
        "num_qas": episode_row["num_qas"],
        "rewards": rewards,
        "reward_mean": sum(rewards) / len(rewards),
        "reward_std": reward_std,
        "zero_variance_group": reward_std <= 1e-8,
        "reward_max": max(rewards),
        "reward_min": min(rewards),
        "mean_f1_mean": sum(ro.mean_f1 for ro in rollouts) / len(rollouts),
        "advantage_min": min(advantages),
        "advantage_max": max(advantages),
        "advantage_std": statistics.pstdev(advantages) if len(advantages) > 1 else 0.0,
        "loss": sum_loss,
        "kl_per_token": sum_kl / max(1, counted),
        "pg_per_token": sum_pg / max(1, counted),
        "policy_gradient_abs_advantage_mass": sum_pg_abs_advantage_mass,
        "policy_logprob_per_token": sum_policy_logp / max(1, counted),
        "reference_logprob_per_token": sum_reference_logp / max(1, counted),
        "policy_logprob_dtypes": sorted(policy_logprob_dtypes),
        "reference_logprob_dtypes": sorted(reference_logprob_dtypes),
        "sampled_token_surprisal": -sum_policy_logp / max(1, counted),
        "clip_fraction": None,
        "clip_fraction_reason": "not_applicable_reinforce_k3_without_ppo_clipping",
        "num_pairs": len(pairs),
        "policy_backward_shapes": [
            {
                "pair_index": index,
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "full_sequence_tokens": int(prompt_tokens + completion_tokens),
            }
            for index, (prompt_tokens, completion_tokens) in enumerate(zip(
                pair_prompt_lens, pair_comp_lens
            ))
        ],
        "num_invalid_turns": n_invalid,
        "applied_operation_distribution": dict(op_counter),
        "behavior": behavior_summary,
        "credit_assignment": credit_summary,
        "action_difference_diagnostic": difference_summary,
        "action_difference_diagnostic_rows": difference_rows,
        "temporal_granularity": {
            "mode": args.granularity,
            "chunk_turns": (
                args.session_chunk_turns
                if args.granularity == "chunked_session" else None
            ),
            "decisions_per_trajectory": [len(ro.turns) for ro in rollouts],
            "total_policy_decisions": len(pairs),
            "stateful_across_chunks": args.granularity == "chunked_session",
        },
        "gen_seconds": round(t_gen, 1),
        "score_seconds": round(t_score, 1),
    }


def accumulate_sft_replay(
    model: Any,
    tokenizer: Any,
    rows: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Add a fixed-mass field-normalized SFT gradient to one RL step.

    The caller must first rescale any partial RL accumulation window. Each row
    receives equal mass, so long completions and MIXED rows cannot dominate the
    auxiliary objective merely through token or action count.
    """
    if not rows:
        raise ValueError("SFT replay step received no rows")
    fraction = float(args.sft_replay_fraction)
    if not 0.0 < fraction < 1.0:
        raise ValueError("SFT replay fraction must be strictly between zero and one")

    core = policy_core(model)
    device = next(core.parameters()).device
    model.train()
    core.config.use_cache = False
    losses = []
    base_losses = []
    decision_losses = []
    operation_losses = []
    target_losses = []
    completion_tokens = []
    for row in rows:
        prompt = str(row.get("prompt") or "")
        completion = str(row.get("completion") or "")
        encoded = tokenizer(
            completion, add_special_tokens=False, return_offsets_mapping=True
        )
        offsets = list(encoded.offset_mapping)
        logp = completion_token_logprobs(
            model,
            tokenizer,
            prompt,
            completion,
            device,
            args.max_prompt_length,
            image_paths=[],
        )
        if logp is None:
            raise RuntimeError("SFT replay completion tokenized to zero tokens")
        if len(offsets) != int(logp.numel()):
            raise RuntimeError(
                f"SFT replay offset/logp mismatch: {len(offsets)} != {logp.numel()}"
            )
        groups = decision_field_token_groups_from_offsets(completion, offsets)
        result = field_normalized_sft_loss(
            -logp,
            torch.ones_like(logp, dtype=torch.bool),
            groups,
            decision_aux_fraction=args.sft_replay_decision_aux_fraction,
            target_share=args.sft_replay_target_share,
        )
        (fraction * result.loss / len(rows)).backward()
        losses.append(float(result.loss.detach()))
        base_losses.append(float(result.base_loss.detach()))
        decision_losses.append(float(result.decision_loss.detach()))
        if result.operation_loss is not None:
            operation_losses.append(float(result.operation_loss.detach()))
        if result.target_loss is not None:
            target_losses.append(float(result.target_loss.detach()))
        completion_tokens.append(int(logp.numel()))

    mean = lambda values: statistics.fmean(values) if values else None
    return {
        "enabled": True,
        "rows": len(rows),
        "row_ids": [
            str(row.get("sample_id") or row.get("challenge_id") or "") for row in rows
        ],
        "target_operations": [str(row.get("target_operation") or "") for row in rows],
        "fraction": fraction,
        "unscaled_loss_mean": mean(losses),
        "scaled_loss": fraction * float(mean(losses)),
        "base_loss_mean": mean(base_losses),
        "decision_loss_mean": mean(decision_losses),
        "operation_loss_mean": mean(operation_losses),
        "target_loss_mean": mean(target_losses),
        "completion_tokens": completion_tokens,
    }


# =============================================================================
# 4. Save
# =============================================================================

def save_checkpoint(model, tokenizer, args, tag: str) -> str:
    out = os.path.join(args.output_dir, tag)
    if ddp_enabled() and ddp_rank() != 0:
        return out
    os.makedirs(out, exist_ok=True)
    core = policy_core(model)
    try:
        # Only the trainable policy adapter; the frozen KL "ref" copy is just
        # the unchanged --init_adapter_path and would double every checkpoint.
        core.save_pretrained(out, selected_adapters=["default"])
    except TypeError:
        core.save_pretrained(out)      # older peft: saves all adapters
    tokenizer.save_pretrained(out)
    return out


def parse_checkpoint_milestones(
    raw: Optional[str], *, max_optimizer_steps: Optional[int]
) -> tuple[int, ...]:
    """Parse an explicit, fail-closed checkpoint schedule.

    The terminal optimizer step is listed for provenance, but is written by
    the existing final-checkpoint path rather than duplicated as a periodic
    checkpoint.
    """
    if raw is None:
        return ()
    try:
        milestones = tuple(int(value.strip()) for value in raw.split(","))
    except ValueError as error:
        raise ValueError(
            "checkpoint milestones must be comma-separated integers"
        ) from error
    if (
        not milestones
        or any(step < 1 for step in milestones)
        or tuple(sorted(set(milestones))) != milestones
    ):
        raise ValueError(
            "checkpoint milestones must be positive, unique, and strictly increasing"
        )
    if max_optimizer_steps is None:
        raise ValueError("checkpoint milestones require --max_optimizer_steps")
    if milestones[-1] != max_optimizer_steps:
        raise ValueError(
            "checkpoint milestones must end at --max_optimizer_steps so the final "
            "checkpoint is explicit"
        )
    return milestones


def dynamic_prefix_resume_plan(
    *, max_optimizer_steps: int, prefix_epoch_steps: int,
    optimizer_step_offset: int = 0,
    split_optimizer_steps: Sequence[int] = (),
) -> tuple[tuple[int, int, int], ...]:
    """Return ``(schedule_epoch, batch_start, batch_count)`` resume slices.

    ``optimizer_step_offset`` is cumulative: an interrupted run resumes from
    the next batch in the same deterministic prefix epoch rather than replaying
    already-applied policy updates. Later epochs retain their original seed
    and epoch identity, so a 9 -> 104 continuation with ten steps per prefix
    epoch runs epoch 0 batch 9, epochs 1..9 in full, then epoch 10 batches 0..3.
    """
    if max_optimizer_steps < 1:
        raise ValueError("max_optimizer_steps must be positive")
    if prefix_epoch_steps < 1:
        raise ValueError("prefix_epoch_steps must be positive")
    if not 0 <= optimizer_step_offset < max_optimizer_steps:
        raise ValueError(
            "optimizer_step_offset must be nonnegative and smaller than "
            "max_optimizer_steps"
        )
    split_steps = tuple(sorted(set(int(step) for step in split_optimizer_steps)))
    if any(
        step <= optimizer_step_offset or step >= max_optimizer_steps
        for step in split_steps
    ):
        raise ValueError(
            "split optimizer steps must be strictly between the offset and maximum"
        )
    plan: list[tuple[int, int, int]] = []
    remaining = max_optimizer_steps - optimizer_step_offset
    schedule_epoch = optimizer_step_offset // prefix_epoch_steps
    batch_start = optimizer_step_offset % prefix_epoch_steps
    cumulative_step = optimizer_step_offset
    while remaining:
        batch_count = min(prefix_epoch_steps - batch_start, remaining)
        next_split = next(
            (step for step in split_steps if cumulative_step < step), None
        )
        if next_split is not None:
            batch_count = min(batch_count, next_split - cumulative_step)
        plan.append((schedule_epoch, batch_start, batch_count))
        remaining -= batch_count
        cumulative_step += batch_count
        batch_start += batch_count
        if batch_start == prefix_epoch_steps:
            schedule_epoch += 1
            batch_start = 0
    return tuple(plan)


def parse_prefix_refresh_milestones(
    raw: Optional[str], *, optimizer_step_offset: int,
    max_optimizer_steps: Optional[int],
) -> tuple[int, ...]:
    """Parse sparse full-bank refresh points for long-running prefix reuse."""
    if raw is None:
        return ()
    if max_optimizer_steps is None:
        raise ValueError("prefix refresh milestones require --max_optimizer_steps")
    try:
        milestones = tuple(int(value.strip()) for value in raw.split(","))
    except ValueError as error:
        raise ValueError(
            "prefix refresh milestones must be comma-separated integers"
        ) from error
    if (
        not milestones
        or tuple(sorted(set(milestones))) != milestones
        or milestones[0] != optimizer_step_offset
        or any(step < optimizer_step_offset or step >= max_optimizer_steps
               for step in milestones)
    ):
        raise ValueError(
            "prefix refresh milestones must be unique and increasing, begin at "
            "--optimizer-step-offset, and remain below --max_optimizer_steps"
        )
    return milestones


def should_save_periodic_checkpoint(args: argparse.Namespace, step: int) -> bool:
    """Return whether ``step`` needs a non-terminal checkpoint artifact."""
    if args.epoch_end_checkpoint_only:
        return False
    milestones = tuple(getattr(args, "_checkpoint_milestones", ()))
    if milestones:
        return step in milestones and step != args.max_optimizer_steps
    return step % args.save_steps == 0


def _ddp_zero_backward(model: Any, tokenizer: Any, count: int) -> None:
    """Match active ranks' DDP collectives for a partial final global batch."""
    core = policy_core(model)
    device = next(core.parameters()).device
    ids = tokenizer("distributed padding", return_tensors="pt").input_ids.to(device)
    model.train()
    core.config.use_cache = False
    for _ in range(count):
        try:
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=2)
        except TypeError:
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
        (out.logits.float().sum() * 0.0).backward()


def _merge_prefix_maps(parts: List[Dict[Any, Any]]) -> Dict[Any, Any]:
    merged: Dict[Any, Any] = {}
    for part in parts:
        for key, value in part.items():
            if key in merged:
                raise RuntimeError(f"duplicate distributed prefix key: {key}")
            merged[key] = value
    return merged


def ddp_epoch_batches(
    num_episodes: int, *, world_size: int, seed: int
) -> List[List[int]]:
    """Return a deterministic, exact-cover global episode schedule."""
    if num_episodes < 1:
        raise ValueError("DDP training requires at least one episode")
    if world_size < 1:
        raise ValueError("world_size must be positive")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    order = torch.randperm(num_episodes, generator=generator).tolist()
    return [order[pos: pos + world_size] for pos in range(0, num_episodes, world_size)]


LHE_EXACT80_TARGET_INDICES_SHA256 = (
    "bcc8dd6b0a8e7dd014010f8da246debd7420c63bf9b7233dbe775746f7b65e78"
)
LHE_EXACT80_ORDERED_KEYS_SHA256 = (
    "959df4610326a721b610bfd1a3d81941be39a3ab691f7215c7fa34be4aef8c6b"
)
LHE_EXACT80_SORTED_KEYS_SHA256 = (
    "228c02175cc21a6c3b22f67a780d3c22617dcb6f736557b071115625d5eee8e9"
)


def load_prefix_target_schedule(
    schedule_manifest_path: str,
    *,
    episodes: Sequence[Dict[str, Any]],
    expected_schedule_sha256: str,
    optimizer_steps: int,
) -> Dict[str, Any]:
    """Resolve the exact prefix allowlist from the sealed optimizer schedule."""
    if optimizer_steps is None or optimizer_steps < 1:
        raise ValueError("prefix target schedule requires positive optimizer_steps")
    with open(schedule_manifest_path, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict):
        raise ValueError("prefix target schedule must be a JSON object")
    embedded_sha = document.get("schedule_sha256")
    semantic = dict(document)
    semantic.pop("schedule_sha256", None)
    actual_sha = hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if embedded_sha != expected_schedule_sha256 or actual_sha != embedded_sha:
        raise ValueError("prefix target schedule SHA mismatch")
    if document.get("source_episode_count") != len(episodes):
        raise ValueError("prefix target schedule source episode count mismatch")
    batches = document.get("batches")
    identities = document.get("episode_identities")
    if (
        not isinstance(batches, list)
        or not isinstance(identities, list)
        or len(batches) != optimizer_steps
        or len(identities) != optimizer_steps
        or any(not isinstance(batch, list) or len(batch) != 8 for batch in batches)
        or any(not isinstance(batch, list) or len(batch) != 8 for batch in identities)
    ):
        raise ValueError("prefix target schedule must contain exact optimizer_steps x 8")
    indices = [int(index) for batch in batches for index in batch]
    if len(indices) != optimizer_steps * 8 or len(set(indices)) != len(indices):
        raise ValueError("prefix target schedule indices are not an exact unique allowlist")
    if any(index < 0 or index >= len(episodes) for index in indices):
        raise ValueError("prefix target schedule index is out of range")
    ordered_keys: List[tuple[str, int]] = []
    for step, (batch, identity_batch) in enumerate(zip(batches, identities)):
        for rank, (index, identity) in enumerate(zip(batch, identity_batch)):
            episode = episodes[int(index)]
            expected_identity = {
                "index": int(index),
                "data_name": episode.get("data_name"),
                "episode_index": episode.get("episode_index"),
                "start_turn": episode.get("start_turn"),
            }
            if identity != expected_identity:
                raise ValueError(
                    f"prefix target identity mismatch at step={step + 1} rank={rank}"
                )
            ordered_keys.append((
                str(episode["data_name"]), int(episode["start_turn"])
            ))
    if len(set(ordered_keys)) != len(ordered_keys):
        raise ValueError("prefix target schedule maps to duplicate prefix keys")
    index_sha = hashlib.sha256(
        json.dumps(indices, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    ordered_key_sha = hashlib.sha256(
        json.dumps(
            ordered_keys, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    sorted_key_sha = hashlib.sha256(
        json.dumps(
            sorted(ordered_keys), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    if optimizer_steps == 10 and expected_schedule_sha256 == (
        "f04965840a4e4c6c6867c43799958c5695fb32b7031d826bdc955443a19641cd"
    ):
        expected = (
            LHE_EXACT80_TARGET_INDICES_SHA256,
            LHE_EXACT80_ORDERED_KEYS_SHA256,
            LHE_EXACT80_SORTED_KEYS_SHA256,
        )
        if (index_sha, ordered_key_sha, sorted_key_sha) != expected:
            raise ValueError("sealed exact-80 prefix target hashes mismatch")
    return {
        "schedule_sha256": embedded_sha,
        "target_indices": indices,
        "ordered_keys": ordered_keys,
        "target_indices_sha256": index_sha,
        "ordered_keys_sha256": ordered_key_sha,
        "sorted_keys_sha256": sorted_key_sha,
    }


def summarize_loao_activation(
    rows: List[Dict[str, Any]],
    *,
    min_active_group_fraction: float,
    min_scored_action_fraction: float,
    min_credit_pairs: int,
    min_pg_abs_mass: float,
    max_token_mass_residual: float,
    reference_reward_mean: Optional[float] = None,
    reference_reward_tolerance: float = 0.0,
    reference_kl_per_token: Optional[float] = None,
    reference_kl_tolerance: float = 0.0,
) -> Dict[str, Any]:
    """Aggregate the fail-closed trace-native LOAO launch contract."""
    groups = len(rows)
    credit_rows = [row.get("credit_assignment", {}) for row in rows]
    active_groups = sum(bool(credit.get("active")) for credit in credit_rows)
    scored_actions = sum(int(credit.get("scored_action_count", 0)) for credit in credit_rows)
    total_actions = sum(int(credit.get("total_action_count", 0)) for credit in credit_rows)
    routed_actions = sum(
        int(credit.get("routed_action_count", credit.get("scored_action_count", 0)))
        for credit in credit_rows
    )
    has_group_fallback = any("routed_action_count" in credit for credit in credit_rows)
    fallback_actions = sum(
        int(credit.get("fallback_action_count", 0)) for credit in credit_rows
    )
    credit_pairs = sum(
        int(row.get("action_difference_diagnostic", {}).get("paired_rows", 0))
        for row in rows
    )
    trace_admitted = sum(
        int(row.get("action_difference_diagnostic", {}).get(
            "trace_admitted_rollouts", 0
        ))
        for row in rows
    )
    full_replay_matched = sum(
        int(row.get("action_difference_diagnostic", {}).get(
            "full_replay_matched_rollouts", 0
        ))
        for row in rows
    )
    online_final_matched = sum(
        int(row.get("action_difference_diagnostic", {}).get(
            "online_final_matched_rollouts", 0
        ))
        for row in rows
    )
    trace_processing_failed = sum(
        int(row.get("action_difference_diagnostic", {}).get(
            "trace_processing_failed_rollouts", 0
        ))
        for row in rows
    )
    pg_abs_mass = sum(
        float(row.get("policy_gradient_abs_advantage_mass", 0.0)) for row in rows
    )
    residual = max(
        (float(credit.get("token_mass_residual_max", math.inf)) for credit in credit_rows),
        default=math.inf,
    )
    active_fraction = active_groups / max(1, groups)
    scored_fraction = scored_actions / max(1, total_actions)
    routed_fraction = routed_actions / max(1, total_actions)
    reward_mean = (
        statistics.fmean(float(row["reward_mean"]) for row in rows)
        if rows else math.nan
    )
    kl_per_token = (
        statistics.fmean(float(row["kl_per_token"]) for row in rows)
        if rows else math.nan
    )
    gradient_norms = [float(row.get("grad_norm", math.nan)) for row in rows]
    support_confined_active = any(
        bool(credit.get("support_confined_variance_control_active"))
        for credit in credit_rows
    )
    support_confined_evaluated_segments = sum(
        int(credit.get("support_confined_evaluated_segment_count", 0))
        for credit in credit_rows
    )
    support_confined_eligible_segments = sum(
        int(credit.get("support_confined_eligible_segment_count", 0))
        for credit in credit_rows
    )
    support_confined_effective_segments = sum(
        int(credit.get("support_confined_effective_segment_count", 0))
        for credit in credit_rows
    )
    support_confined_effective_trajectories = sum(
        int(credit.get("support_confined_effective_trajectory_count", 0))
        for credit in credit_rows
    )
    support_confined_zero_mask_residual = max(
        (
            float(credit.get("support_confined_zero_mask_residual_max", 0.0))
            for credit in credit_rows
        ),
        default=0.0,
    )
    qa_sign_coherence_mode_rows = [
        credit for credit in credit_rows
        if credit.get("mode") == QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT
    ]
    qa_sign_coherence_active = bool(qa_sign_coherence_mode_rows) or any(
        bool(credit.get("qa_sign_coherence_active"))
        for credit in credit_rows
    )
    qa_sign_coherence_evaluated_segments = sum(
        int(credit.get("qa_sign_coherence_evaluated_segment_count", 0))
        for credit in credit_rows
    )
    qa_sign_coherence_eligible_segments = sum(
        int(credit.get("qa_sign_coherence_eligible_segment_count", 0))
        for credit in credit_rows
    )
    qa_sign_coherence_effective_segments = sum(
        int(credit.get("qa_sign_coherence_effective_segment_count", 0))
        for credit in credit_rows
    )
    qa_sign_coherence_effective_trajectories = sum(
        int(credit.get("qa_sign_coherence_effective_trajectory_count", 0))
        for credit in credit_rows
    )
    qa_sign_coherence_actions = sum(
        int(credit.get("qa_sign_coherence_action_count", 0))
        for credit in credit_rows
    )
    qa_sign_coherence_non_unity_actions = sum(
        int(credit.get("qa_sign_coherence_non_unity_action_count", 0))
        for credit in credit_rows
    )
    qa_sign_coherence_non_unity_segments = sum(
        int(credit.get("qa_sign_coherence_non_unity_segment_count", 0))
        for credit in credit_rows
    )
    qa_sign_coherence_zero_mask_residual = max(
        (
            float(credit.get("qa_sign_coherence_zero_mask_residual_max", 0.0))
            for credit in credit_rows
        ),
        default=0.0,
    )
    qa_sign_coherence_histogram: Counter = Counter()
    for credit in credit_rows:
        qa_sign_coherence_histogram.update(
            dict(credit.get("qa_sign_coherence_histogram") or {})
        )
    state_transition_mode_rows = [
        credit for credit in credit_rows
        if credit.get("mode") == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
    ]
    state_transition_active = bool(state_transition_mode_rows)
    state_transition_scored_trunks = sum(
        int(credit.get("state_transition_scored_trunk_count", 0))
        for credit in state_transition_mode_rows
    )
    state_transition_eligible_segments = sum(
        int(credit.get("state_transition_eligible_segment_count", 0))
        for credit in state_transition_mode_rows
    )
    state_transition_effective_segments = sum(
        int(credit.get("state_transition_effective_segment_count", 0))
        for credit in state_transition_mode_rows
    )
    state_transition_effective_trajectories = sum(
        int(credit.get("state_transition_effective_trajectory_count", 0))
        for credit in state_transition_mode_rows
    )
    state_transition_final_weight_difference_max = max(
        (
            float(credit.get(
                "state_transition_final_weight_difference_max", 0.0,
            ))
            for credit in state_transition_mode_rows
        ),
        default=0.0,
    )
    state_transition_effectiveness_epsilon = max(
        (
            float(credit.get("state_transition_effectiveness_epsilon", 1e-6))
            for credit in state_transition_mode_rows
        ),
        default=1e-6,
    )
    state_transition_hard_zero_residual = max(
        (
            float(credit.get(
                "state_transition_hard_zero_residual_max", math.inf,
            ))
            for credit in state_transition_mode_rows
        ),
        default=math.inf,
    )
    state_transition_segment_conservation_residual = max(
        (
            float(credit.get(
                "state_transition_segment_conservation_residual_max", math.inf,
            ))
            for credit in state_transition_mode_rows
        ),
        default=math.inf,
    )
    state_transition_round09_conservation_residual = max(
        (
            float(credit.get(
                "state_transition_round09_baseline_conservation_residual_max",
                math.inf,
            ))
            for credit in state_transition_mode_rows
        ),
        default=math.inf,
    )
    state_transition_round09_segment_residual = max(
        (
            float(credit.get(
                "state_transition_round09_baseline_segment_residual_max",
                math.inf,
            ))
            for credit in state_transition_mode_rows
        ),
        default=math.inf,
    )
    state_transition_budget_rows = [
        row.get("action_difference_diagnostic", {}) for row in rows
        if row.get("credit_assignment", {}).get("mode")
        == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
    ]
    state_transition_budget_rollouts = sum(
        int(row.get("rollouts", 0)) for row in state_transition_budget_rows
    )
    state_transition_scorer_calls = sum(
        int(row.get("state_transition_scorer_calls", 0))
        for row in state_transition_budget_rows
    )
    state_transition_answer_qa_calls = sum(
        int(row.get("state_transition_answer_qa_calls", 0))
        for row in state_transition_budget_rows
    )
    state_transition_total_scorer_calls = sum(
        int(row.get("total_scorer_calls", 0))
        for row in state_transition_budget_rows
    )
    state_transition_total_answer_qa_calls = sum(
        int(row.get("total_answer_qa_calls", 0))
        for row in state_transition_budget_rows
    )
    coalition_mode_rows = [
        credit for credit in credit_rows
        if credit.get("mode") == PROVENANCE_COALITION_CREDIT_ASSIGNMENT
    ]
    coalition_active = bool(coalition_mode_rows) or any(
        bool(credit.get("provenance_coalition_interaction_active"))
        for credit in credit_rows
    )
    coalition_effective_components = sum(
        int(credit.get("coalition_effective_component_count", 0))
        for credit in credit_rows
    )
    coalition_effective_trajectories = sum(
        int(credit.get("coalition_effective_trajectory_count", 0))
        for credit in credit_rows
    )
    coalition_changed_actions = sum(
        int(credit.get("coalition_changed_action_weight_count", 0))
        for credit in credit_rows
    )
    coalition_changed_trajectories = sum(
        int(credit.get("coalition_changed_weight_trajectory_count", 0))
        for credit in credit_rows
    )
    coalition_final_weight_difference_max = max(
        (
            float(credit.get("coalition_final_weight_difference_max", 0.0))
            for credit in credit_rows
        ),
        default=0.0,
    )
    coalition_effectiveness_epsilon = max(
        (
            float(credit.get("coalition_effectiveness_epsilon", 1e-6))
            for credit in coalition_mode_rows
        ),
        default=1e-6,
    )
    coalition_score_conservation_residual = max(
        (
            float(credit.get(
                "coalition_score_conservation_residual_max", math.inf,
            ))
            for credit in coalition_mode_rows
        ),
        default=math.inf,
    )
    coalition_candidate_conservation_residual = max(
        (
            float(credit.get("conservation_residual_max", math.inf))
            for credit in coalition_mode_rows
        ),
        default=math.inf,
    )
    coalition_candidate_segment_residual = max(
        (
            float(credit.get(
                "segment_conservation_residual_max", math.inf,
            ))
            for credit in coalition_mode_rows
        ),
        default=math.inf,
    )
    coalition_round09_conservation_residual = max(
        (
            float(credit.get(
                "coalition_round09_baseline_conservation_residual_max",
                math.inf,
            ))
            for credit in coalition_mode_rows
        ),
        default=math.inf,
    )
    coalition_round09_segment_residual = max(
        (
            float(credit.get(
                "coalition_round09_baseline_segment_conservation_residual_max",
                math.inf,
            ))
            for credit in coalition_mode_rows
        ),
        default=math.inf,
    )
    coalition_round09_zero_mask_residual = max(
        (
            float(credit.get(
                "coalition_round09_baseline_zero_mask_residual_max",
                math.inf,
            ))
            for credit in coalition_mode_rows
        ),
        default=math.inf,
    )
    coalition_budget_rows = [
        row.get("action_difference_diagnostic", {}) for row in rows
        if row.get("credit_assignment", {}).get("mode")
        == PROVENANCE_COALITION_CREDIT_ASSIGNMENT
    ]
    coalition_scorer_calls = sum(
        int(row.get("coalition_scorer_calls", 0))
        for row in coalition_budget_rows
    )
    coalition_answer_qa_calls = sum(
        int(row.get("coalition_answer_qa_calls", 0))
        for row in coalition_budget_rows
    )
    coalition_budget_rollouts = sum(
        int(row.get("rollouts", 0)) for row in coalition_budget_rows
    )
    ordered_prefix_mode_rows = [
        credit for credit in credit_rows
        if credit.get("mode") == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT
    ]
    ordered_prefix_active = bool(ordered_prefix_mode_rows) or any(
        bool(credit.get("ordered_prefix_path_active")) for credit in credit_rows
    )
    ordered_prefix_complete_components = sum(
        int(credit.get(
            "ordered_prefix_complete_same_segment_component_count", 0,
        ))
        for credit in ordered_prefix_mode_rows
    )
    ordered_prefix_complete_trajectories = sum(
        int(credit.get(
            "ordered_prefix_complete_same_segment_trajectory_count", 0,
        ))
        for credit in ordered_prefix_mode_rows
    )
    ordered_prefix_linked_components = sum(
        int(credit.get(
            "ordered_prefix_linked_effective_component_count", 0,
        ))
        for credit in ordered_prefix_mode_rows
    )
    ordered_prefix_linked_trajectories = sum(
        int(credit.get(
            "ordered_prefix_linked_effective_trajectory_count", 0,
        ))
        for credit in ordered_prefix_mode_rows
    )
    ordered_prefix_centered_contrast_max = max(
        (
            float(credit.get(
                "ordered_prefix_centered_score_contrast_delta_max", 0.0,
            ))
            for credit in ordered_prefix_mode_rows
        ),
        default=0.0,
    )
    ordered_prefix_final_weight_difference_max = max(
        (
            float(credit.get(
                "ordered_prefix_final_weight_difference_max", 0.0,
            ))
            for credit in ordered_prefix_mode_rows
        ),
        default=0.0,
    )
    ordered_prefix_changed_actions = sum(
        int(credit.get("ordered_prefix_changed_action_weight_count", 0))
        for credit in ordered_prefix_mode_rows
    )
    ordered_prefix_changed_trajectories = sum(
        int(credit.get("ordered_prefix_changed_weight_trajectory_count", 0))
        for credit in ordered_prefix_mode_rows
    )
    ordered_prefix_epsilon = max(
        (
            float(credit.get("ordered_prefix_effectiveness_epsilon", 1e-6))
            for credit in ordered_prefix_mode_rows
        ),
        default=1e-6,
    )
    ordered_prefix_telescoping_residual = max(
        (
            float(credit.get(
                "ordered_prefix_telescoping_residual_max", math.inf,
            ))
            for credit in ordered_prefix_mode_rows
        ),
        default=math.inf,
    )
    ordered_prefix_candidate_conservation_residual = max(
        (
            float(credit.get("conservation_residual_max", math.inf))
            for credit in ordered_prefix_mode_rows
        ),
        default=math.inf,
    )
    ordered_prefix_candidate_segment_residual = max(
        (
            float(credit.get("segment_conservation_residual_max", math.inf))
            for credit in ordered_prefix_mode_rows
        ),
        default=math.inf,
    )
    ordered_prefix_baseline_conservation_residual = max(
        (
            float(credit.get(
                "ordered_prefix_round09_baseline_conservation_residual_max",
                math.inf,
            ))
            for credit in ordered_prefix_mode_rows
        ),
        default=math.inf,
    )
    ordered_prefix_baseline_segment_residual = max(
        (
            float(credit.get(
                "ordered_prefix_round09_baseline_segment_conservation_residual_max",
                math.inf,
            ))
            for credit in ordered_prefix_mode_rows
        ),
        default=math.inf,
    )
    ordered_prefix_candidate_zero_residual = max(
        (
            float(credit.get(
                "ordered_prefix_candidate_zero_mask_residual_max", math.inf,
            ))
            for credit in ordered_prefix_mode_rows
        ),
        default=math.inf,
    )
    ordered_prefix_baseline_zero_residual = max(
        (
            float(credit.get(
                "ordered_prefix_round09_baseline_zero_mask_residual_max",
                math.inf,
            ))
            for credit in ordered_prefix_mode_rows
        ),
        default=math.inf,
    )
    ordered_prefix_budget_rows = [
        row.get("action_difference_diagnostic", {}) for row in rows
        if row.get("credit_assignment", {}).get("mode")
        == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT
    ]
    ordered_prefix_scorer_calls = sum(
        int(row.get("ordered_prefix_scorer_calls", 0))
        for row in ordered_prefix_budget_rows
    )
    ordered_prefix_answer_qa_calls = sum(
        int(row.get("ordered_prefix_answer_qa_calls", 0))
        for row in ordered_prefix_budget_rows
    )
    ordered_prefix_total_scorer_calls = sum(
        int(row.get("total_scorer_calls", 0))
        for row in ordered_prefix_budget_rows
    )
    ordered_prefix_total_answer_qa_calls = sum(
        int(row.get("total_answer_qa_calls", 0))
        for row in ordered_prefix_budget_rows
    )
    ordered_prefix_budget_rollouts = sum(
        int(row.get("rollouts", 0)) for row in ordered_prefix_budget_rows
    )
    checks = {
        "has_groups": groups > 0,
        "active_group_fraction": active_fraction >= min_active_group_fraction,
        "scored_action_fraction": scored_fraction >= min_scored_action_fraction,
        "credit_pairs": credit_pairs >= min_credit_pairs,
        "policy_gradient_abs_advantage_mass": pg_abs_mass > min_pg_abs_mass,
        "token_mass_conservation": residual <= max_token_mass_residual,
        "all_admitted_traces_reconstructed": (
            trace_admitted == full_replay_matched == online_final_matched
        ),
        "trace_processing_failures": trace_processing_failed == 0,
        "finite_gradient_norms": (
            bool(gradient_norms) and all(math.isfinite(value) for value in gradient_norms)
        ),
    }
    if has_group_fallback:
        checks["routed_action_fraction"] = (
            routed_fraction >= min_scored_action_fraction
        )
    if support_confined_active:
        checks.update({
            "support_confined_segments_evaluated": (
                support_confined_evaluated_segments > 0
            ),
            "support_confined_estimator_activated": (
                support_confined_effective_segments > 0
                and support_confined_effective_trajectories > 0
            ),
            "support_confined_hard_zero_mask": (
                support_confined_zero_mask_residual == 0.0
            ),
        })
    if qa_sign_coherence_active:
        checks.update({
            "qa_sign_coherence_router_active": (
                (
                    all(bool(credit.get("qa_sign_coherence_active"))
                        for credit in qa_sign_coherence_mode_rows)
                    if qa_sign_coherence_mode_rows else True
                )
            ),
            "qa_sign_coherence_segments_evaluated": (
                qa_sign_coherence_evaluated_segments > 0
            ),
            # These counters compare the R10 output to exact R9 output. They
            # intentionally do not reuse R9-vs-R6 support-control activation.
            "qa_sign_coherence_estimator_activated": (
                qa_sign_coherence_effective_segments > 0
                and qa_sign_coherence_effective_trajectories > 0
            ),
            "qa_sign_coherence_hard_zero_mask": (
                qa_sign_coherence_zero_mask_residual == 0.0
            ),
            "qa_sign_coherence_stop_gradient_metadata": all(
                bool(credit.get("qa_sign_coherence_stop_gradient_metadata"))
                for credit in (
                    qa_sign_coherence_mode_rows or [
                        row for row in credit_rows
                        if row.get("qa_sign_coherence_active")
                    ]
                )
            ),
        })
    if state_transition_active:
        state_transition_exact_identity = (
            state_transition_effective_segments == 0
            and state_transition_effective_trajectories == 0
            and state_transition_final_weight_difference_max == 0.0
        )
        state_transition_effective_or_identity = (
            state_transition_exact_identity
            or (
                state_transition_effective_segments > 0
                and state_transition_effective_trajectories > 0
                and state_transition_final_weight_difference_max
                > state_transition_effectiveness_epsilon
            )
        )
        checks.update({
            "state_transition_router_active": all(
                credit.get("state_transition_trunk_branch_active") is True
                for credit in state_transition_mode_rows
            ),
            "state_transition_effective_or_exact_identity": (
                state_transition_effective_or_identity
            ),
            "state_transition_round09_masks_exact": all(
                credit.get("state_transition_round09_masks_exact") is True
                for credit in state_transition_mode_rows
            ),
            "state_transition_comparison_masks_exact": all(
                credit.get("state_transition_comparison_masks_exact") is True
                for credit in state_transition_mode_rows
            ),
            "state_transition_stop_gradient_metadata": all(
                credit.get("state_transition_stop_gradient_metadata") is True
                for credit in state_transition_mode_rows
            ),
            "state_transition_off_support_exact_zero": (
                state_transition_hard_zero_residual == 0.0
            ),
            "state_transition_candidate_mass_conservation": (
                state_transition_segment_conservation_residual <= 1e-4
            ),
            "state_transition_round09_mass_conservation": (
                state_transition_round09_conservation_residual <= 1e-4
                and state_transition_round09_segment_residual <= 1e-4
            ),
            "state_transition_complete_budget_compliance": (
                state_transition_scorer_calls >= 0
                and state_transition_scorer_calls
                <= state_transition_budget_rollouts
                and state_transition_answer_qa_calls >= 0
                and state_transition_answer_qa_calls
                <= 16 * state_transition_budget_rollouts
                and state_transition_total_scorer_calls
                <= 5 * state_transition_budget_rollouts
                and state_transition_total_answer_qa_calls
                <= 32 * state_transition_budget_rollouts
                and all(
                    int(row.get(
                        "max_state_transition_scorer_calls_per_rollout", 0,
                    )) == 1
                    and int(row.get(
                        "max_state_transition_answer_qa_calls_per_rollout", 0,
                    )) == 16
                    for row in state_transition_budget_rows
                )
            ),
            "state_transition_global_collective_decision": groups > 0,
        })
    if coalition_active:
        checks.update({
            "coalition_router_active": (
                bool(coalition_mode_rows)
                and all(
                    bool(credit.get(
                        "provenance_coalition_interaction_active"
                    ))
                    for credit in coalition_mode_rows
                )
            ),
            "coalition_effective_component_and_trajectory": (
                coalition_effective_components > 0
                and coalition_effective_trajectories > 0
            ),
            # This compares the final routed action weights, not merely the
            # adjusted singleton score vector, against an independently routed
            # exact Round-09 baseline.
            "coalition_final_routed_weight_changed_vs_round09": (
                coalition_final_weight_difference_max
                > coalition_effectiveness_epsilon
                and coalition_changed_actions > 0
                and coalition_changed_trajectories > 0
            ),
            "coalition_round09_masks_exact": all(
                credit.get("coalition_round09_masks_exact") is True
                for credit in coalition_mode_rows
            ),
            "coalition_round09_off_support_exact_zero": (
                coalition_round09_zero_mask_residual == 0.0
            ),
            "coalition_stop_gradient_metadata": all(
                credit.get("coalition_stop_gradient_metadata") is True
                for credit in coalition_mode_rows
            ),
            "coalition_component_score_conservation": (
                coalition_score_conservation_residual <= 1e-12
            ),
            "coalition_candidate_mass_conservation": (
                coalition_candidate_conservation_residual <= 1e-4
                and coalition_candidate_segment_residual <= 1e-4
            ),
            "coalition_round09_mass_conservation": (
                coalition_round09_conservation_residual <= 1e-4
                and coalition_round09_segment_residual <= 1e-4
            ),
            "coalition_scorer_call_budget": (
                coalition_scorer_calls >= 0
                and coalition_scorer_calls <= 2 * coalition_budget_rollouts
                and all(
                    0 <= int(row.get(
                        "coalition_candidate_component_count", 0,
                    )) <= 2 * int(row.get("rollouts", 0))
                    for row in coalition_budget_rows
                )
            ),
            "coalition_answer_qa_budget": all(
                0 <= int(row.get("coalition_answer_qa_calls", 0))
                <= int(row.get(
                    "max_coalition_answer_qa_calls_per_rollout", 0,
                )) * int(row.get("rollouts", 0))
                for row in coalition_budget_rows
            ),
        })
    if ordered_prefix_active:
        checks.update({
            "ordered_prefix_router_active": (
                bool(ordered_prefix_mode_rows)
                and all(
                    credit.get("ordered_prefix_path_active") is True
                    for credit in ordered_prefix_mode_rows
                )
            ),
            "ordered_prefix_complete_same_segment_component": (
                ordered_prefix_complete_components > 0
                and ordered_prefix_complete_trajectories > 0
            ),
            "ordered_prefix_centered_contrast_changed": (
                ordered_prefix_centered_contrast_max > ordered_prefix_epsilon
            ),
            "ordered_prefix_final_routed_weight_changed_vs_round09": (
                ordered_prefix_final_weight_difference_max
                > ordered_prefix_epsilon
                and ordered_prefix_changed_actions > 0
                and ordered_prefix_changed_trajectories > 0
            ),
            "ordered_prefix_same_rollout_same_segment_linked_activation": (
                ordered_prefix_linked_components > 0
                and ordered_prefix_linked_trajectories > 0
            ),
            "ordered_prefix_linked_evidence_scope": all(
                credit.get("ordered_prefix_same_rollout_same_segment") is True
                for credit in ordered_prefix_mode_rows
            ),
            "ordered_prefix_round09_masks_exact": all(
                credit.get("ordered_prefix_round09_masks_exact") is True
                for credit in ordered_prefix_mode_rows
            ),
            "ordered_prefix_candidate_off_support_exact_zero": (
                ordered_prefix_candidate_zero_residual == 0.0
            ),
            "ordered_prefix_round09_off_support_exact_zero": (
                ordered_prefix_baseline_zero_residual == 0.0
            ),
            "ordered_prefix_stop_gradient_metadata": all(
                credit.get("ordered_prefix_stop_gradient_metadata") is True
                for credit in ordered_prefix_mode_rows
            ),
            "ordered_prefix_scores_finite": all(
                credit.get("ordered_prefix_scores_finite") is True
                for credit in ordered_prefix_mode_rows
            ),
            "ordered_prefix_telescoping_conservation": (
                ordered_prefix_telescoping_residual <= 1e-12
            ),
            "ordered_prefix_candidate_mass_conservation": (
                ordered_prefix_candidate_conservation_residual <= 1e-4
                and ordered_prefix_candidate_segment_residual <= 1e-4
            ),
            "ordered_prefix_round09_mass_conservation": (
                ordered_prefix_baseline_conservation_residual <= 1e-4
                and ordered_prefix_baseline_segment_residual <= 1e-4
            ),
            "ordered_prefix_complete_budget_compliance": (
                ordered_prefix_scorer_calls >= 0
                and ordered_prefix_scorer_calls
                <= 4 * ordered_prefix_budget_rollouts
                and ordered_prefix_answer_qa_calls >= 0
                and ordered_prefix_answer_qa_calls
                <= 64 * ordered_prefix_budget_rollouts
                and ordered_prefix_total_scorer_calls
                <= 8 * ordered_prefix_budget_rollouts
                and ordered_prefix_total_answer_qa_calls
                <= 80 * ordered_prefix_budget_rollouts
                and all(
                    int(row.get(
                        "max_ordered_prefix_scorer_calls_per_rollout", 0,
                    )) == 4
                    and int(row.get(
                        "max_ordered_prefix_answer_qa_calls_per_rollout", 0,
                    )) == 64
                    for row in ordered_prefix_budget_rows
                )
            ),
            "ordered_prefix_global_collective_decision": groups > 0,
        })
    if reference_reward_mean is not None:
        checks["step1_reward_unchanged"] = (
            abs(reward_mean - reference_reward_mean) <= reference_reward_tolerance
        )
    if reference_kl_per_token is not None:
        checks["step1_kl_unchanged"] = (
            abs(kl_per_token - reference_kl_per_token) <= reference_kl_tolerance
        )
    return {
        "schema_version": "trace-native-loao-activation-v1",
        "passed": all(checks.values()),
        "checks": checks,
        "groups": groups,
        "active_groups": active_groups,
        "active_group_fraction": active_fraction,
        "scored_actions": scored_actions,
        "total_actions": total_actions,
        "scored_action_fraction": scored_fraction,
        **({
            "routed_actions": routed_actions,
            "routed_action_fraction": routed_fraction,
            "fallback_actions": fallback_actions,
        } if has_group_fallback else {}),
        "credit_pairs": credit_pairs,
        "trace_admitted_rollouts": trace_admitted,
        "full_replay_matched_rollouts": full_replay_matched,
        "online_final_matched_rollouts": online_final_matched,
        "trace_processing_failed_rollouts": trace_processing_failed,
        "gradient_norms": gradient_norms,
        "policy_gradient_abs_advantage_mass": pg_abs_mass,
        "token_mass_residual_max": residual,
        "reward_mean_across_groups": reward_mean,
        "kl_per_token_across_groups": kl_per_token,
        "support_confined_variance_control": ({
            "active": True,
            "evaluated_segments": support_confined_evaluated_segments,
            "eligible_segments": support_confined_eligible_segments,
            "effective_segments": support_confined_effective_segments,
            "effective_trajectories": support_confined_effective_trajectories,
            "zero_mask_residual_max": support_confined_zero_mask_residual,
        } if support_confined_active else None),
        "qa_sign_coherence": ({
            "active": True,
            "evaluated_segments": qa_sign_coherence_evaluated_segments,
            "eligible_segments": qa_sign_coherence_eligible_segments,
            "effective_segments_vs_round09": (
                qa_sign_coherence_effective_segments
            ),
            "effective_trajectories_vs_round09": (
                qa_sign_coherence_effective_trajectories
            ),
            "actions": qa_sign_coherence_actions,
            "non_unity_actions": qa_sign_coherence_non_unity_actions,
            "non_unity_segments": qa_sign_coherence_non_unity_segments,
            "non_unity_segment_fraction": (
                qa_sign_coherence_non_unity_segments
                / max(1, qa_sign_coherence_evaluated_segments)
            ),
            "histogram": dict(qa_sign_coherence_histogram),
            "zero_mask_residual_max": qa_sign_coherence_zero_mask_residual,
        } if qa_sign_coherence_active else None),
        "state_transition_trunk_branch": ({
            "active": True,
            "global_collective_decision": True,
            "scored_trunks": state_transition_scored_trunks,
            "eligible_segments": state_transition_eligible_segments,
            "effective_segments": state_transition_effective_segments,
            "effective_trajectories": state_transition_effective_trajectories,
            "final_weight_difference_max": (
                state_transition_final_weight_difference_max
            ),
            "effectiveness_epsilon": state_transition_effectiveness_epsilon,
            "identity_step": state_transition_exact_identity,
            "hard_zero_residual_max": state_transition_hard_zero_residual,
            "segment_conservation_residual_max": (
                state_transition_segment_conservation_residual
            ),
            "round09_conservation_residual_max": (
                state_transition_round09_conservation_residual
            ),
            "round09_segment_residual_max": (
                state_transition_round09_segment_residual
            ),
            "state_transition_scorer_calls": state_transition_scorer_calls,
            "state_transition_answer_qa_calls": (
                state_transition_answer_qa_calls
            ),
            "total_scorer_calls": state_transition_total_scorer_calls,
            "total_answer_qa_calls": state_transition_total_answer_qa_calls,
            "budget_rollouts": state_transition_budget_rollouts,
        } if state_transition_active else None),
        "provenance_coalition_interaction": ({
            "active": True,
            "effective_components": coalition_effective_components,
            "effective_component_trajectories": (
                coalition_effective_trajectories
            ),
            "changed_action_weights_vs_round09": coalition_changed_actions,
            "changed_weight_trajectories_vs_round09": (
                coalition_changed_trajectories
            ),
            "final_weight_difference_max": (
                coalition_final_weight_difference_max
            ),
            "effectiveness_epsilon": coalition_effectiveness_epsilon,
            "component_score_conservation_residual_max": (
                coalition_score_conservation_residual
            ),
            "candidate_conservation_residual_max": (
                coalition_candidate_conservation_residual
            ),
            "candidate_segment_conservation_residual_max": (
                coalition_candidate_segment_residual
            ),
            "round09_conservation_residual_max": (
                coalition_round09_conservation_residual
            ),
            "round09_segment_conservation_residual_max": (
                coalition_round09_segment_residual
            ),
            "round09_zero_mask_residual_max": (
                coalition_round09_zero_mask_residual
            ),
            "scorer_calls": coalition_scorer_calls,
            "answer_qa_calls": coalition_answer_qa_calls,
            "budget_rollouts": coalition_budget_rollouts,
        } if coalition_active else None),
        "ordered_prefix_path": ({
            "active": True,
            "complete_same_segment_components": (
                ordered_prefix_complete_components
            ),
            "complete_same_segment_trajectories": (
                ordered_prefix_complete_trajectories
            ),
            "linked_effective_components": ordered_prefix_linked_components,
            "linked_effective_trajectories": ordered_prefix_linked_trajectories,
            "centered_score_contrast_delta_max": (
                ordered_prefix_centered_contrast_max
            ),
            "changed_action_weights_vs_round09": ordered_prefix_changed_actions,
            "changed_weight_trajectories_vs_round09": (
                ordered_prefix_changed_trajectories
            ),
            "final_weight_difference_max": (
                ordered_prefix_final_weight_difference_max
            ),
            "effectiveness_epsilon": ordered_prefix_epsilon,
            "telescoping_residual_max": ordered_prefix_telescoping_residual,
            "candidate_conservation_residual_max": (
                ordered_prefix_candidate_conservation_residual
            ),
            "candidate_segment_conservation_residual_max": (
                ordered_prefix_candidate_segment_residual
            ),
            "round09_conservation_residual_max": (
                ordered_prefix_baseline_conservation_residual
            ),
            "round09_segment_conservation_residual_max": (
                ordered_prefix_baseline_segment_residual
            ),
            "candidate_zero_mask_residual_max": (
                ordered_prefix_candidate_zero_residual
            ),
            "round09_zero_mask_residual_max": (
                ordered_prefix_baseline_zero_residual
            ),
            "scorer_calls": ordered_prefix_scorer_calls,
            "answer_qa_calls": ordered_prefix_answer_qa_calls,
            "total_scorer_calls": ordered_prefix_total_scorer_calls,
            "total_answer_qa_calls": ordered_prefix_total_answer_qa_calls,
            "budget_rollouts": ordered_prefix_budget_rollouts,
            "global_collective_decision": True,
        } if ordered_prefix_active else None),
        "thresholds": {
            "min_active_group_fraction": min_active_group_fraction,
            "min_scored_action_fraction": min_scored_action_fraction,
            "min_credit_pairs": min_credit_pairs,
            "min_pg_abs_mass_exclusive": min_pg_abs_mass,
            "max_token_mass_residual": max_token_mass_residual,
            "reference_reward_mean": reference_reward_mean,
            "reference_reward_tolerance": reference_reward_tolerance,
            "reference_kl_per_token": reference_kl_per_token,
            "reference_kl_tolerance": reference_kl_tolerance,
        },
    }


def _atomic_write_json(path: str, payload: Mapping[str, Any]) -> None:
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(json_safe(dict(payload)), handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _state_sha256(value: Any) -> str:
    """Deterministically hash nested optimizer/model state without mutation."""
    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            tensor = item.detach().contiguous().cpu()
            digest.update(b"tensor\0")
            digest.update(str(tensor.dtype).encode())
            digest.update(json.dumps(list(tensor.shape)).encode())
            digest.update(tensor.view(torch.uint8).numpy().tobytes())
        elif isinstance(item, Mapping):
            digest.update(b"mapping\0")
            for key in sorted(item, key=lambda key: str(key)):
                update(str(key))
                update(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(b"sequence\0")
            digest.update(str(len(item)).encode())
            for child in item:
                update(child)
        else:
            digest.update(b"scalar\0")
            digest.update(repr(item).encode("utf-8"))

    update(value)
    return digest.hexdigest()


def _trainable_policy_sha256(model: Any) -> str:
    return _state_sha256({
        name: parameter.detach()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    })


def _parameter_gradient_norm(model: Any) -> float:
    squared = 0.0
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.grad is not None:
            squared += float(parameter.grad.detach().float().square().sum().cpu())
    return math.sqrt(squared)


_SDPA_OVERRIDE_ENV_NAMES = (
    "TORCH_CUDNN_SDPA_ENABLED",
    "PYTORCH_SDP_BACKEND",
    "TRANSFORMERS_ATTN_IMPLEMENTATION",
    "VLLM_ATTENTION_BACKEND",
    "FLASH_ATTENTION_FORCE_DISABLE",
)


def _sdpa_runtime_identity(model: Any) -> Dict[str, Any]:
    """Bind the exact Transformers/PyTorch attention path used by smoke."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    core = policy_core(model)
    expected_attention_class = (
        "transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5Attention"
    )
    attention_modules = [
        module
        for module in core.modules()
        if f"{type(module).__module__}.{type(module).__qualname__}"
        == expected_attention_class
    ]
    if not attention_modules:
        raise RuntimeError("Qwen3.5 text attention modules were not found")
    implementations = sorted({
        str(getattr(module.config, "_attn_implementation", ""))
        for module in attention_modules
    })
    if implementations != ["sdpa"]:
        raise RuntimeError(
            f"smoke requires unchanged Qwen3.5 SDPA, got {implementations}"
        )
    interface = ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)
    interface_path = f"{interface.__module__}.{interface.__qualname__}"
    if interface_path != (
        "transformers.integrations.sdpa_attention.sdpa_attention_forward"
    ):
        raise RuntimeError(f"unexpected SDPA interface: {interface_path}")
    overrides = {name: os.environ.get(name) for name in _SDPA_OVERRIDE_ENV_NAMES}
    if any(value is not None for value in overrides.values()):
        raise RuntimeError(f"attention backend environment override present: {overrides}")

    def backend_flag(name: str) -> Optional[bool]:
        function = getattr(torch.backends.cuda, name, None)
        return bool(function()) if callable(function) else None

    sdp_flags = {
        name: backend_flag(name)
        for name in (
            "cudnn_sdp_enabled",
            "flash_sdp_enabled",
            "mem_efficient_sdp_enabled",
            "math_sdp_enabled",
        )
    }
    if sdp_flags["cudnn_sdp_enabled"] is not True:
        raise RuntimeError(
            "original cuDNN SDPA graph backend is not enabled for reliability smoke"
        )
    versions = {
        "torch_version": str(torch.__version__),
        "cuda_runtime_version": str(torch.version.cuda),
        "cudnn_version": int(torch.backends.cudnn.version()),
        "transformers_version": importlib.metadata.version("transformers"),
    }
    expected_versions = {
        "torch_version": "2.11.0+cu128",
        "cuda_runtime_version": "12.8",
        "cudnn_version": 91900,
        "transformers_version": "5.8.0",
    }
    if versions != expected_versions:
        raise RuntimeError(
            f"sealed SDPA runtime version drift: {versions} != {expected_versions}"
        )
    return {
        "requested_attention_implementation": "sdpa",
        "effective_attention_implementations": implementations,
        "attention_module_class": expected_attention_class,
        "attention_module_count": len(attention_modules),
        "attention_interface": interface_path,
        "sdp_backend_flags": sdp_flags,
        "attention_backend_environment_overrides": overrides,
        **versions,
        "cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
    }


def _run_sdpa_generation_reliability_smoke(
    *, model: Any, tokenizer: Any, optimizer: Any, scorer: Any,
    episodes: List[Dict[str, Any]], data_dir: str, args: argparse.Namespace,
    prefix_map: Mapping[Tuple[str, int], List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Replay the sealed R1 step-3/rank-1 workload on the same SDPA path.

    R1's post-step2 weights and post-two-group RNG state are unavailable after
    its fail-closed termination, so this is not a bit-exact sampled-shape
    replay.  The receipt binds the workload/backend and the actually observed
    batch tensor shapes under the sealed R2 initializer.
    """
    source_index = 180
    episode = episodes[source_index]
    identity = (
        str(episode.get("data_name", "")),
        int(episode.get("episode_index", -1)),
        int(episode.get("start_turn", -1)),
        int(episode.get("num_turns", -1)),
        int(episode.get("num_qas", -1)),
    )
    expected_identity = (
        "Nature_Economics_Programming_Student_Life", 9, 181, 20, 15
    )
    if identity != expected_identity:
        raise RuntimeError(
            f"SDPA reliability episode identity mismatch: {identity}"
        )
    prefix_key = (identity[0], identity[2])
    if prefix_key not in prefix_map:
        raise RuntimeError(f"SDPA reliability prefix missing: {prefix_key}")
    runtime = _sdpa_runtime_identity(model)
    core = policy_core(model)
    policy_before = _trainable_policy_sha256(model)
    optimizer_before = _state_sha256(optimizer.state_dict())
    python_rng_before = random.getstate()
    cpu_rng_before = torch.random.get_rng_state().clone()
    cuda_rng_before = [state.clone() for state in torch.cuda.get_rng_state_all()]
    model_was_training = bool(model.training)
    use_cache_before = bool(core.config.use_cache)
    seed = 42 + 100003  # sealed formal rank-1 seed
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.eval()
    core.config.use_cache = True
    started = time.time()
    error: Optional[Exception] = None
    rollouts: List[Any] = []
    try:
        rollouts = rollout_session_episode(
            model=core,
            tokenizer=tokenizer,
            episode_row=episode,
            cache=scorer.cache,
            data_dir=data_dir,
            num_generations=8,
            related_topk=args.related_topk,
            max_prompt_text_chars=args.max_prompt_text_chars,
            max_prompt_length=args.max_prompt_length,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stop_after_json=not args.no_stop_after_json,
            prefix_policy=args.prefix_policy,
            prefix_records=copy.deepcopy(prefix_map[prefix_key]),
            loop_guard=not args.no_loop_guard,
            loop_guard_dup_stop=args.loop_guard_dup_stop,
            loop_guard_op_cap=args.loop_guard_op_cap,
            top_p=args.top_p,
            capture_counterfactual_state=False,
        )
    except Exception as exception:  # preserve a fail-closed evidence row
        error = exception
    finally:
        core.config.use_cache = use_cache_before
        model.train(model_was_training)
        random.setstate(python_rng_before)
        torch.random.set_rng_state(cpu_rng_before)
        torch.cuda.set_rng_state_all(cuda_rng_before)

    rows = []
    if error is None:
        if len(rollouts) != 8 or any(len(row.turns) != 1 for row in rollouts):
            error = RuntimeError("SDPA reliability smoke did not return exact G=8")
        else:
            for rollout in rollouts:
                turn = rollout.turns[0]
                completion_tokens = int(turn.num_completion_tokens)
                terminated = (
                    bool(turn.emitted_eos)
                    or bool(turn.stopped_by_guard)
                    or completion_tokens == int(args.max_new_tokens)
                )
                rows.append({
                    "rollout_index": int(rollout.rollout_index),
                    "prompt_tokens": int(turn.prompt_num_tokens),
                    "padded_prompt_tokens": int(turn.padded_prompt_num_tokens),
                    "completion_tokens": completion_tokens,
                    "row_effective_full_sequence_tokens": int(
                        turn.padded_prompt_num_tokens + completion_tokens
                    ),
                    "batch_generated_tokens": int(
                        turn.batch_generated_num_tokens
                    ),
                    "batch_tensor_full_sequence_tokens": int(
                        turn.batch_full_sequence_num_tokens
                    ),
                    "emitted_eos": bool(turn.emitted_eos),
                    "stopped_by_guard": bool(turn.stopped_by_guard),
                    "reached_max_new_tokens": (
                        completion_tokens == int(args.max_new_tokens)
                    ),
                    "terminal_condition_reached": terminated,
                })
            if not all(
                row["prompt_tokens"] > 0
                and row["padded_prompt_tokens"] >= 4096
                and row["completion_tokens"] > 0
                and row["terminal_condition_reached"]
                and row["row_effective_full_sequence_tokens"]
                == row["padded_prompt_tokens"] + row["completion_tokens"]
                and row["batch_tensor_full_sequence_tokens"]
                == row["padded_prompt_tokens"] + row["batch_generated_tokens"]
                and row["batch_generated_tokens"] >= row["completion_tokens"]
                for row in rows
            ):
                error = RuntimeError(
                    "SDPA reliability generation failed long-shape/tensor contract"
                )
            elif len({row["padded_prompt_tokens"] for row in rows}) != 1 \
                    or len({row["batch_generated_tokens"] for row in rows}) != 1 \
                    or len({row["batch_tensor_full_sequence_tokens"] for row in rows}) != 1:
                error = RuntimeError(
                    "SDPA reliability rows disagree on batched tensor shape"
                )

    policy_after = _trainable_policy_sha256(model)
    optimizer_after = _state_sha256(optimizer.state_dict())
    state_unchanged = (
        policy_before == policy_after and optimizer_before == optimizer_after
    )
    rng_restored = (
        random.getstate() == python_rng_before
        and torch.equal(torch.random.get_rng_state(), cpu_rng_before)
        and len(torch.cuda.get_rng_state_all()) == len(cuda_rng_before)
        and all(
            torch.equal(actual, expected)
            for actual, expected in zip(
                torch.cuda.get_rng_state_all(), cuda_rng_before
            )
        )
    )
    passed = error is None and state_unchanged and rng_restored
    return {
        "schema_version": "learning-harness-round2-sdpa-reliability-v1",
        "status": "PASS" if passed else "FAIL",
        "actual_g8_generate_completed": error is None,
        "optimizer_step_applied": False,
        "sealed_schedule_binding": {
            "one_based_optimizer_step": 3,
            "zero_based_rank": 1,
            "source_episode_index": source_index,
            "data_name": identity[0],
            "episode_index": identity[1],
            "start_turn": identity[2],
            "num_turns": identity[3],
            "num_qas": identity[4],
            "schedule_sha256": args.prefix_cache_schedule_sha256,
            "round1_terminal_receipt_sha256": (
                "c69cb31ba3a7de4bc51f7bd4cfbfce8e420f51ef4a26c98dc4be7eb273387408"
            ),
        },
        "generation_contract": {
            "num_generations": 8,
            "min_actual_padded_prompt_tokens": 4096,
            "max_prompt_length": int(args.max_prompt_length),
            "max_new_tokens": int(args.max_new_tokens),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "loop_guard_enabled": not args.no_loop_guard,
            "loop_guard_dup_stop": int(args.loop_guard_dup_stop),
            "loop_guard_op_cap": int(args.loop_guard_op_cap),
            "prefix_policy": args.prefix_policy,
            "prefix_cache_input": os.path.realpath(args.prefix_cache_input),
        },
        "runtime": runtime,
        "rows": rows,
        "shape_summary": {
            "prompt_tokens_max": max(
                (row["prompt_tokens"] for row in rows), default=0
            ),
            "padded_prompt_tokens": max(
                (row["padded_prompt_tokens"] for row in rows), default=0
            ),
            "completion_tokens_max": max(
                (row["completion_tokens"] for row in rows), default=0
            ),
            "row_effective_full_sequence_tokens_max": max(
                (
                    row["row_effective_full_sequence_tokens"]
                    for row in rows
                ),
                default=0,
            ),
            "batch_generated_tokens": max(
                (row["batch_generated_tokens"] for row in rows), default=0
            ),
            "batch_tensor_full_sequence_tokens": max(
                (
                    row["batch_tensor_full_sequence_tokens"]
                    for row in rows
                ),
                default=0,
            ),
        },
        "rng": {"seed": seed, "restored": rng_restored},
        "state": {
            "trainable_policy_before_sha256": policy_before,
            "trainable_policy_after_sha256": policy_after,
            "optimizer_before_sha256": optimizer_before,
            "optimizer_after_sha256": optimizer_after,
            "unchanged": state_unchanged,
        },
        "error": (
            None
            if error is None
            else {"type": type(error).__name__, "message": str(error)}
        ),
        "wall_seconds": time.time() - started,
    }


def _deterministic_reward_formula_fixture() -> Dict[str, Any]:
    """Exercise the real frozen reward path on a scorer-free fixed fixture."""

    class FixedScorer:
        def score_group(
            self, records: Any, qa_group: Any, speaker_a: str, speaker_b: str
        ) -> Dict[str, Any]:
            del records, qa_group, speaker_a, speaker_b
            return {
                "mean_f1": 0.7,
                "per_qa": [
                    {"qa_index": 0, "category": "A", "f1": 0.8},
                    {"qa_index": 1, "category": "A", "f1": 0.8},
                    {"qa_index": 2, "category": "B", "f1": 0.4},
                    {"qa_index": 3, "category": "B", "f1": 0.4},
                ],
            }

    turns = []
    for index in range(8):
        turns.append(TurnRecord(
            turn_index=index,
            prompt="fixed objective fixture",
            completion="{}",
            num_completion_tokens=4,
            action_log={"valid_action": True},
            requested_operation="NOOP",
            emitted_eos=index != 0,
            behavior={
                "truncated": index == 0,
                "emitted_eos": index != 0,
                "dup_frac": 0.25,
                "phantom_frac": 0.0625,
                "phantom_refs": 0,
                "total_image_refs": 0,
                "stopped_by_guard": False,
                "duplicates_dropped": 0,
                "num_actions": 1,
            },
        ))
    rollout = EpisodeRollout(
        rollout_index=0,
        turns=turns,
        final_records=[{"text": "Alice Brenda Carol"}],
    )
    qa_group = [
        {
            "qa_index": index,
            "gold_answer": name,
            "category": "A" if index < 2 else "B",
        }
        for index, name in enumerate(("Alice", "Brenda", "Carol", "David"))
    ]
    compute_episode_rewards(
        scorer=FixedScorer(),
        episode_row={
            "qa_group": qa_group,
            "speaker_a": "A",
            "speaker_b": "B",
        },
        rollouts=[rollout],
        max_new_tokens=10,
        reward_form="additive_behavior",
        length_penalty=0.05,
        truncation_penalty=0.1,
        duplicate_penalty=0.1,
        no_eos_penalty=0.05,
        phantom_image_penalty=0.2,
        wording_penalty=0.1,
        category_balance_weight=0.15,
        name_targets_source="gold",
    )
    observed_components = {
        "qa_term": (1.0 - 0.15) * rollout.mean_f1
        + 0.15 * float(rollout.behavior["macro_f1"]),
        "length_frac": rollout.length_frac,
        "trunc_frac": float(rollout.behavior["trunc_frac"]),
        "duplicate_frac": float(rollout.behavior["dup_frac"]),
        "no_eos_frac": float(rollout.behavior["no_eos_frac"]),
        "phantom_frac": float(rollout.behavior["phantom_frac"]),
        "name_coverage": float(rollout.behavior["name_coverage"]),
    }
    expected_components = {
        key: REWARD_FIXTURE[key]
        for key in (
            "qa_term", "length_frac", "trunc_frac", "duplicate_frac",
            "no_eos_frac", "phantom_frac", "name_coverage",
        )
    }
    checks = {
        "components": all(
            math.isclose(
                observed_components[key], expected_components[key],
                rel_tol=0.0, abs_tol=FIXTURE_ABS_TOLERANCE,
            )
            for key in expected_components
        ),
        "reward": math.isclose(
            rollout.reward,
            float(REWARD_FIXTURE["expected_reward"]),
            rel_tol=0.0,
            abs_tol=FIXTURE_ABS_TOLERANCE,
        ),
    }
    return {
        "contract": REWARD_FIXTURE,
        "observed_components": observed_components,
        "observed_reward": rollout.reward,
        "absolute_tolerance": FIXTURE_ABS_TOLERANCE,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _smoke_objective_identity(
    args: argparse.Namespace, model: Any, stats: Mapping[str, Any]
) -> Dict[str, Any]:
    """Validate frozen objective identity and numeric fixtures for the smoke."""
    contract_input = pathlib.Path(args.loao_smoke_objective_contract)
    contract_root = pathlib.Path(REPO_ROOT).resolve(strict=True)
    contract_lexical = pathlib.Path(os.path.abspath(contract_input))
    if not contract_lexical.is_relative_to(contract_root):
        raise RuntimeError("LOAO smoke objective contract escaped code root")
    cursor = contract_root
    for component in contract_lexical.relative_to(contract_root).parts:
        cursor = cursor / component
        if cursor.is_symlink():
            raise RuntimeError("symlink in LOAO smoke objective contract path")
    if not contract_lexical.is_file():
        raise RuntimeError("unsafe LOAO smoke objective contract")
    contract_path = contract_lexical.resolve(strict=True)
    if contract_path != contract_lexical:
        raise RuntimeError("non-canonical LOAO smoke objective contract path")
    if file_sha256(str(contract_path)) != (
        args.loao_smoke_objective_contract_sha256
    ):
        raise RuntimeError("LOAO smoke objective contract SHA mismatch")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    gate = contract.get("smoke_objective_integrity_gate")
    if not isinstance(gate, dict):
        raise RuntimeError("LOAO smoke objective-integrity gate missing")

    source_identity = objective_source_identity(
        pathlib.Path(REPO_ROOT),
        pathlib.Path(args.prefix_cache_reuse_source_code_root),
    )
    if not source_identity["round1_comparisons_passed"]:
        raise RuntimeError("reward/KL source identity differs from sealed Round 1")

    init_adapter = pathlib.Path(args.init_adapter_path).resolve(strict=True)
    reference_adapter = pathlib.Path(
        args.ref_adapter_path or args.init_adapter_path
    ).resolve(strict=True)
    for directory in (init_adapter, reference_adapter):
        if not directory.is_dir() or directory.is_symlink():
            raise RuntimeError(f"unsafe policy adapter directory: {directory}")

    scorer_binding = dict(args._reward_scorer_binding or {})
    scorer_contract = dict(scorer_binding.get("contract") or {})
    if not scorer_binding or not scorer_contract:
        raise RuntimeError("validated reward-scorer binding missing from smoke")
    gme_binding = dict(args._reward_gme_sidecar_binding or {})
    named_parameters = list(model.named_parameters())
    trainable_parameter_dtypes = sorted({
        str(parameter.dtype)
        for _, parameter in named_parameters
        if parameter.requires_grad
    })
    reference_adapter_parameter_dtypes = sorted({
        str(parameter.dtype)
        for name, parameter in named_parameters
        if f".{REF_ADAPTER_NAME}." in name
    })
    non_adapter_parameter_dtypes = sorted({
        str(parameter.dtype)
        for name, parameter in named_parameters
        if "lora_" not in name
    })
    if not (
        trainable_parameter_dtypes
        and reference_adapter_parameter_dtypes
        and non_adapter_parameter_dtypes
    ):
        raise RuntimeError("policy/reference parameter dtype inventory incomplete")
    observed_identity = {
        "schema_version": "learning-harness-smoke-objective-identity-v1",
        "source": source_identity["identity"],
        "reward_runtime_config": {
            "reward_version": args.reward_version,
            "reward_form": args.reward_form,
            "length_penalty": args.length_penalty,
            "truncation_penalty": args.truncation_penalty,
            "duplicate_penalty": args.duplicate_penalty,
            "no_eos_penalty": args.no_eos_penalty,
            "wording_penalty": args.wording_penalty,
            "name_targets_source": args.name_targets_source,
            "category_balance_weight": args.category_balance_weight,
            "phantom_image_penalty": args.phantom_image_penalty,
            "validity_penalty": args.validity_penalty,
            "max_new_tokens": args.max_new_tokens,
            "related_topk": args.related_topk,
        },
        "reward_scorer": {
            "manifest_sha256": scorer_binding.get("manifest_sha256"),
            "selected_audit_sha256": scorer_binding.get("selected_audit_sha256"),
            "selected_raw_generation_contract_sha256": scorer_binding.get(
                "selected_raw_generation_contract_sha256"
            ),
            "selected_profile": scorer_binding.get("selected_profile"),
            "model_integrity_manifest_sha256": (
                args.reward_scorer_model_integrity_manifest_sha256
            ),
            "model": os.path.realpath(str(scorer_contract.get("model", ""))),
            "backend": scorer_binding.get("p_step_transport"),
            "precision": scorer_contract.get("precision"),
            "thinking": scorer_contract.get("thinking"),
            "context_tokens": scorer_contract.get("context_tokens"),
            "max_output_tokens": scorer_contract.get("maximum_output_tokens"),
            "max_image_pixels": scorer_contract.get("image_max_pixels"),
            "temperature": scorer_contract.get("temperature"),
            "top_p": scorer_contract.get("top_p"),
            "output_extraction": scorer_contract.get("output_extraction"),
            "seed": scorer_contract.get("seed"),
        },
        "retrieval": {
            "related_topk": args.related_topk,
            "gme_model_path": os.path.realpath(
                str(gme_binding.get("model_path", ""))
            ),
            "gme_encoder_class": gme_binding.get("encoder_class"),
            "gme_encoder_name": gme_binding.get("encoder_name"),
            "gme_dimension": gme_binding.get("dimension"),
            "gme_overlay_manifest_sha256": (
                args.reward_gme_overlay_manifest_sha256
            ),
            "gme_transport_authorization_sha256": (
                args.reward_gme_remote_transport_authorization_sha256
            ),
        },
        "policy_and_reference": {
            "base_model": os.path.realpath(args.model_name_or_path),
            "initializer": str(init_adapter),
            "initializer_adapter_sha256": file_sha256(
                str(init_adapter / "adapter_model.safetensors")
            ),
            "initializer_adapter_config_sha256": file_sha256(
                str(init_adapter / "adapter_config.json")
            ),
            "initializer_tokenizer_sha256": file_sha256(
                str(init_adapter / "tokenizer.json")
            ),
            "initializer_tokenizer_config_sha256": file_sha256(
                str(init_adapter / "tokenizer_config.json")
            ),
            "kl_reference_adapter": str(reference_adapter),
            "kl_reference_adapter_sha256": file_sha256(
                str(reference_adapter / "adapter_model.safetensors")
            ),
            "kl_reference_adapter_config_sha256": file_sha256(
                str(reference_adapter / "adapter_config.json")
            ),
            "formal_beta": float(args.beta),
            "kl_formula": "k3_exp_delta_minus_delta_minus_one",
            "kl_normalization": "mean_over_all_completion_tokens",
            "precision": {
                "bf16_cli_enabled": bool(args.bf16),
                "requested_base_model_dtype": str(
                    torch.bfloat16 if args.bf16 else torch.float32
                ),
                "trainable_parameter_dtypes": trainable_parameter_dtypes,
                "reference_adapter_parameter_dtypes": (
                    reference_adapter_parameter_dtypes
                ),
                "non_adapter_parameter_dtypes": non_adapter_parameter_dtypes,
                "policy_logprob_dtypes": list(
                    stats.get("policy_logprob_dtypes") or []
                ),
                "reference_logprob_dtypes": list(
                    stats.get("reference_logprob_dtypes") or []
                ),
            },
        },
    }
    expected_identity = gate.get("objective_identity")
    if not isinstance(expected_identity, dict):
        raise RuntimeError("objective identity absent from sealed smoke contract")
    validate_contract_document(observed_identity, expected_identity)

    reward_fixture = _deterministic_reward_formula_fixture()
    kl_fixtures = deterministic_kl_fixtures()
    expected_fixtures = gate.get("deterministic_fixture_contract")
    observed_fixture_contract = {
        "reward": REWARD_FIXTURE,
        "kl_k3": KL_K3_FIXTURE,
        "kl_completion_token_denominator": KL_DENOMINATOR_FIXTURE,
        "absolute_tolerance": FIXTURE_ABS_TOLERANCE,
    }
    if observed_fixture_contract != expected_fixtures:
        raise RuntimeError("deterministic fixture contract differs from seal")
    passed = (
        bool(source_identity["round1_comparisons_passed"])
        and reward_fixture["passed"]
        and kl_fixtures["passed"]
    )
    return {
        "schema_version": "learning-harness-smoke-objective-integrity-result-v1",
        "status": "PASS" if passed else "FAIL",
        "contract": {
            "path": str(contract_path),
            "sha256": args.loao_smoke_objective_contract_sha256,
        },
        "objective_identity": observed_identity,
        "objective_identity_canonical_sha256": canonical_sha256(
            observed_identity
        ),
        "exact_identity_match": observed_identity == expected_identity,
        "round1_source_comparisons": source_identity["round1_comparisons"],
        "reward_fixture": reward_fixture,
        "kl_fixtures": kl_fixtures,
        "passed": passed,
    }


def run_loao_prelaunch_smoke(
    *, model: Any, tokenizer: Any, optimizer: Any, scorer: Any,
    episodes: List[Dict[str, Any]], data_dir: str, args: argparse.Namespace,
) -> Dict[str, Any]:
    """Run one real G=8 group through backward, never optimizer.step()."""
    if ddp_enabled() or args.num_generations != 8:
        raise RuntimeError("LOAO prelaunch smoke requires one process and G=8")
    if not args.prefix_cache_input or not args._prefix_cache_target_indices:
        raise RuntimeError("LOAO prelaunch smoke requires sealed exact80 cache input")
    reference_path = os.path.realpath(args.loao_smoke_reference_rank_log)
    with open(reference_path, "rb") as handle:
        reference_line = handle.readline()
    if hashlib.sha256(reference_line).hexdigest() != (
        args.loao_smoke_reference_rank_log_first_line_sha256
    ):
        raise RuntimeError("LOAO smoke reference rank-log first-line SHA mismatch")
    reference = json.loads(reference_line.decode("utf-8"))
    episode_index = int(args._prefix_cache_target_indices[0])
    episode = episodes[episode_index]
    expected_identity = (
        int(reference.get("source_episode_index", -1)),
        str(reference.get("data_name", "")),
        int(reference.get("episode_index", -1)),
        int(reference.get("start_turn", -1)),
    )
    actual_identity = (
        episode_index,
        str(episode.get("data_name", "")),
        int(episode.get("episode_index", -1)),
        int(episode.get("start_turn", -1)),
    )
    if actual_identity != expected_identity:
        raise RuntimeError(
            f"LOAO smoke reference episode mismatch: {actual_identity} != {expected_identity}"
        )
    prefix_map, cache_manifest = load_prefix_cache(
        args.prefix_cache_input,
        args.prefix_cache_manifest_input,
        expected_binding=args._prefix_cache_binding,
        expected_keys=args._prefix_cache_expected_keys,
    )
    prefix_key = (actual_identity[1], actual_identity[3])
    if prefix_key not in prefix_map:
        raise RuntimeError(f"LOAO smoke prefix missing: {prefix_key}")
    optimizer.zero_grad(set_to_none=True)
    policy_before = _trainable_policy_sha256(model)
    optimizer_before = _state_sha256(optimizer.state_dict())
    started = time.time()
    formal_beta = float(args.beta)
    # Smoke-only isolation: beta=0 makes every parameter gradient below come
    # from routed action PG. accumulate_episode still computes and logs the
    # unchanged completion-token KL against the frozen reference policy.
    args.beta = 0.0
    try:
        stats = accumulate_episode(
            model=model,
            tokenizer=tokenizer,
            scorer=scorer,
            episode_row=episode,
            data_dir=data_dir,
            args=args,
            accum_steps=1,
            prefix_records=prefix_map[prefix_key],
        )
    finally:
        args.beta = formal_beta
    objective_integrity = _smoke_objective_identity(args, model, stats)
    if objective_integrity["status"] != "PASS":
        raise RuntimeError("LOAO smoke objective-integrity gate failed")
    gradient_norm = _parameter_gradient_norm(model)
    stats["grad_norm"] = gradient_norm
    diagnostic = dict(stats.get("action_difference_diagnostic") or {})
    credit = dict(stats.get("credit_assignment") or {})
    admitted = int(diagnostic.get("trace_admitted_rollouts", 0))
    full_matches = int(diagnostic.get("full_replay_matched_rollouts", 0))
    final_matches = int(diagnostic.get("online_final_matched_rollouts", 0))
    activation = summarize_loao_activation(
        [stats],
        min_active_group_fraction=args.loao_activation_min_active_group_fraction,
        min_scored_action_fraction=args.loao_activation_min_scored_action_fraction,
        min_credit_pairs=args.loao_activation_min_credit_pairs,
        min_pg_abs_mass=args.loao_activation_min_pg_abs_mass,
        max_token_mass_residual=args.loao_activation_max_token_mass_residual,
    )
    # Gradients are evidence for the routed action channel, not an optimizer
    # mutation.  Clear them before the independent SDPA generation replay so
    # its memory footprint matches a between-step formal rollout.
    optimizer.zero_grad(set_to_none=True)
    sdpa_reliability = _run_sdpa_generation_reliability_smoke(
        model=model,
        tokenizer=tokenizer,
        optimizer=optimizer,
        scorer=scorer,
        episodes=episodes,
        data_dir=data_dir,
        args=args,
        prefix_map=prefix_map,
    )
    policy_after = _trainable_policy_sha256(model)
    optimizer_after = _state_sha256(optimizer.state_dict())
    state_unchanged = (
        policy_before == policy_after and optimizer_before == optimizer_after
    )
    primary_shape_rows = [
        {
            "rollout_index": index,
            "prompt_tokens": int(row.get("prompt_tokens", 0)),
            "completion_tokens": int(row.get("completion_tokens", 0)),
            "full_sequence_tokens": int(row.get("full_sequence_tokens", 0)),
        }
        for index, row in enumerate(stats.get("policy_backward_shapes") or [])
    ]
    reward_observed = float(stats["reward_mean"])
    reward_reference = float(reference["reward_mean"])
    kl_observed = float(stats["kl_per_token"])
    kl_reference = float(reference["kl_per_token"])
    live_health_checks = {
        "reward_finite": math.isfinite(reward_observed),
        "reward_at_or_above_predeclared_minimum": (
            reward_observed >= args.loao_smoke_reward_min
        ),
        "reward_at_or_below_predeclared_maximum": (
            reward_observed <= args.loao_smoke_reward_max
        ),
        "kl_finite": math.isfinite(kl_observed),
        "kl_at_or_above_predeclared_minimum": (
            kl_observed >= args.loao_smoke_kl_min
        ),
        "kl_at_or_below_predeclared_maximum": (
            kl_observed <= args.loao_smoke_kl_max
        ),
    }
    live_reward_kl = {
        "schema_version": "learning-harness-live-reward-kl-health-v1",
        "status": "PASS" if all(live_health_checks.values()) else "FAIL",
        "reference_comparison_role": "REPORT_ONLY_NOT_A_PASS_FAIL_GATE",
        "reward": {
            "observed": reward_observed,
            "round1_reference": reward_reference,
            "absolute_delta_report_only": abs(
                reward_observed - reward_reference
            ),
            "predeclared_interval_inclusive": [
                args.loao_smoke_reward_min, args.loao_smoke_reward_max,
            ],
        },
        "kl_k3_per_completion_token": {
            "observed": kl_observed,
            "round1_reference": kl_reference,
            "absolute_delta_report_only": abs(kl_observed - kl_reference),
            "predeclared_interval_inclusive": [
                args.loao_smoke_kl_min, args.loao_smoke_kl_max,
            ],
        },
        "checks": live_health_checks,
        "passed": all(live_health_checks.values()),
    }
    metrics = {
        "real_rollouts": int(diagnostic.get("rollouts", 0)),
        "trace_admitted_rollouts": admitted,
        "credit_eligible_rollouts": admitted,
        "full_replay_semantic_matches": full_matches,
        "online_final_semantic_matches": final_matches,
        "trace_processing_failed_rollouts": int(
            diagnostic.get("trace_processing_failed_rollouts", 0)
        ),
        "scored_actions": int(credit.get("scored_action_count", 0)),
        "credit_pairs": int(diagnostic.get("paired_rows", 0)),
        "actual_answer_qa_calls": int(diagnostic.get("answer_qa_calls", 0)),
        "policy_gradient_abs_advantage_mass": float(
            stats.get("policy_gradient_abs_advantage_mass", 0.0)
        ),
        "action_pg_only_parameter_gradient_norm": gradient_norm,
        "parameter_gradient_norm": gradient_norm,
        "smoke_backward_beta": 0.0,
        "formal_training_beta": formal_beta,
        "token_mass_residual_max": float(
            credit.get("token_mass_residual_max", math.inf)
        ),
        "reward_mean": reward_observed,
        "reward_reference_report_only": reward_reference,
        "reward_reference_delta_abs_report_only": abs(
            reward_observed - reward_reference
        ),
        "kl_per_token": kl_observed,
        "kl_reference_report_only": kl_reference,
        "kl_reference_delta_abs_report_only": abs(
            kl_observed - kl_reference
        ),
    }
    passed = (
        bool(activation["passed"])
        and int(stats.get("num_pairs", 0)) == 8
        and metrics["real_rollouts"] == 8
        and admitted == full_matches == final_matches
        and admitted > 0
        and metrics["trace_processing_failed_rollouts"] == 0
        and math.isfinite(gradient_norm)
        and gradient_norm > 0.0
        and objective_integrity["passed"]
        and live_reward_kl["passed"]
        and state_unchanged
        and len(primary_shape_rows) == 8
        and all(
            row["prompt_tokens"] > 0
            and row["completion_tokens"] > 0
            and row["full_sequence_tokens"]
            == row["prompt_tokens"] + row["completion_tokens"]
            for row in primary_shape_rows
        )
        and sdpa_reliability["status"] == "PASS"
    )
    receipt = {
        "schema_version": "learning-harness-round2-smoke-metrics-v2",
        "status": "PASS" if passed else "FAIL",
        "optimizer_step_applied": False,
        "episode_identity": {
            "source_episode_index": actual_identity[0],
            "data_name": actual_identity[1],
            "episode_index": actual_identity[2],
            "start_turn": actual_identity[3],
        },
        "reference": {
            "rank_log": reference_path,
            "rank_log_line_number": 1,
            "rank_log_first_line_sha256": (
                args.loao_smoke_reference_rank_log_first_line_sha256
            ),
            "rank": int(reference.get("ddp_rank", -1)),
            "global_step": int(reference.get("global_step", -1)),
        },
        "action_pg_backward": {
            "status": "PASS" if (
                math.isfinite(gradient_norm)
                and gradient_norm > 0.0
                and len(primary_shape_rows) == 8
            ) else "FAIL",
            "actual_g8_generate_and_backward_completed": int(
                stats.get("num_pairs", 0)
            ) == 8,
            "smoke_backward_beta": 0.0,
            "formal_training_beta": formal_beta,
            "parameter_gradient_norm": gradient_norm,
            "rows": primary_shape_rows,
        },
        "objective_integrity": objective_integrity,
        "live_reward_kl": live_reward_kl,
        "sdpa_generation_reliability": sdpa_reliability,
        "prefix_cache_sha256": cache_manifest["cache_sha256"],
        "metrics": metrics,
        "activation": activation,
        "state": {
            "trainable_policy_before_sha256": policy_before,
            "trainable_policy_after_sha256": policy_after,
            "optimizer_before_sha256": optimizer_before,
            "optimizer_after_sha256": optimizer_after,
            "unchanged": state_unchanged,
        },
        "diagnostic": diagnostic,
        "credit_assignment": credit,
        "wall_seconds": time.time() - started,
    }
    receipt_path = os.path.join(args.output_dir, "prelaunch_smoke_metrics.json")
    _atomic_write_json(receipt_path, receipt)
    if not passed:
        raise RuntimeError(f"LOAO prelaunch smoke failed; receipt={receipt_path}")
    print(f"[train] LOAO PRELAUNCH SMOKE PASS: {receipt_path}", flush=True)
    return receipt


def _collective_rollout_adapter_sync(
    *,
    model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    client: Any,
    optimizer_step: int,
) -> Dict[str, Any]:
    """Publish the current adapter and require all 32 rollout-server ACKs."""
    old_model_name = client.active_model
    descriptor: List[Optional[Dict[str, Any]]] = [None]
    if ddp_rank() == 0:
        if optimizer_step == 0:
            adapter_path = args.init_adapter_path
        else:
            adapter_path = save_checkpoint(
                model,
                tokenizer,
                args,
                f"rollout-policy-step-{optimizer_step:04d}",
            )
        from manager_hp_vllm_rollout import ManagerVLLMRolloutClient

        adapter_sha = ManagerVLLMRolloutClient.adapter_sha256(adapter_path)
        expected_initial_sha = (
            args._prefix_cache_binding.get("initializer_files", {})
            .get("adapter_model.safetensors", {})
            .get("sha256")
            if args._prefix_cache_binding else None
        )
        if (
            expected_initial_sha is None
            and args.vllm_prefix_epoch_steps is not None
        ):
            expected_initial_sha = file_sha256(os.path.join(
                args.init_adapter_path, "adapter_model.safetensors"
            ))
        if optimizer_step == 0 and adapter_sha != expected_initial_sha:
            raise RuntimeError(
                "initial rollout adapter does not match the prefix initializer: "
                f"{adapter_sha} != {expected_initial_sha}"
            )
        descriptor[0] = {
            "adapter_path": os.path.realpath(adapter_path),
            "adapter_sha256": adapter_sha,
            "optimizer_step": int(optimizer_step),
        }
    dist.broadcast_object_list(descriptor, src=0)
    if not isinstance(descriptor[0], dict):
        raise RuntimeError("rank0 did not publish rollout adapter descriptor")
    local_acks = client.synchronize_adapter(**descriptor[0])
    gathered: List[Optional[List[Dict[str, Any]]]] = [
        None for _ in range(ddp_world_size())
    ]
    dist.all_gather_object(gathered, local_acks)
    flat = [row for part in gathered if part is not None for row in part]
    if (
        len(flat) != 32
        or {int(row["server_index"]) for row in flat} != set(range(32))
        or any(row.get("status") != "ACK" for row in flat)
        or any(
            row.get("adapter_sha256") != descriptor[0]["adapter_sha256"]
            for row in flat
        )
    ):
        raise RuntimeError(
            "rollout adapter synchronization did not receive exact 32/32 ACKs"
        )
    if ddp_rank() == 0:
        receipt_dir = os.path.join(args.output_dir, "rollout_sync_receipts")
        os.makedirs(receipt_dir, exist_ok=True)
        receipt_path = os.path.join(
            receipt_dir, f"adapter-sync-step-{optimizer_step:04d}.json"
        )
        if os.path.exists(receipt_path):
            raise RuntimeError(f"refusing to overwrite adapter sync receipt: {receipt_path}")
        _atomic_write_json(
            receipt_path,
            {
                "schema_version": "learning-harness-rollout-adapter-sync-v1",
                "status": "ACK_32_OF_32",
                **descriptor[0],
                "acknowledgements": sorted(
                    flat, key=lambda row: row["server_index"]
                ),
            },
        )
    dist.barrier()
    client.unload_adapter(old_model_name)
    dist.barrier()
    return dict(descriptor[0])


def validate_rollout_adapter_sync_postcondition(
    *, output_dir: str, expected_descriptor: Mapping[str, Any]
) -> Dict[str, Any]:
    """Require a durable 32/32 receipt for the exact synchronized adapter."""
    optimizer_step = int(expected_descriptor["optimizer_step"])
    receipt_path = os.path.join(
        output_dir,
        "rollout_sync_receipts",
        f"adapter-sync-step-{optimizer_step:04d}.json",
    )
    with open(receipt_path, "r", encoding="utf-8") as handle:
        receipt = json.load(handle)
    acknowledgements = receipt.get("acknowledgements")
    if (
        receipt.get("status") != "ACK_32_OF_32"
        or int(receipt.get("optimizer_step", -1)) != optimizer_step
        or receipt.get("adapter_sha256")
        != expected_descriptor.get("adapter_sha256")
        or not isinstance(acknowledgements, list)
        or len(acknowledgements) != 32
        or {int(row.get("server_index", -1)) for row in acknowledgements}
        != set(range(32))
        or any(
            row.get("status") != "ACK"
            or row.get("adapter_sha256")
            != expected_descriptor.get("adapter_sha256")
            or int(row.get("optimizer_step", -1)) != optimizer_step
            for row in acknowledgements
        )
    ):
        raise RuntimeError(
            "rollout adapter synchronization receipt failed its durable "
            "32/32 adapter-SHA postcondition"
        )
    return receipt


def run_ddp_training_loop(
    *, model: Any, tokenizer: Any, optimizer: Any, scorer: Any,
    episodes: List[Dict[str, Any]], data_dir: str, args: argparse.Namespace,
) -> None:
    """Eight synchronous ranks preserve batch=8 groups and G=8 exactly.

    Every rank owns one complete episode-level GRPO group. DDP averages the
    eight group gradients into one optimizer update; it does not create eight
    independent runs. The final partial batch uses zero-gradient ranks and the
    same partial-window rescale as the historical single-process recipe.
    """
    if ddp_world_size() != 8 or args.num_generations != 8:
        raise RuntimeError("formal DDP requires 8 ranks and G=8")
    rank = ddp_rank()
    world = ddp_world_size()
    rank_log_path = os.path.join(args.output_dir, f"episode_train_logs.rank{rank}.jsonl")
    rank_log = open(rank_log_path, "w", encoding="utf-8")
    loao_pair_path = os.path.join(
        args.output_dir, f"loao_action_credit_pairs.rank{rank}.jsonl"
    )
    loao_pair_log = (
        open(loao_pair_path, "w", encoding="utf-8")
        if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS else None
    )
    global_log = (
        open(os.path.join(args.output_dir, "episode_train_logs.jsonl"), "w", encoding="utf-8")
        if rank == 0 else None
    )
    optimizer.zero_grad(set_to_none=True)
    global_step = args.optimizer_step_offset
    optimizer_step_offset = global_step
    local_episode_count = 0
    use_epoch_prefixes = args.prefix_policy == "greedy_manager" and args.prefix_refresh == "epoch"

    recovery_external_rollout = bool(args.vllm_rollout_pool_manifest)
    rollout_client = None
    last_rollout_sync_descriptor: Optional[Dict[str, Any]] = None
    final_rollout_sync_receipt: Optional[Dict[str, Any]] = None
    if recovery_external_rollout:
        dynamic_prefix_epochs = args.vllm_prefix_epoch_steps is not None
        prefix_refresh_milestones = tuple(args._prefix_refresh_milestones)
        sealed_prefix_input = bool(
            args.prefix_cache_input and args.prefix_cache_manifest_input
        )
        sealed_prefix_output = bool(
            args.prefix_cache_output and args.prefix_cache_manifest_output
        )
        historical_exact10 = (
            (sealed_prefix_input or sealed_prefix_output)
            and args.max_optimizer_steps == 10
            and args.num_train_epochs == 1
            and use_epoch_prefixes
        )
        if not (historical_exact10 or (dynamic_prefix_epochs and use_epoch_prefixes)):
            raise RuntimeError(
                "Learning-Harness vLLM requires either the historical exact-80/"
                "exact-10 cache contract or explicit dynamic greedy prefix epochs"
            )
        if dynamic_prefix_epochs:
            all_episode_prefix_keys = [
                (str(row["data_name"]), int(row["start_turn"]))
                for row in episodes
            ]
            if (
                prefix_refresh_milestones
                and len(all_episode_prefix_keys) != len(set(all_episode_prefix_keys))
            ):
                raise RuntimeError(
                    "milestone prefix refresh requires unique episode prefix keys"
                )
            full_batches = ddp_epoch_batches(
                len(episodes), world_size=world, seed=args.seed
            )
            if (
                args.vllm_prefix_epoch_steps > len(full_batches)
                or any(
                    len(batch) != world
                    for batch in full_batches[: args.vllm_prefix_epoch_steps]
                )
            ):
                raise RuntimeError(
                    "dynamic prefix epoch length exceeds the available full "
                    "world-8 episode batches"
                )
            dynamic_resume_plan = dynamic_prefix_resume_plan(
                max_optimizer_steps=args.max_optimizer_steps,
                prefix_epoch_steps=args.vllm_prefix_epoch_steps,
                optimizer_step_offset=args.optimizer_step_offset,
                split_optimizer_steps=prefix_refresh_milestones[1:],
            )
            required_epochs = len(dynamic_resume_plan)
            if args.num_train_epochs != required_epochs:
                raise RuntimeError(
                    "dynamic prefix training requires exactly "
                    f"{required_epochs} prefix epochs for "
                    f"cumulative steps {args.optimizer_step_offset} -> "
                    f"{args.max_optimizer_steps}"
                )
            required_keys: set[tuple[str, int]] = set()
        else:
            batches = ddp_epoch_batches(
                len(episodes), world_size=world, seed=args.seed
            )[:10]
            if len(batches) != 10 or any(len(batch) != 8 for batch in batches):
                raise RuntimeError(
                    "Manager recovery exact10 schedule must be 10 full world8 batches"
                )
            required_keys = {
                (episodes[index]["data_name"], int(episodes[index]["start_turn"]))
                for batch in batches
                for index in batch
            }
        from manager_hp_vllm_rollout import ManagerVLLMRolloutClient
        if (
            not dynamic_prefix_epochs
            and required_keys != set(args._prefix_cache_expected_keys or [])
        ):
            raise RuntimeError("vLLM exact10 schedule does not match exact-80 cache keys")
        rollout_client = ManagerVLLMRolloutClient(
            manifest_path=args.vllm_rollout_pool_manifest,
            rank=rank,
            tokenizer=tokenizer,
            seed=args.seed,
            receipt_dir=os.path.join(args.output_dir, "rollout_group_receipts"),
        )
        last_rollout_sync_descriptor = _collective_rollout_adapter_sync(
            model=model,
            tokenizer=tokenizer,
            args=args,
            client=rollout_client,
            optimizer_step=global_step,
        )
        ddp_print(
            (
                "[learning-harness] dynamic resampled prefix epochs bound; "
                f"{args.vllm_prefix_epoch_steps} steps/epoch; "
                if dynamic_prefix_epochs else
                "[learning-harness] immutable exact80 prefix bank bound; "
                "exact10 schedule; "
            )
            + "32 TP1 vLLM workers ACKed initializer",
            flush=True,
        )
    else:
        dynamic_prefix_epochs = False
        prefix_refresh_milestones = ()

    final: Optional[str] = None
    reached_step_limit = False
    retained_prefix_map: Optional[Dict[Any, List[Dict[str, Any]]]] = None
    retained_prefix_manifest: Optional[Dict[str, Any]] = None
    retained_prefix_refresh_step: Optional[int] = None
    for local_epoch in range(args.num_train_epochs):
        if dynamic_prefix_epochs:
            epoch, batch_start, epoch_steps = dynamic_resume_plan[local_epoch]
        else:
            epoch, batch_start, epoch_steps = local_epoch, 0, 0
        batches = ddp_epoch_batches(
            len(episodes), world_size=world, seed=args.seed + epoch
        )
        if recovery_external_rollout:
            if dynamic_prefix_epochs:
                batches = batches[batch_start:batch_start + epoch_steps]
                if len(batches) != epoch_steps or any(
                    len(batch) != world for batch in batches
                ):
                    raise RuntimeError(
                        "dynamic prefix epoch did not resolve to full world-8 batches"
                    )
            else:
                batches = batches[: args.max_optimizer_steps]

        prefix_map: Dict[Any, List[Dict[str, Any]]] = {}
        if use_epoch_prefixes:
            milestone_prefix_reuse = bool(prefix_refresh_milestones)
            refresh_dynamic_prefix = bool(
                dynamic_prefix_epochs and (
                    not milestone_prefix_reuse
                    or global_step in prefix_refresh_milestones
                )
            )
            dynamic_epoch_indices = (
                [index for batch in batches for index in batch]
                if dynamic_prefix_epochs else None
            )
            expected_prefix_keys = (
                list(all_episode_prefix_keys)
                if dynamic_prefix_epochs and milestone_prefix_reuse else
                [
                    (
                        str(episodes[index]["data_name"]),
                        int(episodes[index]["start_turn"]),
                    )
                    for index in dynamic_epoch_indices
                ]
                if dynamic_epoch_indices is not None else
                list(args._prefix_cache_expected_keys or [
                    (str(row["data_name"]), int(row["start_turn"]))
                    for row in episodes
                ])
            )
            dynamic_schedule_binding = None
            dynamic_cache_tag = None
            if dynamic_prefix_epochs:
                if rank == 0:
                    os.makedirs(args.vllm_dynamic_prefix_cache_dir, exist_ok=True)
                dist.barrier()
                schedule_payload = {
                    "schema_version": "learning-harness-dynamic-prefix-schedule-v1",
                    "epoch": epoch,
                    "batch_start": batch_start,
                    "optimizer_step_start": global_step,
                    "optimizer_step_end_exclusive": global_step + len(batches),
                    "seed": args.seed + epoch,
                    "batches": batches,
                    "episode_identities": [[{
                        "index": int(index),
                        "data_name": episodes[index].get("data_name"),
                        "episode_index": episodes[index].get("episode_index"),
                        "start_turn": episodes[index].get("start_turn"),
                    } for index in batch] for batch in batches],
                }
                schedule_sha256 = hashlib.sha256(json.dumps(
                    schedule_payload, ensure_ascii=False, sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")).hexdigest()
                if last_rollout_sync_descriptor is None:
                    raise RuntimeError(
                        "dynamic prefix epoch lacks a synchronized rollout adapter"
                    )
                dynamic_schedule_binding = {
                    "schema_version": "learning-harness-dynamic-prefix-binding-v1",
                    "schedule_sha256": schedule_sha256,
                    "episodes_sha256": file_sha256(args.episodes_jsonl),
                    "optimizer_step_start": global_step,
                    "policy_adapter_sha256": last_rollout_sync_descriptor[
                        "adapter_sha256"
                    ],
                    "manager_prompt_version": args._manager_prompt_version,
                    "prefix_policy": args.prefix_policy,
                    "prefix_refresh": args.prefix_refresh,
                    "generation_backend": "vllm-0.23-openai-tp1-continuous",
                }
                dynamic_schedule_tag = (
                    f"segment-step-{global_step:04d}"
                    if milestone_prefix_reuse else f"epoch-{epoch:03d}"
                )
                dynamic_cache_tag = (
                    f"refresh-step-{global_step:04d}"
                    if milestone_prefix_reuse else f"epoch-{epoch:03d}"
                )
                if rank == 0:
                    schedule_receipt = dict(schedule_payload)
                    schedule_receipt["schedule_sha256"] = schedule_sha256
                    _atomic_write_json(
                        os.path.join(
                            args.vllm_dynamic_prefix_cache_dir,
                            f"{dynamic_schedule_tag}.schedule.json",
                        ),
                        schedule_receipt,
                    )
            if args.prefix_cache_input:
                prefix_map, cache_manifest = load_prefix_cache(
                    args.prefix_cache_input,
                    args.prefix_cache_manifest_input,
                    expected_binding=args._prefix_cache_binding,
                    expected_keys=expected_prefix_keys,
                )
                ddp_print(
                    f"[e{epoch}] loaded sealed prefix cache: {len(prefix_map)} "
                    f"snapshots sha={cache_manifest['cache_sha256']}",
                    flush=True,
                )
            elif milestone_prefix_reuse and not refresh_dynamic_prefix:
                if (
                    retained_prefix_map is None
                    or retained_prefix_manifest is None
                    or retained_prefix_refresh_step is None
                ):
                    raise RuntimeError(
                        "milestone prefix reuse has no retained full-dataset bank"
                    )
                prefix_map = retained_prefix_map
                if rank == 0:
                    _atomic_write_json(
                        os.path.join(
                            args.vllm_dynamic_prefix_cache_dir,
                            f"segment-step-{global_step:04d}.reuse.json",
                        ),
                        {
                            "schema_version": (
                                "learning-harness-prefix-milestone-reuse-v1"
                            ),
                            "status": "REUSED",
                            "optimizer_step_start": global_step,
                            "optimizer_step_end_exclusive": (
                                global_step + len(batches)
                            ),
                            "refresh_optimizer_step": retained_prefix_refresh_step,
                            "staleness_steps": (
                                global_step - retained_prefix_refresh_step
                            ),
                            "cache_sha256": retained_prefix_manifest[
                                "cache_sha256"
                            ],
                            "row_count": len(prefix_map),
                            "schedule_sha256": schedule_sha256,
                        },
                    )
                ddp_print(
                    f"[e{epoch}] reused milestone prefix bank from step "
                    f"{retained_prefix_refresh_step}: {len(prefix_map)} snapshots "
                    f"sha={retained_prefix_manifest['cache_sha256']}",
                    flush=True,
                )
            else:
                core = policy_core(model)
                core.eval()
                core.config.use_cache = True
                by_dialogue: Dict[str, List[Dict[str, Any]]] = {}
                prefix_target_rows = (
                    episodes
                    if dynamic_prefix_epochs and milestone_prefix_reuse else
                    [episodes[index] for index in dynamic_epoch_indices]
                    if dynamic_epoch_indices is not None else
                    [episodes[index] for index in args._prefix_cache_target_indices]
                    if args._prefix_cache_target_indices is not None
                    else episodes
                )
                for ep in prefix_target_rows:
                    by_dialogue.setdefault(ep["data_name"], []).append(ep)
                local_prefix: Dict[Any, List[Dict[str, Any]]] = {}
                t0 = time.time()
                prefix_request_index = 0

                def external_prefix_generation(**generation: Any) -> Dict[str, Any]:
                    nonlocal prefix_request_index
                    if rollout_client is None:
                        raise RuntimeError("vLLM prefix generation client is unavailable")
                    result = rollout_client.generate_prefix(
                        prompt=str(generation["prompt"]),
                        allowed_images=set(generation["allowed_images"]),
                        optimizer_step=global_step,
                        request_index=prefix_request_index,
                        data_name=str(generation["data_name"]),
                        start_turn=int(generation["start_turn"]),
                        max_prompt_length=int(generation["max_prompt_length"]),
                        max_new_tokens=int(generation["max_new_tokens"]),
                        loop_guard_dup_stop=args.loop_guard_dup_stop,
                        loop_guard_op_cap=args.loop_guard_op_cap,
                    )
                    prefix_request_index += 1
                    return result

                for dialogue_pos, (data_name, rows) in enumerate(sorted(by_dialogue.items())):
                    if dialogue_pos % world != rank:
                        continue
                    snaps = rollforward_dialogue_prefixes(
                        model=core, tokenizer=tokenizer, data_name=data_name,
                        episode_rows=rows, cache=scorer.cache, data_dir=data_dir,
                        related_topk=args.related_topk,
                        max_prompt_text_chars=args.max_prompt_text_chars,
                        max_prompt_length=args.max_prompt_length,
                        max_new_tokens=args.max_new_tokens,
                        external_generation=(
                            external_prefix_generation
                            if recovery_external_rollout else None
                        ),
                    )
                    for start_turn, records in snaps.items():
                        local_prefix[(data_name, start_turn)] = records
                gathered_prefix: List[Dict[Any, Any]] = [dict() for _ in range(world)]
                dist.all_gather_object(gathered_prefix, local_prefix)
                prefix_map = _merge_prefix_maps(gathered_prefix)
                ddp_print(
                    f"[e{epoch}] distributed greedy prefix rollforward: "
                    f"{len(prefix_map)} snapshots in {time.time() - t0:.0f}s",
                    flush=True,
                )
                if args.prefix_cache_output and rank == 0:
                    cache_manifest = write_prefix_cache(
                        args.prefix_cache_output,
                        args.prefix_cache_manifest_output,
                        prefix_map=prefix_map,
                        binding=args._prefix_cache_binding,
                        expected_keys=expected_prefix_keys,
                    )
                    print(
                        f"[e{epoch}] persisted sealed prefix cache: "
                        f"sha={cache_manifest['cache_sha256']}",
                        flush=True,
                    )
                if dynamic_prefix_epochs and rank == 0:
                    assert dynamic_schedule_binding is not None
                    assert dynamic_cache_tag is not None
                    cache_manifest = write_prefix_cache(
                        os.path.join(
                            args.vllm_dynamic_prefix_cache_dir,
                            f"{dynamic_cache_tag}.prefix-cache.json",
                        ),
                        os.path.join(
                            args.vllm_dynamic_prefix_cache_dir,
                            f"{dynamic_cache_tag}.prefix-cache.manifest.json",
                        ),
                        prefix_map=prefix_map,
                        binding=dynamic_schedule_binding,
                        expected_keys=expected_prefix_keys,
                    )
                    print(
                        f"[e{epoch}] persisted dynamic prefix bank: "
                        f"sha={cache_manifest['cache_sha256']}",
                        flush=True,
                    )
                dist.barrier()
                if args.prefix_cache_output:
                    sealed_prefix, cache_manifest = load_prefix_cache(
                        args.prefix_cache_output,
                        args.prefix_cache_manifest_output,
                        expected_binding=args._prefix_cache_binding,
                        expected_keys=expected_prefix_keys,
                    )
                    if sealed_prefix != prefix_map:
                        raise RuntimeError(
                            "sealed vLLM prefix cache differs from distributed map"
                        )
                    ddp_print(
                        f"[e{epoch}] verified sealed vLLM prefix cache: "
                        f"{len(sealed_prefix)} snapshots "
                        f"sha={cache_manifest['cache_sha256']}",
                        flush=True,
                    )
                if dynamic_prefix_epochs:
                    assert dynamic_schedule_binding is not None
                    assert dynamic_cache_tag is not None
                    sealed_prefix, cache_manifest = load_prefix_cache(
                        os.path.join(
                            args.vllm_dynamic_prefix_cache_dir,
                            f"{dynamic_cache_tag}.prefix-cache.json",
                        ),
                        os.path.join(
                            args.vllm_dynamic_prefix_cache_dir,
                            f"{dynamic_cache_tag}.prefix-cache.manifest.json",
                        ),
                        expected_binding=dynamic_schedule_binding,
                        expected_keys=expected_prefix_keys,
                    )
                    if sealed_prefix != prefix_map:
                        raise RuntimeError(
                            "sealed dynamic prefix cache differs from distributed map"
                        )
                    ddp_print(
                        f"[e{epoch}] verified dynamic prefix bank: "
                        f"{len(sealed_prefix)} snapshots "
                        f"sha={cache_manifest['cache_sha256']}",
                        flush=True,
                    )
                    if milestone_prefix_reuse:
                        retained_prefix_map = sealed_prefix
                        retained_prefix_manifest = cache_manifest
                        retained_prefix_refresh_step = global_step
            gc.collect()
            torch.cuda.empty_cache()
            dist.barrier()

        for batch_pos, batch in enumerate(batches):
            if (
                args.max_optimizer_steps is not None
                and global_step >= args.max_optimizer_steps
            ):
                reached_step_limit = True
                break
            active = len(batch)
            ep_idx = batch[rank] if rank < active else None
            stats: Optional[Dict[str, Any]] = None
            # DDP averages across all eight ranks. In the final partial window,
            # multiply active losses by 8/active to reproduce the historical
            # rescale_partial_window_gradients mean over observed groups.
            args._rl_loss_scale = float(world) / float(active)
            if ep_idx is not None:
                ep_row = episodes[ep_idx]
                stats = accumulate_episode(
                    model=model,
                    tokenizer=tokenizer,
                    scorer=scorer,
                    episode_row=ep_row,
                    data_dir=data_dir,
                    args=args,
                    accum_steps=1,
                    prefix_records=(
                        prefix_map[(ep_row["data_name"], int(ep_row["start_turn"]))]
                        if use_epoch_prefixes else None
                    ),
                    external_generation=(
                        lambda **kwargs: rollout_client.generate(
                            optimizer_step=global_step,
                            **kwargs,
                        )
                    ) if rollout_client is not None else None,
                )
                expected_pairs = args.num_generations * (
                    math.ceil(len(ep_row["segment_turns"]) / args.session_chunk_turns)
                    if args.granularity == "chunked_session" else 1
                )
                if int(stats.get("num_pairs", -1)) != expected_pairs:
                    raise RuntimeError(
                        f"rank {rank} expected {expected_pairs} backward pairs, "
                        f"got {stats.get('num_pairs')}"
                    )
                local_episode_count += 1
            else:
                _ddp_zero_backward(
                    model,
                    tokenizer,
                    1 if args.granularity == "chunked_session"
                    else args.num_generations,
                )
            args._rl_loss_scale = 1.0

            attempted_global_step = global_step + 1
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                args.max_grad_norm,
            ))
            if stats is not None:
                diagnostic_rows = stats.pop("action_difference_diagnostic_rows", [])
                if loao_pair_log is not None:
                    for diagnostic_row in diagnostic_rows:
                        loao_pair_log.write(
                            json.dumps(json_safe(diagnostic_row), ensure_ascii=False) + "\n"
                        )
                    loao_pair_log.flush()
                stats.update({
                    "epoch": epoch,
                    "global_step": attempted_global_step,
                    "did_optimizer_step": False,
                    "grad_norm": grad_norm,
                    "ddp_rank": rank,
                    "ddp_world_size": world,
                    "source_episode_index": ep_idx,
                    "global_episode_groups_this_step": active,
                    "global_trajectories_this_step": active * args.num_generations,
                    "local_policy_decisions_this_step": int(stats["num_pairs"]),
                    "global_episodes_per_step": args.ddp_global_episodes_per_step,
                    "local_episode_groups_this_step": 1,
                    "partial_window_rescale": float(world) / float(active),
                })
            gathered_stats: List[Optional[Dict[str, Any]]] = [None for _ in range(world)]
            dist.all_gather_object(gathered_stats, stats)
            active_stats = [row for row in gathered_stats if row is not None]
            loao_activation = None
            if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS:
                loao_activation = summarize_loao_activation(
                    active_stats,
                    min_active_group_fraction=(
                        args.loao_activation_min_active_group_fraction
                    ),
                    min_scored_action_fraction=(
                        args.loao_activation_min_scored_action_fraction
                    ),
                    min_credit_pairs=args.loao_activation_min_credit_pairs,
                    min_pg_abs_mass=args.loao_activation_min_pg_abs_mass,
                    max_token_mass_residual=(
                        args.loao_activation_max_token_mass_residual
                    ),
                    reference_reward_mean=(
                        args.loao_step1_reference_reward_mean
                        if attempted_global_step == 1 else None
                    ),
                    reference_reward_tolerance=(
                        args.loao_step1_reference_reward_tolerance
                    ),
                    reference_kl_per_token=(
                        args.loao_step1_reference_kl_per_token
                        if attempted_global_step == 1 else None
                    ),
                    reference_kl_tolerance=(
                        args.loao_step1_reference_kl_tolerance
                    ),
                )
            if (
                loao_activation is not None
                and args.credit_assignment
                == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
            ):
                transition = loao_activation.get(
                    "state_transition_trunk_branch"
                )
                if not isinstance(transition, dict):
                    raise RuntimeError(
                        "missing gathered state-transition trunk/branch "
                        "activation summary"
                    )
                global_transition_fields = {
                    "state_transition_global_collective_decision": True,
                    "state_transition_global_scored_trunk_count": int(
                        transition["scored_trunks"]
                    ),
                    "state_transition_global_eligible_segment_count": int(
                        transition["eligible_segments"]
                    ),
                    "state_transition_global_effective_segment_count": int(
                        transition["effective_segments"]
                    ),
                    "state_transition_global_effective_trajectory_count": int(
                        transition["effective_trajectories"]
                    ),
                    "state_transition_global_final_weight_difference_max": float(
                        transition["final_weight_difference_max"]
                    ),
                    "state_transition_global_identity_step": bool(
                        transition["identity_step"]
                    ),
                }
                # all_gather_object above is the DDP-wide decision point.  Add
                # the exact same global receipt fields to every gathered row
                # and to this rank's live row before either the fail-closed
                # gate or optimizer mutation can occur.
                for gathered_row in active_stats:
                    gathered_row["credit_assignment"].update(
                        global_transition_fields
                    )
                if stats is not None:
                    stats["credit_assignment"].update(
                        global_transition_fields
                    )
            if loao_activation is not None and not loao_activation["passed"]:
                receipt_path = os.path.join(
                    args.output_dir, "loao_activation_gate_failure.json"
                )
                failed = [
                    name for name, passed in loao_activation["checks"].items()
                    if not passed
                ]
                if stats is not None:
                    stats["activation_gate_failed"] = True
                    stats["activation_gate_failed_checks"] = failed
                    rank_log.write(
                        json.dumps(json_safe(stats), ensure_ascii=False) + "\n"
                    )
                    rank_log.flush()
                if rank == 0:
                    _atomic_write_json(receipt_path, {
                        "status": "ABORTED_BEFORE_OPTIMIZER_STEP",
                        "epoch": epoch,
                        "completed_global_step": global_step,
                        "attempted_global_step": attempted_global_step,
                        "optimizer_step_applied": False,
                        "activation": loao_activation,
                    })
                if global_log is not None:
                    global_log.write(json.dumps(json_safe({
                        "schema_version": "memory-r1-ddp-global-step-v1",
                        "status": "ABORTED_BEFORE_OPTIMIZER_STEP",
                        "epoch": epoch,
                        "global_step": attempted_global_step,
                        "completed_global_step": global_step,
                        "did_optimizer_step": False,
                        "global_episode_groups": active,
                        "global_trajectories": active * args.num_generations,
                        "global_policy_decisions": sum(
                            int(row.get("num_pairs", 0)) for row in active_stats
                        ),
                        "configured_global_episodes_per_step": 8,
                        "num_generations": 8,
                        "short_schedule_sha256": args.prefix_cache_schedule_sha256,
                        "credit_assignment": args.credit_assignment,
                        "reward_mean_across_groups": statistics.fmean(
                            float(row["reward_mean"]) for row in active_stats
                        ),
                        "mean_f1_across_groups": statistics.fmean(
                            float(row["mean_f1_mean"]) for row in active_stats
                        ),
                        "kl_per_token_across_groups": statistics.fmean(
                            float(row["kl_per_token"]) for row in active_stats
                        ),
                        "grad_norm": grad_norm,
                        "partial_window_rescale": float(world) / float(active),
                        "loao_activation": loao_activation,
                        "rank_rows": active_stats,
                    }), ensure_ascii=False) + "\n")
                    global_log.flush()
                # The activation contract is evaluated after backward/clip but
                # before optimizer.step.  Clearing gradients makes the failed
                # attempt observationally atomic with respect to policy and
                # optimizer state; global_step and the exact-10 budget do not
                # advance.
                optimizer.zero_grad(set_to_none=True)
                rank_log.close()
                if loao_pair_log is not None:
                    loao_pair_log.close()
                if global_log is not None:
                    global_log.close()
                dist.barrier()
                dist.destroy_process_group()
                raise RuntimeError(
                    "trace-native LOAO activation gate failed before optimizer "
                    f"step {attempted_global_step}: {failed}; receipt={receipt_path}"
                )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step = attempted_global_step
            if rollout_client is not None:
                last_rollout_sync_descriptor = _collective_rollout_adapter_sync(
                    model=model,
                    tokenizer=tokenizer,
                    args=args,
                    client=rollout_client,
                    optimizer_step=global_step,
                )
            if stats is not None:
                stats["did_optimizer_step"] = True
                rank_log.write(json.dumps(json_safe(stats), ensure_ascii=False) + "\n")
                rank_log.flush()
            for row in active_stats:
                row["did_optimizer_step"] = True
            if global_log is not None:
                global_row = {
                    "schema_version": "memory-r1-ddp-global-step-v1",
                    "epoch": epoch,
                    "global_step": global_step,
                    "did_optimizer_step": True,
                    "global_episode_groups": active,
                    "global_trajectories": active * args.num_generations,
                    "global_policy_decisions": sum(
                        int(row.get("num_pairs", 0)) for row in active_stats
                    ),
                    "configured_global_episodes_per_step": 8,
                    "num_generations": 8,
                    "short_schedule_sha256": args.prefix_cache_schedule_sha256,
                    "credit_assignment": args.credit_assignment,
                    "reward_mean_across_groups": statistics.fmean(
                        float(row["reward_mean"]) for row in active_stats
                    ),
                    "mean_f1_across_groups": statistics.fmean(
                        float(row["mean_f1_mean"]) for row in active_stats
                    ),
                    "kl_per_token_across_groups": statistics.fmean(
                        float(row["kl_per_token"]) for row in active_stats
                    ),
                    "grad_norm": grad_norm,
                    "partial_window_rescale": float(world) / float(active),
                    "loao_activation": loao_activation,
                    "rank_rows": active_stats,
                }
                global_log.write(json.dumps(json_safe(global_row), ensure_ascii=False) + "\n")
                global_log.flush()
                print(
                    f"[ddp e{epoch} step{global_step}] groups={active}/8 "
                    f"trajectories={active * 8} R={global_row['reward_mean_across_groups']:.3f} "
                    f"F1={global_row['mean_f1_across_groups']:.3f} gnorm={grad_norm:.3f}",
                    flush=True,
                )
            if should_save_periodic_checkpoint(args, global_step):
                checkpoint = save_checkpoint(model, tokenizer, args, f"checkpoint-{global_step}")
                dist.barrier()
                ddp_print(f"  saved -> {checkpoint}", flush=True)

        if reached_step_limit or (
            args.max_optimizer_steps is not None
            and global_step >= args.max_optimizer_steps
        ):
            if global_step != args.max_optimizer_steps:
                raise RuntimeError(
                    "DDP short-run step gate was not reached exactly: "
                    f"{global_step} != {args.max_optimizer_steps}"
                )
            if rollout_client is not None:
                if (
                    last_rollout_sync_descriptor is None
                    or int(last_rollout_sync_descriptor["optimizer_step"])
                    != global_step
                ):
                    raise RuntimeError(
                        "final optimizer update lacks a rollout adapter sync"
                    )
                final_rollout_sync_receipt = (
                    validate_rollout_adapter_sync_postcondition(
                        output_dir=args.output_dir,
                        expected_descriptor=last_rollout_sync_descriptor,
                    )
                )
            final = save_checkpoint(
                model, tokenizer, args, f"step-{global_step}-final"
            )
            dist.barrier()
            if rollout_client is not None:
                final_adapter_sha = file_sha256(os.path.join(
                    final, "adapter_model.safetensors"
                ))
                if (
                    final_adapter_sha
                    != last_rollout_sync_descriptor["adapter_sha256"]
                ):
                    raise RuntimeError(
                        "final checkpoint adapter SHA differs from the final "
                        "32/32 rollout-sync receipt"
                    )
                assert final_rollout_sync_receipt is not None
                final_rollout_sync_receipt[
                    "final_checkpoint_adapter_sha256"
                ] = final_adapter_sha
            ddp_print(
                f"[e{epoch}] exact optimizer-step gate reached; saved -> {final}",
                flush=True,
            )
            reached_step_limit = True
            break

        if (
            recovery_external_rollout
            and not dynamic_prefix_epochs
            and global_step != args.max_optimizer_steps
        ):
            raise RuntimeError(
                f"vLLM exact10 completed {global_step} steps, expected "
                f"{args.max_optimizer_steps}"
            )
        if dynamic_prefix_epochs:
            ddp_print(
                f"[e{epoch}] dynamic prefix epoch complete at step {global_step}; "
                "continuing without an epoch checkpoint",
                flush=True,
            )
            continue
        epoch_tag = (
            f"exact10-final"
            if recovery_external_rollout
            else (
                f"epoch-{epoch + 1}-final"
                if args.epoch_end_checkpoint_only
                else f"epoch-{epoch + 1}"
            )
        )
        epoch_path = save_checkpoint(model, tokenizer, args, epoch_tag)
        dist.barrier()
        ddp_print(f"[e{epoch}] saved -> {epoch_path}", flush=True)
        if args.epoch_end_checkpoint_only:
            final = epoch_path

    if final is None:
        final = save_checkpoint(model, tokenizer, args, "final")
        dist.barrier()
    rank_log.close()
    if loao_pair_log is not None:
        loao_pair_log.close()
    if global_log is not None:
        global_log.close()
        metadata = {
            "schema_version": (
                (
                    "learning-harness-grpo-ddp8-vllm32-chunked-four-tier-v1"
                    if args.granularity == "chunked_session"
                    else "learning-harness-grpo-ddp8-vllm32-four-tier-v1"
                )
                if rollout_client is not None
                else "learning-harness-grpo-ddp8-three-tier-v1"
            ),
            "status": "COMPLETE",
            "topology": {
                "ddp_world_size": 8,
                "policy": {"nodes": 1, "ranks": 8, "gpus_per_rank": 1, "gpus": 8},
                "bf16_scorer": {"nodes": 1, "ranks": 8, "gpus_per_rank": 1, "gpus": 8},
                "gme_sidecar": {"nodes": 1, "ranks": 8, "gpus_per_rank": 1, "gpus": 8},
                "rollout_vllm": ({
                    "nodes": 4,
                    "servers": 32,
                    "tensor_parallel_size": 1,
                    "gpus": 32,
                    "requests_per_server_per_rollout_group": 2,
                    "rollout_groups_per_step": (
                        "variable_by_session_chunk_count"
                        if args.granularity == "chunked_session" else 1
                    ),
                    "requests_per_server_per_step": (
                        None if args.granularity == "chunked_session" else 2
                    ),
                    "dynamic_continuous_batching": True,
                    "adapter_sync_after_every_optimizer_step": True,
                    "pool_manifest": args.vllm_rollout_pool_manifest,
                } if rollout_client is not None else None),
                "total_nodes": 7 if rollout_client is not None else 3,
                "total_gpus": 56 if rollout_client is not None else 24,
                "allocations": {
                    "policy": os.environ.get("LHE_POLICY_JOB"),
                    "bf16_scorer": os.environ.get("LHE_SCORER_JOB"),
                    "gme_sidecar": os.environ.get("LHE_GME_JOB"),
                    "rollout_vllm": (
                        os.environ.get("LHE_ROLLOUT_JOBS")
                        if rollout_client is not None else None
                    ),
                },
                "nccl_transport": {
                    "p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
                    "shm_disable": os.environ.get("NCCL_SHM_DISABLE"),
                    "net_disable": os.environ.get("NCCL_NET_DISABLE", ""),
                    "contract": "single-visible-policy-net-ofi-enabled",
                },
                "global_episode_groups_per_full_step": 8,
                "num_generations_per_group": 8,
                "global_trajectories_per_full_step": 64,
                "policy_decisions_per_trajectory": (
                    "ceil(session_turns/session_chunk_turns)"
                    if args.granularity == "chunked_session" else 1
                ),
                "ddp_gradient_collectives_per_rank_per_step": 1,
                "chunk_local_backward_collectives": (
                    "DDP.no_sync until each rank's final local decision"
                    if args.granularity == "chunked_session" else None
                ),
                "independent_runs": 1,
            },
            "on_policy_contract": (
                "All eight ranks begin each step from identical DDP-synchronized policy "
                "weights; 32 persistent TP1 vLLM servers ACK the same content-addressed "
                "adapter, each rank samples and scores one complete G=8 trajectory group "
                + (
                    "through sequential stateful chunks with no intervening optimizer "
                    "update, "
                    if args.granularity == "chunked_session" else ""
                ) +
                "then one "
                "all-reduced optimizer update occurs and the updated adapter is ACKed "
                "32/32 before the next rollout step."
                if rollout_client is not None else
                "All eight ranks begin each step from identical DDP-synchronized policy "
                "weights; each rank samples and scores one complete G=8 group, then one "
                "all-reduced optimizer update occurs before the next rollout step."
            ),
            "episodes_jsonl": args.episodes_jsonl,
            "episodes_sha256": file_sha256(args.episodes_jsonl),
            "num_episodes": len(episodes),
            "num_train_epochs": args.num_train_epochs,
            "checkpoint_policy": (
                "unique_epoch_end_only"
                if args.epoch_end_checkpoint_only
                else (
                    "explicit_milestones_and_final"
                    if args._checkpoint_milestones
                    else "periodic_epoch_and_final"
                )
            ),
            "checkpoint_milestones": list(args._checkpoint_milestones),
            "optimizer_steps": global_step,
            "optimizer_step_offset": optimizer_step_offset,
            "optimizer_steps_completed_this_run": (
                global_step - optimizer_step_offset
            ),
            "optimizer_state_restored": False,
            "expected_optimizer_steps": (
                args.max_optimizer_steps
                if args.max_optimizer_steps is not None
                else args.num_train_epochs * math.ceil(len(episodes) / 8)
            ),
            "max_optimizer_steps": args.max_optimizer_steps,
            "vllm_prefix_epoch_steps": args.vllm_prefix_epoch_steps,
            "prefix_refresh_milestones": list(prefix_refresh_milestones),
            "prefix_refresh_policy": (
                "full_dataset_bank_at_sparse_milestones"
                if prefix_refresh_milestones else "per_schedule_segment"
            ),
            "vllm_dynamic_prefix_cache_dir": args.vllm_dynamic_prefix_cache_dir,
            "init_adapter_path": args.init_adapter_path,
            "ref_adapter_path": args.ref_adapter_path or args.init_adapter_path,
            "model_name_or_path": args.model_name_or_path,
            "policy_arch": args.policy_arch,
            "granularity": args.granularity,
            "session_chunk_turns": (
                args.session_chunk_turns
                if args.granularity == "chunked_session" else None
            ),
            "chunk_state_transition": (
                "stateful_within_each_trajectory"
                if args.granularity == "chunked_session" else None
            ),
            "credit_assignment": args.credit_assignment,
            "final_rollout_adapter_sync": (
                {
                    "status": final_rollout_sync_receipt["status"],
                    "optimizer_step": final_rollout_sync_receipt[
                        "optimizer_step"
                    ],
                    "adapter_sha256": final_rollout_sync_receipt[
                        "adapter_sha256"
                    ],
                    "acknowledgement_count": len(
                        final_rollout_sync_receipt["acknowledgements"]
                    ),
                    "final_checkpoint_adapter_sha256": (
                        final_rollout_sync_receipt[
                            "final_checkpoint_adapter_sha256"
                        ]
                    ),
                    "matches_final_checkpoint": True,
                }
                if final_rollout_sync_receipt is not None else None
            ),
            "short_schedule_sha256": args.prefix_cache_schedule_sha256,
            "loao_action_credit": {
                "enabled": args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS,
                "estimator": (
                    args.credit_assignment
                    if args.credit_assignment in FINAL_STATE_ANCHORED_LOAO_ASSIGNMENTS
                    else (
                        "trace_native_chunk_boundary_loao_with_group_centered_"
                        "trajectory_fallback_v1"
                        if args.credit_assignment == "loao_group_fallback_v1"
                        else (
                            "trace_native_chunk_boundary_provenance_filtered_qa_"
                            "micro_f1_leave_one_action_out_v1"
                            if args.granularity == "chunked_session"
                            else (
                                "provenance_filtered_qa_micro_f1_"
                                "leave_one_action_out_v1"
                            )
                        )
                    )
                    if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS else None
                ),
                "counterfactual_boundary": (
                    "same_post_chunk_state"
                    if (
                        args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS
                        and args.granularity == "chunked_session"
                    ) else "post_session_state"
                ),
                "exact_full_reward_marginal": False,
                "omitted_reward_components": (
                    ["macro_category_shaping", "name_coverage_shaping", "behavior_penalties"]
                    if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS else []
                ),
                "max_ablations_per_rollout": (
                    args.loao_max_ablations_per_rollout
                    if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS else None
                ),
                "ablation_budget_scope": (
                    "per_policy_decision_chunk"
                    if args.granularity == "chunked_session" else "per_trajectory"
                ),
                "max_answer_qa_calls_per_rollout": (
                    args.loao_max_answer_qa_calls_per_rollout
                    if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS else None
                ),
                "max_coalition_scorer_calls_per_rollout": (
                    2
                    if args.credit_assignment
                    == PROVENANCE_COALITION_CREDIT_ASSIGNMENT else None
                ),
                "max_coalition_answer_qa_calls_per_rollout": (
                    args.loao_max_coalition_answer_qa_calls_per_rollout
                    if args.credit_assignment
                    == PROVENANCE_COALITION_CREDIT_ASSIGNMENT else None
                ),
                "max_ordered_prefix_scorer_calls_per_rollout": (
                    args.loao_max_ordered_prefix_scorer_calls_per_rollout
                    if args.credit_assignment
                    == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT else None
                ),
                "max_ordered_prefix_answer_qa_calls_per_rollout": (
                    args.loao_max_ordered_prefix_answer_qa_calls_per_rollout
                    if args.credit_assignment
                    == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT else None
                ),
                "max_state_transition_scorer_calls_per_rollout": (
                    1
                    if args.credit_assignment
                    == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
                    else None
                ),
                "max_state_transition_answer_qa_calls_per_rollout": (
                    16
                    if args.credit_assignment
                    == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
                    else None
                ),
                "max_total_scorer_calls_per_rollout": (
                    (
                        args.loao_max_ablations_per_rollout
                        + args.loao_max_ordered_prefix_scorer_calls_per_rollout
                    )
                    if args.credit_assignment
                    == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT
                    else (
                        args.loao_max_ablations_per_rollout + 2
                        if args.credit_assignment
                        == PROVENANCE_COALITION_CREDIT_ASSIGNMENT
                        else (
                            args.loao_max_ablations_per_rollout + 1
                            if args.credit_assignment
                            == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
                            else None
                        )
                    )
                ),
                "max_total_answer_qa_calls_per_rollout": (
                    (
                        args.loao_max_answer_qa_calls_per_rollout
                        + args.loao_max_ordered_prefix_answer_qa_calls_per_rollout
                    )
                    if args.credit_assignment
                    == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT
                    else (
                        args.loao_max_answer_qa_calls_per_rollout
                        + args.loao_max_coalition_answer_qa_calls_per_rollout
                        if args.credit_assignment
                        == PROVENANCE_COALITION_CREDIT_ASSIGNMENT
                        else (
                            args.loao_max_answer_qa_calls_per_rollout + 16
                            if args.credit_assignment
                            == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
                            else None
                        )
                    )
                ),
                "answer_qa_budget_scope": (
                    "per_policy_decision_chunk"
                    if args.granularity == "chunked_session" else "per_trajectory"
                ),
                "min_scored_actions": (
                    args.loao_min_scored_actions
                    if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS else None
                ),
                "min_scored_fraction": (
                    args.loao_min_scored_fraction
                    if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS else None
                ),
                "advantage_clip": (
                    args.loao_adv_clip
                    if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS else None
                ),
                "zero_var_eps": (
                    args.loao_zero_var_eps
                    if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS else None
                ),
                "trace_native_executor_replay": (
                    args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS
                ),
                "group_centered_trajectory_fallback": ({
                    "enabled": True,
                    "source": "group_advantages_from_final_trajectory_rewards",
                    "routing": (
                        "missing_local_actions; all strict actions when the local "
                        "LOAO group gate is inactive"
                    ),
                    "extra_model_calls": 0,
                } if args.credit_assignment == "loao_group_fallback_v1" else None),
                "final_state_anchored_routing": ({
                    "enabled": True,
                    "source": "group_advantages_from_final_trajectory_rewards",
                    "marginal_source": (
                        "post_session_exact_replay_qa_micro_f1_leave_one_action_out"
                    ),
                    "normalization_scope": (
                        "per_operation_triggered_active_segment_with_global_"
                        "trajectory_mass_conservation"
                        if args.credit_assignment in ADAPTIVE_BOUNDARY_LOAO_ASSIGNMENTS
                        else "per_trajectory"
                    ),
                    "adaptive_temporal_boundaries": (
                        args.credit_assignment in ADAPTIVE_BOUNDARY_LOAO_ASSIGNMENTS
                    ),
                    "boundary_operations": (
                        ["UPDATE", "DELETE"]
                        if args.credit_assignment in ADAPTIVE_BOUNDARY_LOAO_ASSIGNMENTS
                        else []
                    ),
                    "segment_mass_allocation": (
                        (
                            "proportional_to_scored_action_count"
                            if args.credit_assignment
                            == "final_state_anchored_loao_v1_with_density_aware_adaptive_boundaries"
                            else "equal_over_active_segments"
                        )
                        if args.credit_assignment in ADAPTIVE_BOUNDARY_LOAO_ASSIGNMENTS
                        else None
                    ),
                    "within_segment_confidence_shrinkage": (
                        {
                            "enabled": True,
                            "confidence": "n_scored / (n_scored + 4.0)",
                            "baseline": "uniform_conserved_segment_mass",
                            "target": "directional_loao_deviation_from_uniform",
                        }
                        if args.credit_assignment
                        == "final_state_anchored_loao_v1_with_confidence_aware_shrinkage"
                        else None
                    ),
                    "within_segment_support_confined_variance_control": (
                        {
                            "enabled": True,
                            "directional_support": (
                                "sign_matched_standardized_exact_replay_marginals"
                            ),
                            "hard_zero_outside_support": True,
                            "support_uniform_baseline": (
                                "segment_advantage / directional_support_size"
                            ),
                            "mixing_coefficient": (
                                "1 / (1 + pstdev(raw_marginals_on_support))"
                            ),
                            "free_hyperparameters": 0,
                            "activation_gate": (
                                "at_least_one_effective_segment_and_trajectory_"
                                "before_each_optimizer_step"
                            ),
                        }
                        if args.credit_assignment in {
                            "final_state_anchored_loao_v1_with_support_confined_variance_control",
                            QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT,
                            PROVENANCE_COALITION_CREDIT_ASSIGNMENT,
                            ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT,
                            STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT,
                        }
                        else None
                    ),
                    "within_segment_per_qa_sign_coherence": (
                        {
                            "enabled": True,
                            "statistic": (
                                "abs(sum(per_qa_delta)) / "
                                "sum(abs(per_qa_delta)); zero denominator -> 0"
                            ),
                            "composition": (
                                "replace d_i by d_i*rho_i only in the retained "
                                "Round-09 directional component"
                            ),
                            "zero_weighted_directional_fallback": (
                                "exact_unmodified_round09_segment"
                            ),
                            "metadata": "stop_gradient",
                            "extra_scorer_calls": 0,
                            "activation_gate": (
                                "at_least_one_effective_segment_and_trajectory_"
                                "versus_round09_before_each_optimizer_step"
                            ),
                        }
                        if args.credit_assignment
                        == QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT
                        else None
                    ),
                    "provenance_coalition_interaction": (
                        {
                            "enabled": True,
                            "component_edge": (
                                "nonempty provenance overlap or same nonempty "
                                "concrete pre-decision target index"
                            ),
                            "max_singleton_actions": 4,
                            "max_multi_action_components": 2,
                            "extra_policy_or_manager_rollout_calls": 0,
                            "max_extra_answer_scorer_calls_per_rollout": 2,
                            "separate_answer_qa_budget": (
                                args
                                .loao_max_coalition_answer_qa_calls_per_rollout
                            ),
                            "interaction_statistic": (
                                "h_C = m_C - sum_i(m_i), with m_C and m_i "
                                "full-episode normalized"
                            ),
                            "allocation": (
                                "symmetric routing heuristic m_i_star = m_i + "
                                "h_C / |C|; no post-adjustment clipping"
                            ),
                            "component_score_conservation": (
                                "sum_i(m_i_star) = m_C"
                            ),
                            "policy_advantage_conservation": (
                                "performed separately by the exact Round-09 "
                                "segment/trajectory router"
                            ),
                            "budget_fallback": (
                                "exact Round-09 singleton scores for the whole "
                                "component; never partial adjustment"
                            ),
                            "structural_failures": "abort_before_update",
                            "cache_key": (
                                "full trace identity hash, sorted action "
                                "indices, QA channel, exact QA indices"
                            ),
                            "metadata": "stop_gradient",
                            "activation_gate": (
                                "effective component and trajectory plus final "
                                "routed weight delta versus independently "
                                "routed exact Round 09 greater than 1e-6"
                            ),
                        }
                        if args.credit_assignment
                        == PROVENANCE_COALITION_CREDIT_ASSIGNMENT
                        else None
                    ),
                    "ordered_prefix_deletion_path": (
                        {
                            "enabled": True,
                            "component_edge": (
                                "nonempty provenance overlap or same nonempty "
                                "concrete pre-decision target index"
                            ),
                            "max_singleton_actions": 4,
                            "ordered_by": "existing_executor_action_index",
                            "fixed_qa_support": "sorted_union_of_singleton_E_i",
                            "path_effect": (
                                "D_t=(1/N_episode)*sum_q_in_E_C(F_full-F_-S_t)"
                            ),
                            "path_increment": "p_i_t=D_t-D_t_minus_1",
                            "telescoping_tolerance": 1e-12,
                            "post_path_clipping": False,
                            "max_additional_scorer_calls_per_rollout": (
                                args
                                .loao_max_ordered_prefix_scorer_calls_per_rollout
                            ),
                            "max_additional_answer_qa_calls_per_rollout": (
                                args
                                .loao_max_ordered_prefix_answer_qa_calls_per_rollout
                            ),
                            "max_total_scorer_calls_per_rollout": 8,
                            "max_total_answer_qa_calls_per_rollout": 80,
                            "budget_fallback": (
                                "whole_component_exact_round09_singletons_only"
                            ),
                            "structural_failures": "abort_before_update",
                            "cache_identity": (
                                "trace_hash_ordered_component_ordered_prefix_"
                                "channel_exact_E_C_scorer_identity_version"
                            ),
                            "metadata": "stop_gradient",
                            "activation_gate": (
                                "same_rollout_same_logical_segment_complete_path_"
                                "and_centered_contrast_delta_gt_1e-6_and_"
                                "independently_routed_round09_weight_delta_gt_1e-6"
                            ),
                            "scientific_scope": (
                                "order_dependent_fixed_action_deletion_path_"
                                "heuristic_not_shapley_or_policy_causal"
                            ),
                        }
                        if args.credit_assignment
                        == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT
                        else None
                    ),
                    "state_transition_trunk_branch": (
                        {
                            "enabled": True,
                            "trunk_operation": "single_UPDATE_or_DELETE",
                            "trunk_fraction": 0.5,
                            "branch_fraction": 0.5,
                            "branch_support": (
                                "nonzero_same_sign_exact_round09_support"
                            ),
                            "ineligible_segment": "exact_round09_identity",
                            "base_singleton_budget": "4_scorer_16_answer_qa",
                            "max_additional_scorer_calls_per_rollout": 1,
                            "max_additional_answer_qa_calls_per_rollout": 16,
                            "extra_policy_or_manager_rollout_calls": 0,
                            "post_router_clipping": False,
                            "metadata": "stop_gradient",
                            "activation_gate": (
                                "linked_effective_segment_and_trajectory_and_"
                                "independent_round09_weight_delta_gt_1e-6"
                            ),
                        }
                        if args.credit_assignment
                        == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
                        else None
                    ),
                    "min_directional_actions": 4,
                    "normalization_epsilon": 1e-6,
                    "conservation_tolerance": 1e-4,
                    "unscored_actions": "masked",
                    "extra_model_calls_vs_loao_action_v1": 0,
                } if args.credit_assignment in FINAL_STATE_ANCHORED_LOAO_ASSIGNMENTS
                else None),
                "counterfactual_selection_strategy": (
                    "state_modifying_first_v1"
                    if args.credit_assignment
                    == "final_state_anchored_loao_v1_with_operation_priority"
                    else (
                        "evidence_priority_v1_plus_one_additive_state_transition"
                        if args.credit_assignment
                        == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
                        else (
                            "evidence_priority_v1"
                            if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS
                            else None
                        )
                    )
                ),
                "activation_gate": ({
                    "min_active_group_fraction": (
                        args.loao_activation_min_active_group_fraction
                    ),
                    "min_scored_action_fraction": (
                        args.loao_activation_min_scored_action_fraction
                    ),
                    "min_credit_pairs": args.loao_activation_min_credit_pairs,
                    "min_pg_abs_mass": args.loao_activation_min_pg_abs_mass,
                    "max_token_mass_residual": (
                        args.loao_activation_max_token_mass_residual
                    ),
                    "step1_reference_reward_mean": (
                        args.loao_step1_reference_reward_mean
                    ),
                    "step1_reference_reward_tolerance": (
                        args.loao_step1_reference_reward_tolerance
                    ),
                    "step1_reference_kl_per_token": (
                        args.loao_step1_reference_kl_per_token
                    ),
                    "step1_reference_kl_tolerance": (
                        args.loao_step1_reference_kl_tolerance
                    ),
                } if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS else None),
                "pair_logs": [
                    os.path.join(
                        args.output_dir,
                        f"loao_action_credit_pairs.rank{index}.jsonl",
                    )
                    for index in range(world)
                ] if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS else [],
            },
            "v3_field_projection": args.v3_field_projection,
            "v3_content_normalization": args.v3_content_normalization,
            "reward_version": args.reward_version,
            "reward_form": args.reward_form,
            "length_penalty": args.length_penalty,
            "truncation_penalty": args.truncation_penalty,
            "duplicate_penalty": args.duplicate_penalty,
            "no_eos_penalty": args.no_eos_penalty,
            "wording_penalty": args.wording_penalty,
            "name_targets_source": args.name_targets_source,
            "category_balance_weight": args.category_balance_weight,
            "phantom_image_penalty": args.phantom_image_penalty,
            "learning_rate": args.learning_rate,
            "beta": args.beta,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "answerer": {
                "backend": args.answerer_backend,
                "model": args.answerer_model_name,
                "think": args.answerer_think,
                "num_ctx": args.answerer_num_ctx,
                "max_tokens": args.answerer_max_tokens,
            },
            "reward_scorer_binding": args._reward_scorer_binding,
            "reward_gme_sidecar_binding": (
                {
                    key: value
                    for key, value in args._reward_gme_sidecar_binding.items()
                    if key != "auth_token"
                }
                if args._reward_gme_sidecar_binding is not None
                else None
            ),
            "manager_only_p_step_binding": args._manager_only_p_step_binding,
            "manager_prompt_version": args._manager_prompt_version,
            "prefix_cache": {
                "input": args.prefix_cache_input,
                "input_manifest": args.prefix_cache_manifest_input,
                "output": args.prefix_cache_output,
                "output_manifest": args.prefix_cache_manifest_output,
                "binding": args._prefix_cache_binding,
                "source_reuse_receipt": args._prefix_cache_source_reuse_receipt,
            },
            "final_checkpoint": final,
            "rank_logs": [
                os.path.join(args.output_dir, f"episode_train_logs.rank{index}.jsonl")
                for index in range(world)
            ],
        }
        with open(os.path.join(args.output_dir, "training_metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")
        ddp_print(f"\n[train] DDP done. global_steps={global_step} final={final}")
    dist.barrier()
    dist.destroy_process_group()


# =============================================================================
# 5. Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # data / model
    parser.add_argument("--episodes_jsonl", required=True)
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument(
        "--policy_arch", choices=["causal_lm", "qwen2vl", "qwen3_5"], default="causal_lm",
        help="qwen2vl = Qwen2VLForConditionalGeneration (caption-only text "
             "prompts; the post-SFT manager). qwen3_5 = "
             "Qwen3_5ForConditionalGeneration (new stack, transformers>=5.x).",
    )
    parser.add_argument(
        "--init_adapter_path", default=None,
        help="Resume this LoRA adapter as the trainable policy; a frozen copy "
             "of it becomes the KL reference (instead of the raw base model).",
    )
    parser.add_argument(
        "--ref_adapter_path", default=None,
        help="Pin the KL reference to THIS adapter instead of the resume "
             "point — pass the original SFT adapter when chaining "
             "continuation runs so the anchor never drifts.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--data_dir", default=None)
    # granularity (episode = original per-turn; session = whole-session batch;
    # chunked_session = stateful contiguous bounded decisions over one session)
    parser.add_argument(
        "--granularity",
        choices=["episode", "session", "chunked_session"],
        default="session",
    )
    parser.add_argument(
        "--session_chunk_turns",
        type=int,
        default=5,
        help="Turn bound for chunked_session; ignored by other granularities.",
    )
    parser.add_argument(
        "--prefix_policy", choices=["greedy_manager", "blind_add"],
        default="greedy_manager",
        help="session mode: how the shared prefix bank (prior sessions) is built. "
             "greedy_manager = the manager decides (greedy/temp0, deterministic per "
             "step); blind_add = ADD every prior turn.",
    )
    parser.add_argument("--prefix_cache_input", default=None)
    parser.add_argument("--prefix_cache_manifest_input", default=None)
    parser.add_argument("--prefix_cache_output", default=None)
    parser.add_argument("--prefix_cache_manifest_output", default=None)
    parser.add_argument("--prefix_cache_schedule_sha256", default=None)
    parser.add_argument(
        "--prefix_cache_target_schedule_manifest", default=None,
        help="Sealed ordered optimizer schedule whose consumed episodes are the "
             "only prefix snapshots materialized. The complete source episode "
             "file remains loaded and shuffled for training.",
    )
    parser.add_argument("--prefix_cache_raw_inputs_manifest", default=None)
    parser.add_argument("--prefix_cache_raw_inputs_manifest_sha256", default=None)
    parser.add_argument("--prefix_cache_reuse_source_code_root", default=None)
    parser.add_argument("--prefix_cache_reuse_source_commit", default=None)
    parser.add_argument("--prefix_cache_reuse_source_tree", default=None)
    # rollout / reward (mirror pilot defaults)
    parser.add_argument("--num_generations", type=int, default=8)
    parser.add_argument("--related_topk", type=int, default=10)
    parser.add_argument("--max_prompt_text_chars", type=int, default=700)
    parser.add_argument(
        "--max_prompt_length", type=int, default=16384,
        help="MUST hold the ~5k-token system prompt + a whole session segment + "
             "related memories (~9k tokens measured for a 22-round session); "
             "truncation_side is left, so a too-small budget drops the instructions.",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=8192,
        help="session action-list generation budget; aligned with SFT targets",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--top_p", type=float, default=1.0,
        help="nucleus for sampled rollouts; 1.0 = pure sampling. Explicitly "
             "overrides Qwen2-VL's generation_config top_k=1/top_p=0.001, "
             "which otherwise silently collapses sampling to greedy.",
    )
    parser.add_argument("--no_stop_after_json", action="store_true")
    parser.add_argument("--length_penalty", type=float, default=0.2)
    parser.add_argument("--validity_penalty", type=float, default=0.1)
    parser.add_argument(
        "--credit_assignment",
        choices=[
            "session", "hierarchical_v1", "hierarchical_v2",
            "hierarchical_v3", "loao_action_v1", "loao_group_fallback_v1",
            "final_state_anchored_loao_v1",
            "final_state_anchored_loao_v1_with_operation_priority",
            "final_state_anchored_loao_v1_with_adaptive_boundaries",
            "final_state_anchored_loao_v1_with_density_aware_adaptive_boundaries",
            "final_state_anchored_loao_v1_with_confidence_aware_shrinkage",
            "final_state_anchored_loao_v1_with_support_confined_variance_control",
            QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT,
            PROVENANCE_COALITION_CREDIT_ASSIGNMENT,
            ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT,
            STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT,
        ],
        default="session",
        help="session is SC-GRPO (E0): one scalar advantage per rollout. hierarchical_v1 "
             "adds provenance/retrieval-masked action credit and optional prior-session "
             "retention credit from retention_qa_group. hierarchical_v2 additionally "
             "masks actions without an answer-F1 counterfactual and conserves the "
             "session advantage across action tokens. hierarchical_v3 strictly parses "
             "operation/target/content fields, conserves multi-clue credit, drops "
             "zero-variance channels, and is session-only/default-off. "
             "loao_action_v1 (E1) is the group-centered leave-one-action-out "
             "marginal mode. loao_group_fallback_v1 "
             "retains those local marginals and routes ordinary group-centered "
             "trajectory advantage to strict actions without usable local credit. "
             "final_state_anchored_loao_v1 (E2) conserves each final-session GRPO "
             "trajectory advantage and uses exact-replay LOAO marginals only to "
             "route that mass among scored actions. The operation-priority variant "
             "uses the same estimator but allocates the bounded ablation budget "
             "to eligible UPDATE/DELETE actions before eligible ADD actions. The "
             "adaptive-boundary variant (E3) partitions one conserved final advantage "
             "over scored temporal segments ending at UPDATE/DELETE actions. The "
             "density-aware variant allocates segment mass in proportion to each "
             "active segment's measured-action count. The confidence-shrinkage "
             "variant keeps equal segment mass and shrinks directional LOAO "
             "deviations toward uniform routing by n/(n+4). The support-confined "
             "variant (E4) keeps E3's hard zero mask and applies parameter-free "
             "variance control only within sign-matched directional support."
             " The per-QA sign-coherence variant (A7) retains that E4 "
             "support/uniform component and reweights only its directional "
             "component with detached per-QA sign agreement."
             " The provenance-coalition variant (A8) retains the exact E4 "
             "router after symmetrically distributing each fully scored "
             "component's detached joint-vs-singleton nonadditivity."
             " The ordered-prefix path variant (A9) replaces complete provenance-"
             "component singleton scores by detached fixed-support deletion-path "
             "increments before independently comparing exact E4 routes."
             " The state-transition trunk/branch variant (A10) gives the single "
             "eligible UPDATE/DELETE half of its segment mass and renormalizes "
             "the other half over the exact E4 branch support. The paper names "
             "follow the table in docs/EVOLUTION.md.",
    )
    parser.add_argument("--credit_session_weight", type=float, default=0.55)
    parser.add_argument("--credit_action_weight", type=float, default=0.30)
    parser.add_argument("--credit_conversation_weight", type=float, default=0.15)
    parser.add_argument("--v3_session_weight", type=float, default=0.50)
    parser.add_argument("--v3_content_weight", type=float, default=0.20)
    parser.add_argument("--v3_conversation_weight", type=float, default=0.15)
    parser.add_argument("--v3_decision_weight", type=float, default=0.15)
    parser.add_argument(
        "--v3_field_projection",
        choices=["action_mass", "token_mean"],
        default="action_mass",
        help="action_mass equalizes total local-credit mass per scored action; "
             "token_mean preserves the earlier payload-length-sensitive ablation.",
    )
    parser.add_argument(
        "--v3_content_normalization",
        choices=["flat_action", "rollout_coalition"],
        default="flat_action",
        help="flat_action preserves the sealed formal V3 arm. rollout_coalition "
             "normalizes conserved content totals per rollout before allocating "
             "them back to scored actions; it is a separate post-A/B candidate.",
    )
    parser.add_argument(
        "--sft_replay_jsonl", default=None,
        help="Optional execution-validated manager SFT replay. Default off; "
             "currently allowed only as a separately named hierarchical_v3 arm.",
    )
    parser.add_argument("--sft_replay_fraction", type=float, default=0.0)
    parser.add_argument("--sft_replay_rows_per_step", type=int, default=2)
    parser.add_argument(
        "--sft_replay_schedule_mode",
        choices=SFT_REPLAY_SCHEDULE_MODES,
        default="legacy_target_bucket",
        help="legacy_target_bucket preserves the original target-operation scheduler; "
             "v6_sequence explicitly enables the sealed action-sequence schedule.",
    )
    parser.add_argument("--sft_replay_decision_aux_fraction", type=float, default=0.25)
    parser.add_argument("--sft_replay_target_share", type=float, default=0.60)
    parser.add_argument(
        "--difference_diagnostic", action="store_true",
        help="Logging-only paired coalition/fixed-action difference diagnostic. "
             "It never adds difference reward to the policy gradient.",
    )
    parser.add_argument("--difference_diagnostic_episodes", type=int, default=12)
    parser.add_argument("--difference_diagnostic_max_ablations", type=int, default=2)
    parser.add_argument(
        "--difference_diagnostic_include_retention", action="store_true",
        help="Split the two-action logging budget into at most one current-QA and "
             "one retention-QA intervention per rollout. Still gradient-free.",
    )
    parser.add_argument("--loao_max_ablations_per_rollout", type=int, default=4)
    parser.add_argument(
        "--loao_max_answer_qa_calls_per_rollout", type=int, default=16
    )
    parser.add_argument(
        "--loao_max_coalition_answer_qa_calls_per_rollout",
        type=int,
        default=16,
        help="Separate answer-QA cap for at most two multi-action coalition "
             "omission scores per rollout; used only by the provenance-"
             "coalition credit mode.",
    )
    parser.add_argument(
        "--loao_max_ordered_prefix_scorer_calls_per_rollout",
        type=int,
        default=4,
        help="Separate additional ordered-prefix scorer-call cap; the A9 "
             "mode requires exactly four per rollout.",
    )
    parser.add_argument(
        "--loao_max_ordered_prefix_answer_qa_calls_per_rollout",
        type=int,
        default=64,
        help="Separate additional fixed-support ordered-prefix answer-QA cap; "
             "the A9 mode requires exactly 64 per rollout.",
    )
    parser.add_argument("--loao_min_scored_actions", type=int, default=4)
    parser.add_argument("--loao_min_scored_fraction", type=float, default=0.30)
    parser.add_argument("--loao_adv_clip", type=float, default=3.0)
    parser.add_argument("--loao_zero_var_eps", type=float, default=1e-6)
    parser.add_argument(
        "--loao_activation_min_active_group_fraction", type=float, default=0.50
    )
    parser.add_argument(
        "--loao_activation_min_scored_action_fraction", type=float, default=0.05
    )
    parser.add_argument("--loao_activation_min_credit_pairs", type=int, default=4)
    parser.add_argument("--loao_activation_min_pg_abs_mass", type=float, default=1e-8)
    parser.add_argument(
        "--loao_activation_max_token_mass_residual", type=float, default=1e-8
    )
    parser.add_argument(
        "--loao_prelaunch_smoke_dry_run", action="store_true",
        help="Run exactly one sealed real G=8 group through backward and emit "
             "a smoke receipt without calling optimizer.step().",
    )
    parser.add_argument("--loao_smoke_reference_rank_log", default=None)
    parser.add_argument(
        "--loao_smoke_reference_rank_log_first_line_sha256", default=None
    )
    parser.add_argument("--loao_smoke_objective_contract", default=None)
    parser.add_argument(
        "--loao_smoke_objective_contract_sha256", default=None
    )
    parser.add_argument("--loao_smoke_reward_min", type=float, default=None)
    parser.add_argument("--loao_smoke_reward_max", type=float, default=None)
    parser.add_argument("--loao_smoke_kl_min", type=float, default=None)
    parser.add_argument("--loao_smoke_kl_max", type=float, default=None)
    parser.add_argument("--loao_step1_reference_reward_mean", type=float, default=None)
    parser.add_argument(
        "--loao_step1_reference_reward_tolerance", type=float, default=0.0
    )
    parser.add_argument("--loao_step1_reference_kl_per_token", type=float, default=None)
    parser.add_argument(
        "--loao_step1_reference_kl_tolerance", type=float, default=0.0
    )
    # behavior-shaped reward (post-SFT session GRPO; see compute_episode_rewards)
    parser.add_argument(
        "--reward_form", choices=["multiplicative", "additive_behavior"],
        default="multiplicative",
        help="additive_behavior = mean_F1 minus truncation/duplicate/no-EOS/"
             "length penalties (QA accuracy stays the dominant term). NOTE: "
             "length_penalty is multiplied by F1 in the legacy form but is an "
             "ABSOLUTE subtraction here — use a smaller value (e.g. 0.05).",
    )
    parser.add_argument("--truncation_penalty", type=float, default=0.1)
    parser.add_argument("--duplicate_penalty", type=float, default=0.1)
    parser.add_argument("--no_eos_penalty", type=float, default=0.05)
    parser.add_argument(
        "--wording_penalty", type=float, default=0.0,
        help="Additive penalty * (1 - name_coverage): rewards preserving the "
             "session's capitalized name spans verbatim in record texts "
             "(anti synonym-drift / TTL). 0.0 = legacy reward.")
    parser.add_argument(
        "--name_targets_source", choices=["segment", "gold", "union"], default="segment",
        help="Where wording-penalty name targets come from: segment = capitalized "
             "spans of the incoming session text (heuristic); gold = spans of the "
             "episode's train-split gold answers (exact; reward-only, no policy-"
             "input leakage); union = both.")
    parser.add_argument(
        "--category_balance_weight", type=float, default=0.0,
        help="lambda: qa term = (1-lambda)*micro_F1 + lambda*macro_category_F1. "
             "0.0 = legacy (pure micro).")
    parser.add_argument(
        "--phantom_image_penalty", type=float, default=0.05,
        help="penalty on the fraction of generated image refs whose img_id/"
             "path do not exist in the session or shown related memories "
             "(the SFT policy fabricates incrementing img ids).",
    )
    # ---- OPTIONAL rounding retrieval inside the reward (2026-09-19; default off = unchanged) --
    parser.add_argument("--rounding_retrieval", action="store_true",
                        help="answer the reward QAs with run_bench's rounding retrieval (round grouping + "
                             "bank-wide image join) instead of the default record-level recall; use it "
                             "when the evaluation also runs with --rounding_retrieval")
    parser.add_argument("--rounding_topk", type=int, default=0, help="rounds kept; 0 = 10 (run_bench default)")
    parser.add_argument("--rounding_candidate_topk", type=int, default=0, help="record candidates; 0 = 3 x topk")
    parser.add_argument("--rounding_no_image_join", action="store_true")
    # ---- reward version switch -----------------------------------------------------------
    # r3 = everything above (the reward used by the paper).
    # r4 = r3 + lambda_g * visual grounding + lambda_c * image contrast, both scored by a
    #      frozen VLM judge (train_memr1/image_rewards_r4.py). Text-only episodes are identical
    #      under r3 and r4.
    parser.add_argument("--reward_version", choices=["r3", "r4"], default="r3")
    parser.add_argument("--r4_lambda_ground", type=float, default=0.2)
    parser.add_argument("--r4_lambda_contrast", type=float, default=0.2)
    parser.add_argument("--r4_judge_backend", choices=["gemini", "ollama"], default="gemini",
                        help="frozen VLM judge. gemini = Vertex express REST (GEMINI_API_KEY or "
                             "~/.gemini_api_key), parallel calls; ollama = a local Ollama vision model")
    parser.add_argument("--r4_judge_model", default="",
                        help="judge model; empty = gemini-3.1-pro-preview (gemini) / --answerer_model_name (ollama)")
    parser.add_argument("--r4_judge_thinking", choices=["off", "low", "medium", "high"], default="low",
                        help="gemini judge reasoning level (low ~4 s/call, off ~3 s/call)")
    parser.add_argument("--r4_judge_workers", type=int, default=8,
                        help="parallel judge calls per episode (gemini only; an Ollama sidecar is serial)")
    parser.add_argument("--r4_judge_base_url", default="",
                        help="ollama backend only: endpoint; empty = --answerer_base_url")
    parser.add_argument("--r4_judge_image_max_pixels", type=int, default=1003520)
    parser.add_argument("--r4_max_image_memories", type=int, default=12,
                        help="image memories judged per rollout (cost cap); the rest are skipped and logged")
    # training-rollout loop guard (session mode): per-row duplicate/op-cap stop;
    # replaces the balanced-JSON batch stop so EOS behavior is observed.
    parser.add_argument("--no_loop_guard", action="store_true")
    parser.add_argument("--loop_guard_dup_stop", type=int, default=2)
    parser.add_argument("--loop_guard_op_cap", type=int, default=48)
    parser.add_argument(
        "--prefix_refresh", choices=["epoch", "per_episode"], default="epoch",
        help="greedy_manager prefixes: 'epoch' rolls the current policy over "
             "each dialogue ONCE per epoch and reuses the snapshots (one greedy "
             "generation per session); 'per_episode' rebuilds the prefix from "
             "scratch for every episode (original, quadratic in sessions).",
    )
    # GRPO / optimization
    parser.add_argument("--num_train_epochs", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.02)        # KL-to-base
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--episodes_per_step", type=int, default=8,
        help="GRPO groups (episodes) accumulated per optimizer step. >1 cuts the "
             "batch=1 gradient noise that stalled earlier runs.",
    )
    parser.add_argument(
        "--ddp", action="store_true",
        help="Synchronous multi-rank GRPO. One rank owns one complete G-rollout "
             "episode group; eight ranks jointly preserve global episodes_per_step=8.",
    )
    parser.add_argument("--ddp_expected_world_size", type=int, default=8)
    parser.add_argument("--ddp_gpus_per_rank", type=int, default=2)
    parser.add_argument("--ddp_global_episodes_per_step", type=int, default=8)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    # LoRA
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)  # see docstring
    parser.add_argument(
        "--lora_target_modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    # answerer
    parser.add_argument("--answerer_model_name", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument(
        "--answerer_backend",
        choices=["local", "ollama", "vllm-openai"],
        default="local",
        help="local/ollama preserve historical paths. vllm-openai is the "
             "fail-closed P-step scorer transport to a standard vLLM OpenAI server.",
    )
    parser.add_argument("--answerer_base_url", default="http://127.0.0.1:11434")
    parser.add_argument("--answerer_think", choices=["off", "on"], default="off",
                        help="Ollama thinking mode for the reward answerer (off is ~5x faster).")
    parser.add_argument("--answerer_num_ctx", type=int, default=32768)
    parser.add_argument("--answerer_max_tokens", type=int, default=None,
                        help="num_predict (default 256 think-off / 4096 think-on).")
    parser.add_argument("--answerer_image_max_pixels", type=int, default=1280 * 28 * 28)
    parser.add_argument("--answerer_timeout", type=float, default=600.0)
    parser.add_argument("--truncation_tokenizer", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--reward-gme-sidecar-base-url", default=None)
    parser.add_argument("--reward-gme-sidecar-receipt", default=None)
    parser.add_argument("--reward-gme-overlay-manifest", default=None)
    parser.add_argument("--reward-gme-overlay-manifest-sha256", default=None)
    parser.add_argument("--reward-gme-sidecar-gpu-selector", default=None)
    parser.add_argument("--reward-gme-expected-slurm-job-id", default=None)
    parser.add_argument("--reward-gme-expected-host", default=None)
    parser.add_argument("--reward-gme-expected-rank", type=int, default=None)
    parser.add_argument(
        "--reward-gme-expected-scheduler-procid", type=int, default=None,
        help="Truthful Slurm task identity when a smoke maps logical service "
             "index/port 0 onto a distinct scheduler task. Formal DDP requires "
             "this to equal the policy/service rank.",
    )
    parser.add_argument("--reward-gme-expected-port", type=int, default=None)
    parser.add_argument("--reward-gme-remote-transport-authorization", default=None)
    parser.add_argument(
        "--reward-gme-remote-transport-authorization-sha256", default=None
    )
    parser.add_argument(
        "--require-gme451-sidecar-binding",
        action="store_true",
        help="Fail closed unless record-level reward retrieval uses the exact "
             "live pinned Transformers-4.51.3 GME sidecar.",
    )
    parser.add_argument(
        "--reward-scorer-manifest",
        default=None,
        help="Final reward_scorer_frontier.json selected by H-step. When set, "
             "P-step fails closed unless backend/model/provenance match its "
             "actual BF16-vLLM or dec52-Q4 winner. Historical launches may omit it.",
    )
    parser.add_argument(
        "--reward-scorer-model-artifact",
        default=None,
        help="Required only when the selected winner is exact dec52/Q4: path to "
             "the sealed sha256-dec52... Ollama blob. Its launcher re-hashes it.",
    )
    parser.add_argument(
        "--reward-scorer-server-receipt",
        default=None,
        help="READY receipt emitted by the selected scorer launcher. Required "
             "with --reward-scorer-manifest and bound to the exact live endpoint.",
    )
    parser.add_argument("--reward-scorer-client-base-url", default=None)
    parser.add_argument("--reward-scorer-client-proxy-receipt", default=None)
    parser.add_argument("--reward-scorer-expected-slurm-job-id", default=None)
    parser.add_argument("--reward-scorer-expected-host", default=None)
    parser.add_argument("--reward-scorer-expected-rank", type=int, default=None)
    parser.add_argument("--reward-scorer-expected-port", type=int, default=None)
    parser.add_argument(
        "--reward-scorer-model-integrity-manifest-sha256", default=None
    )
    parser.add_argument(
        "--reward-scorer-manifest-sha256",
        default=None,
        help="Optional exact manifest digest, so a later manifest cannot be "
             "substituted for the one the run was launched with.",
    )
    parser.add_argument(
        "--require-bf16-reward-scorer-binding",
        action="store_true",
        help="Fail closed unless manifest, exact SHA, READY server receipt, and "
             "the BF16 vLLM strict profile are all present. Required by every "
             "official Line-1 P-step launcher; historical launches omit it.",
    )
    parser.add_argument("--manager-only-p-step-authorization", default=None)
    parser.add_argument("--manager-only-p-step-authorization-sha256", default=None)
    parser.add_argument("--manager-only-p-step-integration-commit", default=None)
    parser.add_argument(
        "--require-manager-only-p-step-binding",
        action="store_true",
        help="Require the exact sealed manager-only winner and frozen P-step recipe.",
    )
    # bookkeeping
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=20)
    parser.add_argument(
        "--checkpoint-milestones",
        default=None,
        help="Comma-separated cumulative optimizer steps to checkpoint. The last "
             "entry must equal --max_optimizer_steps and is saved by the terminal "
             "checkpoint path. Use --save_steps 0 with this option.",
    )
    parser.add_argument(
        "--epoch-end-checkpoint-only",
        action="store_true",
        help="Create exactly one checkpoint after the sole training epoch.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--frozen-prefix-bank-manifest",
        default=None,
        help="Read-only hash-bound exact80 bank; no prefix generation is reachable.",
    )
    parser.add_argument("--vllm-rollout-pool-manifest", default=None)
    parser.add_argument(
        "--vllm-prefix-epoch-steps",
        type=int,
        default=None,
        help="Long-run vLLM mode: resample this many full world-8 episode batches "
             "per prefix epoch and rebuild their greedy prefix bank from the "
             "latest synchronized policy. Historical exact-10 runs leave this unset.",
    )
    parser.add_argument(
        "--vllm-dynamic-prefix-cache-dir",
        default=None,
        help="Required with --vllm-prefix-epoch-steps; stores one sealed prefix bank "
             "and schedule receipt per prefix epoch.",
    )
    parser.add_argument(
        "--prefix-refresh-milestones",
        default=None,
        help="Comma-separated cumulative optimizer steps at which to rebuild a "
             "full-dataset prefix bank. Between milestones, resampled batches "
             "reuse that sealed bank instead of regenerating prefixes.",
    )
    parser.add_argument("--optimizer-steps", type=int, default=None)
    parser.add_argument("--retained-harness-commit", default=None)
    parser.add_argument("--prefix-initializer-adapter-sha256", default=None)
    parser.add_argument("--prefix-tokenizer-sha256", default=None)
    parser.add_argument("--exact10-schedule-sha256", default=None)
    parser.add_argument("--smoke", action="store_true",
                        help="Run a few episodes for 1 epoch and exit.")
    parser.add_argument(
        "--smoke_episodes",
        type=int,
        default=3,
        help="Number of episodes used with --smoke (default: 3). Hierarchical "
             "credit smoke runs preferentially select episodes that include "
             "retention QA so the conversation-level path is exercised.",
    )
    parser.add_argument("--max_episodes", type=int, default=None)
    parser.add_argument(
        "--max_optimizer_steps",
        type=int,
        default=None,
        help="Fail-closed early stop after this many completed optimizer steps. "
             "The complete episode file is still loaded and shuffled, preserving "
             "the full-dataset schedule prefix.",
    )
    parser.add_argument(
        "--optimizer-step-offset",
        type=int,
        default=0,
        help="Cumulative optimizer steps already applied by the initializer "
             "adapter. Policy weights and deterministic schedule identity resume; "
             "optimizer moments are intentionally re-created.",
    )
    args = parser.parse_args()
    args._manager_only_p_step_binding = None
    args._reward_gme_sidecar_binding = None
    args._prefix_cache_binding = None
    args._prefix_cache_source_reuse_receipt = None
    args._prefix_cache_target_indices = None
    args._prefix_cache_expected_keys = None
    try:
        args._checkpoint_milestones = parse_checkpoint_milestones(
            args.checkpoint_milestones,
            max_optimizer_steps=args.max_optimizer_steps,
        )
        args._prefix_refresh_milestones = parse_prefix_refresh_milestones(
            args.prefix_refresh_milestones,
            optimizer_step_offset=args.optimizer_step_offset,
            max_optimizer_steps=args.max_optimizer_steps,
        )
    except ValueError as error:
        parser.error(str(error))
    cache_input_fields = (args.prefix_cache_input, args.prefix_cache_manifest_input)
    cache_output_fields = (args.prefix_cache_output, args.prefix_cache_manifest_output)
    if any(cache_input_fields) and not all(cache_input_fields):
        parser.error("prefix cache input and manifest must be supplied together")
    if any(cache_output_fields) and not all(cache_output_fields):
        parser.error("prefix cache output and manifest must be supplied together")
    if all(cache_input_fields) and all(cache_output_fields):
        parser.error("prefix cache cannot be loaded and created in one run")
    source_reuse_fields = (
        args.prefix_cache_reuse_source_code_root,
        args.prefix_cache_reuse_source_commit,
        args.prefix_cache_reuse_source_tree,
    )
    if any(source_reuse_fields) and not all(source_reuse_fields):
        parser.error("prefix-cache source reuse requires root, commit, and tree")
    if all(source_reuse_fields) and not all(cache_input_fields):
        parser.error("prefix-cache source reuse is valid only for cache input")
    if any(cache_input_fields + cache_output_fields) and (
        not args.prefix_cache_schedule_sha256
        or len(args.prefix_cache_schedule_sha256) != 64
    ):
        parser.error("prefix cache requires the exact short-schedule SHA256")
    if any(cache_input_fields + cache_output_fields) and not (
        args.prefix_cache_raw_inputs_manifest
        and args.prefix_cache_raw_inputs_manifest_sha256
        and len(args.prefix_cache_raw_inputs_manifest_sha256) == 64
    ):
        parser.error("prefix cache requires the sealed raw-input manifest and SHA256")
    if args.prefix_cache_target_schedule_manifest and not any(
        cache_input_fields + cache_output_fields
    ):
        parser.error("prefix target schedule requires prefix cache input or output")
    if (
        args.prefix_cache_target_schedule_manifest
        and (args.max_optimizer_steps is None or args.max_optimizer_steps < 1)
    ):
        parser.error("prefix target schedule requires positive --max_optimizer_steps")
    dynamic_vllm_prefixes = args.vllm_prefix_epoch_steps is not None
    if dynamic_vllm_prefixes:
        if args.vllm_prefix_epoch_steps < 1:
            parser.error("--vllm-prefix-epoch-steps must be positive")
        if not args.vllm_dynamic_prefix_cache_dir:
            parser.error(
                "--vllm-prefix-epoch-steps requires --vllm-dynamic-prefix-cache-dir"
            )
        if any(cache_input_fields + cache_output_fields) or (
            args.prefix_cache_target_schedule_manifest
            or args.prefix_cache_schedule_sha256
            or args.prefix_cache_raw_inputs_manifest
            or args.prefix_cache_raw_inputs_manifest_sha256
        ):
            parser.error(
                "dynamic vLLM prefix epochs cannot be combined with the historical "
                "single-epoch prefix-cache contract"
            )
        if not args.vllm_rollout_pool_manifest:
            parser.error("dynamic vLLM prefix epochs require a rollout pool")
        if args.max_optimizer_steps is None:
            parser.error("dynamic vLLM prefix epochs require --max_optimizer_steps")
        if args.prefix_policy != "greedy_manager" or args.prefix_refresh != "epoch":
            parser.error(
                "dynamic vLLM prefix epochs require greedy_manager/epoch prefixes"
            )
    elif args.vllm_dynamic_prefix_cache_dir:
        parser.error(
            "--vllm-dynamic-prefix-cache-dir requires --vllm-prefix-epoch-steps"
        )
    elif args._prefix_refresh_milestones:
        parser.error(
            "--prefix-refresh-milestones requires dynamic vLLM prefix epochs"
        )
    manager_binding_fields = (
        args.manager_only_p_step_authorization,
        args.manager_only_p_step_authorization_sha256,
        args.manager_only_p_step_integration_commit,
    )
    if args.require_manager_only_p_step_binding and not all(manager_binding_fields):
        parser.error(
            "--require-manager-only-p-step-binding requires authorization, exact "
            "authorization SHA256, and exact integration commit"
        )
    if not args.manager_only_p_step_authorization and any(manager_binding_fields[1:]):
        parser.error("manager-only P-step binding fields require their authorization")
    if args.manager_only_p_step_authorization:
        from manager_only_p_step_contract import (
            ManagerOnlyPStepContractError,
            validate_manager_only_p_step_authorization,
        )

        try:
            args._manager_only_p_step_binding = (
                validate_manager_only_p_step_authorization(
                    args.manager_only_p_step_authorization,
                    expected_sha256=args.manager_only_p_step_authorization_sha256,
                    expected_integration_commit=args.manager_only_p_step_integration_commit,
                )
            )
        except ManagerOnlyPStepContractError as error:
            parser.error(str(error))
    if args.require_manager_only_p_step_binding:
        if not args.require_bf16_reward_scorer_binding:
            parser.error("manager-only P-step requires BF16 scorer binding")
        if not args.require_gme451_sidecar_binding:
            parser.error("manager-only P-step requires pinned GME 4.51 sidecar binding")
        if not args.ddp or args.ddp_expected_world_size != 8:
            parser.error("manager-only P-step requires DDP world8")
        if args.num_generations != 8 or args.episodes_per_step != 8:
            parser.error("manager-only P-step requires G=8/global groups=8")
        if args.num_train_epochs != 1:
            parser.error("manager-only P-step authorizes exactly one epoch")
        if not args.epoch_end_checkpoint_only or args.save_steps != 0:
            parser.error(
                "manager-only P-step requires --epoch-end-checkpoint-only --save_steps 0"
            )
        if args.rounding_retrieval:
            parser.error("manager-only P-step reward read is frozen record-level Top-10")
    gme_sidecar_fields = (
        args.reward_gme_sidecar_base_url,
        args.reward_gme_sidecar_receipt,
        args.reward_gme_overlay_manifest,
        args.reward_gme_overlay_manifest_sha256,
        args.reward_gme_sidecar_gpu_selector,
    )
    gme_remote_fields = (
        args.reward_gme_remote_transport_authorization,
        args.reward_gme_remote_transport_authorization_sha256,
        args.reward_gme_expected_slurm_job_id,
        args.reward_gme_expected_host,
        args.reward_gme_expected_rank,
        args.reward_gme_expected_port,
    )
    if any(value is not None for value in gme_remote_fields) and not all(
        value is not None for value in gme_remote_fields
    ):
        parser.error("remote GME transport/scheduler binding fields must be supplied together")
    if args.require_gme451_sidecar_binding and not all(gme_sidecar_fields):
        parser.error(
            "--require-gme451-sidecar-binding requires base URL, receipt, overlay "
            "manifest, exact overlay SHA256, and GPU selector"
        )
    if any(gme_sidecar_fields) and not all(gme_sidecar_fields):
        parser.error("GME sidecar binding fields must be supplied together")
    remote_transport_fields = (
        args.reward_gme_remote_transport_authorization,
        args.reward_gme_remote_transport_authorization_sha256,
    )
    if any(remote_transport_fields) and not all(remote_transport_fields):
        parser.error("GME remote-transport authorization fields must be supplied together")
    if all(gme_sidecar_fields):
        from gme_sidecar_contract import (
            GME451SidecarContractError,
            validate_overlay_manifest,
            validate_remote_transport_authorization,
            validate_server_receipt,
        )

        try:
            overlay_binding = validate_overlay_manifest(
                args.reward_gme_overlay_manifest,
                expected_sha256=args.reward_gme_overlay_manifest_sha256,
                expected_model_path=os.environ.get("MEMENGINE_GME_PATH"),
                verify_model_files=False,
            )
            remote_transport_binding = None
            if all(remote_transport_fields):
                remote_transport_binding = validate_remote_transport_authorization(
                    args.reward_gme_remote_transport_authorization,
                    expected_sha256=(
                        args.reward_gme_remote_transport_authorization_sha256
                    ),
                )
                if os.environ.get(
                    "MEMENGINE_GME_REMOTE_TRANSPORT_AUTHORIZATION_SHA256"
                ) != remote_transport_binding["manifest_sha256"]:
                    raise GME451SidecarContractError(
                        "GME remote-transport environment binding mismatch"
                    )
            args._reward_gme_sidecar_binding = validate_server_receipt(
                args.reward_gme_sidecar_receipt,
                overlay_binding=overlay_binding,
                expected_base_url=args.reward_gme_sidecar_base_url,
                expected_gpu_selector=args.reward_gme_sidecar_gpu_selector,
                require_live_health=True,
                remote_transport_binding=remote_transport_binding,
                expected_slurm_job_id=args.reward_gme_expected_slurm_job_id,
                expected_host=args.reward_gme_expected_host,
                expected_rank=(
                    args.reward_gme_expected_scheduler_procid
                    if args.reward_gme_expected_scheduler_procid is not None
                    else args.reward_gme_expected_rank
                ),
                expected_port=args.reward_gme_expected_port,
            )
        except GME451SidecarContractError as error:
            parser.error(str(error))
    if args.epoch_end_checkpoint_only:
        if (
            args.num_train_epochs != 1
            or args.save_steps != 0
            or args._checkpoint_milestones
        ):
            parser.error("epoch-end-only requires one epoch and --save_steps 0")
    elif args._checkpoint_milestones:
        if args.save_steps != 0:
            parser.error(
                "explicit checkpoint milestones require --save_steps 0"
            )
    elif args.save_steps < 1:
        parser.error("--save_steps must be positive unless epoch-end-only is enabled")
    args._reward_scorer_binding = None
    if args.require_bf16_reward_scorer_binding and not (
        args.reward_scorer_manifest
        and args.reward_scorer_manifest_sha256
        and args.reward_scorer_server_receipt
    ):
        parser.error(
            "--require-bf16-reward-scorer-binding requires manifest, exact "
            "manifest SHA256, and server receipt"
        )
    if not args.reward_scorer_manifest and any(
        (
            args.reward_scorer_manifest_sha256,
            args.reward_scorer_server_receipt,
            args.reward_scorer_model_artifact,
        )
    ):
        parser.error("reward-scorer SHA/receipt/model artifact requires its manifest")
    if args.reward_scorer_manifest:
        from reward_scorer_contract import (
            RewardScorerContractError,
            validate_authenticated_remote_reward_scorer_receipt,
            validate_reward_scorer_manifest,
            validate_reward_scorer_client_proxy_receipt,
            validate_reward_scorer_server_receipt,
        )

        try:
            args._reward_scorer_binding = validate_reward_scorer_manifest(
                args.reward_scorer_manifest,
                answerer_backend=args.answerer_backend,
                answerer_model_name=args.answerer_model_name,
                answerer_think=args.answerer_think,
                answerer_num_ctx=args.answerer_num_ctx,
                answerer_max_tokens=args.answerer_max_tokens,
                answerer_image_max_pixels=args.answerer_image_max_pixels,
                seed=args.seed,
                answerer_artifact_path=args.reward_scorer_model_artifact,
                expected_manifest_sha256=args.reward_scorer_manifest_sha256,
            )
            if not args.reward_scorer_server_receipt:
                raise RewardScorerContractError(
                    "selected-scorer P-step requires --reward-scorer-server-receipt"
                )
            args._reward_scorer_binding["server"] = (
                validate_reward_scorer_server_receipt(
                    args._reward_scorer_binding,
                    args.reward_scorer_server_receipt,
                    answerer_base_url=args.answerer_base_url,
                )
            )
            proxy_fields = (
                args.reward_scorer_client_base_url,
                args.reward_scorer_client_proxy_receipt,
                args.reward_scorer_model_integrity_manifest_sha256,
            )
            if any(proxy_fields) and not all(proxy_fields):
                raise RewardScorerContractError(
                    "authenticated remote scorer requires client base URL, proxy "
                    "receipt, and exact model-integrity manifest SHA"
                )
            if all(proxy_fields):
                args._reward_scorer_binding["authenticated_remote_server"] = (
                    validate_authenticated_remote_reward_scorer_receipt(
                        args.reward_scorer_server_receipt,
                        expected_model_integrity_manifest_sha256=(
                            args.reward_scorer_model_integrity_manifest_sha256
                        ),
                        expected_slurm_job_id=(
                            args.reward_scorer_expected_slurm_job_id
                        ),
                        expected_host=args.reward_scorer_expected_host,
                        expected_rank=args.reward_scorer_expected_rank,
                        expected_port=args.reward_scorer_expected_port,
                    )
                )
                args._reward_scorer_binding["client_proxy"] = (
                    validate_reward_scorer_client_proxy_receipt(
                        args.reward_scorer_client_proxy_receipt,
                        upstream_receipt_path=args.reward_scorer_server_receipt,
                        expected_client_base_url=args.reward_scorer_client_base_url,
                        expected_model_integrity_manifest_sha256=(
                            args.reward_scorer_model_integrity_manifest_sha256
                        ),
                        require_live_health=True,
                    )
                )
                args.answerer_base_url = args.reward_scorer_client_base_url
        except RewardScorerContractError as error:
            parser.error(str(error))
        selected_profile = args._reward_scorer_binding["selected_profile"]
        if (
            args.require_bf16_reward_scorer_binding
            and selected_profile != "bf16-vllm-strict"
        ):
            parser.error(
                "official Line-1 P-step requires the BF16 vLLM strict scorer; "
                f"refusing {selected_profile}"
            )
        if selected_profile == "bf16-vllm-strict" and (
            "ollama" in str(args.answerer_base_url).lower()
            or ":11434" in str(args.answerer_base_url)
        ):
            parser.error(
                "selected BF16 scorer forbids Ollama endpoints; provide the "
                "standard vLLM OpenAI /v1 base URL"
            )
        if (
            selected_profile == "bf16-vllm-strict"
            and args.reward_version == "r4"
            and args.r4_judge_backend == "ollama"
        ):
            parser.error("selected BF16 scorer forbids the Ollama r4 judge backend")
    if args.ddp:
        if args.ddp_expected_world_size != 8 or args.ddp_global_episodes_per_step != 8:
            parser.error("formal DDP is sealed to world=8 and global episodes_per_step=8")
        if args.episodes_per_step != 8:
            parser.error("DDP preserves the recipe contract --episodes_per_step 8")
        if args.ddp_gpus_per_rank not in {1, 2}:
            parser.error("formal DDP requires one or two visible policy GPUs per rank")
        if args.granularity not in {"session", "chunked_session"} \
                or args.num_generations != 8:
            parser.error(
                "formal DDP requires session/chunked_session granularity and G=8"
            )
    args.prefix_policy, smoke_prefix_overridden = resolve_smoke_prefix_policy(
        args.prefix_policy,
        smoke=args.smoke,
        credit_assignment=args.credit_assignment,
    )
    if smoke_prefix_overridden:
        print(
            "[train] hierarchical mechanics smoke overrides greedy_manager "
            "prefix with blind_add; formal non-smoke runs are unchanged",
            flush=True,
        )
    credit_weights = (
        args.credit_session_weight,
        args.credit_action_weight,
        args.credit_conversation_weight,
    )
    if any(weight < 0 for weight in credit_weights) or not math.isclose(
        sum(credit_weights), 1.0, rel_tol=0, abs_tol=1e-6
    ):
        parser.error(f"credit weights must be nonnegative and sum to 1, got {credit_weights}")
    v3_credit_weights = (
        args.v3_session_weight,
        args.v3_content_weight,
        args.v3_conversation_weight,
        args.v3_decision_weight,
    )
    if any(weight < 0 for weight in v3_credit_weights) or not math.isclose(
        sum(v3_credit_weights), 1.0, rel_tol=0, abs_tol=1e-6
    ):
        parser.error(
            f"V3 credit weights must be nonnegative and sum to 1, got {v3_credit_weights}"
        )
    if args.credit_assignment == "hierarchical_v3" and args.granularity != "session":
        parser.error("hierarchical_v3 requires --granularity session")
    if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS:
        if args.granularity not in {"session", "chunked_session"}:
            parser.error(
                "LOAO credit requires --granularity session or chunked_session"
            )
        if (
            args.credit_assignment in FINAL_STATE_ANCHORED_LOAO_ASSIGNMENTS
            and args.granularity != "session"
        ):
            parser.error(
                f"{args.credit_assignment} requires --granularity session"
            )
        if args.difference_diagnostic:
            parser.error(
                "LOAO credit owns its gradient-bearing intervention path; "
                "do not combine it with the logging-only diagnostic"
            )
        if args.loao_max_ablations_per_rollout < 1:
            parser.error("LOAO max ablations must be positive")
        if args.loao_max_answer_qa_calls_per_rollout < 1:
            parser.error("LOAO max answer-QA calls must be positive")
        if not 1 <= args.loao_max_coalition_answer_qa_calls_per_rollout <= 16:
            parser.error("coalition answer-QA calls must be in [1, 16]")
        if (
            args.credit_assignment == PROVENANCE_COALITION_CREDIT_ASSIGNMENT
            and args.loao_max_ablations_per_rollout > 4
        ):
            parser.error(
                "provenance-coalition credit supports at most four singleton "
                "actions per rollout"
            )
        if args.credit_assignment == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT:
            if (
                args.loao_max_ablations_per_rollout != 4
                or args.loao_max_answer_qa_calls_per_rollout != 16
                or args.loao_max_ordered_prefix_scorer_calls_per_rollout != 4
                or args.loao_max_ordered_prefix_answer_qa_calls_per_rollout != 64
            ):
                parser.error(
                    "ordered-prefix credit requires singleton budgets 4/16 and "
                    "additional path budgets 4/64"
                )
            if not (
                args.reward_scorer_manifest_sha256
                and args.reward_scorer_model_integrity_manifest_sha256
            ):
                parser.error(
                    "ordered-prefix cache identity requires exact scorer manifest "
                    "and model-integrity SHA-256 values"
                )
        if (
            args.credit_assignment
            == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
            and (
                args.loao_max_ablations_per_rollout != 4
                or args.loao_max_answer_qa_calls_per_rollout != 16
            )
        ):
            parser.error(
                "state-transition trunk/branch credit requires the exact Round-09 "
                "base singleton budgets 4/16; its additive trunk budget is fixed "
                "separately at 1 scorer/16 answer-QA calls"
            )
        if args.loao_min_scored_actions < 1:
            parser.error("LOAO min scored actions must be positive")
        if not 0.0 <= args.loao_min_scored_fraction <= 1.0:
            parser.error("LOAO min scored fraction must be in [0, 1]")
        if not math.isfinite(args.loao_adv_clip) or args.loao_adv_clip <= 0:
            parser.error("LOAO advantage clip must be finite and positive")
        if not math.isfinite(args.loao_zero_var_eps) or args.loao_zero_var_eps <= 0:
            parser.error("LOAO zero-variance epsilon must be finite and positive")
        for name, value in (
            ("active group", args.loao_activation_min_active_group_fraction),
            ("scored action", args.loao_activation_min_scored_action_fraction),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                parser.error(f"LOAO activation {name} fraction must be in [0, 1]")
        if args.loao_activation_min_credit_pairs < 1:
            parser.error("LOAO activation minimum credit pairs must be positive")
        if (
            not math.isfinite(args.loao_activation_min_pg_abs_mass)
            or args.loao_activation_min_pg_abs_mass < 0
        ):
            parser.error("LOAO activation minimum PG mass must be finite and nonnegative")
        if (
            not math.isfinite(args.loao_activation_max_token_mass_residual)
            or args.loao_activation_max_token_mass_residual < 0
        ):
            parser.error("LOAO activation mass residual must be finite and nonnegative")
        for name, reference, tolerance in (
            (
                "reward",
                args.loao_step1_reference_reward_mean,
                args.loao_step1_reference_reward_tolerance,
            ),
            (
                "KL",
                args.loao_step1_reference_kl_per_token,
                args.loao_step1_reference_kl_tolerance,
            ),
        ):
            if reference is not None and not math.isfinite(reference):
                parser.error(f"LOAO step-1 {name} reference must be finite")
            if not math.isfinite(tolerance) or tolerance < 0:
                parser.error(f"LOAO step-1 {name} tolerance must be nonnegative")
        if args.loao_prelaunch_smoke_dry_run:
            if args.ddp or args.max_optimizer_steps != 10:
                parser.error(
                    "LOAO prelaunch smoke requires non-DDP and the sealed "
                    "--max_optimizer_steps 10 schedule identity"
                )
            if not (
                args.loao_smoke_reference_rank_log
                and args.loao_smoke_reference_rank_log_first_line_sha256
                and len(args.loao_smoke_reference_rank_log_first_line_sha256) == 64
            ):
                parser.error("LOAO prelaunch smoke requires SHA-bound rank reference")
            if not (
                args.loao_smoke_objective_contract
                and args.loao_smoke_objective_contract_sha256
                and len(args.loao_smoke_objective_contract_sha256) == 64
            ):
                parser.error(
                    "LOAO prelaunch smoke requires a SHA-bound objective contract"
                )
            smoke_bounds = (
                args.loao_smoke_reward_min,
                args.loao_smoke_reward_max,
                args.loao_smoke_kl_min,
                args.loao_smoke_kl_max,
            )
            if any(value is None or not math.isfinite(value) for value in smoke_bounds):
                parser.error("LOAO prelaunch smoke requires finite live metric bounds")
            if not (
                args.loao_smoke_reward_min == 0.0
                and args.loao_smoke_reward_max == 1.0
                and args.loao_smoke_kl_min == 0.0
                and args.loao_smoke_kl_max == 0.01
            ):
                parser.error("LOAO prelaunch smoke live metric bounds differ from seal")
        elif not args.ddp or (
            args.max_optimizer_steps != 10 and not dynamic_vllm_prefixes
        ):
            parser.error(
                "LOAO runs require DDP and either the historical exact-10 "
                "schedule or explicit dynamic vLLM prefix epochs"
            )
        elif any((
            args.loao_smoke_objective_contract,
            args.loao_smoke_objective_contract_sha256,
            args.loao_smoke_reward_min,
            args.loao_smoke_reward_max,
            args.loao_smoke_kl_min,
            args.loao_smoke_kl_max,
        )):
            parser.error("formal LOAO run must not receive smoke-only contracts")
        if args.max_episodes is not None or args.smoke:
            parser.error(
                "LOAO credit must load the complete dataset so its first ten "
                "batches match the sealed full-dataset schedule"
            )
        if (
            not args.prefix_cache_target_schedule_manifest
            and not dynamic_vllm_prefixes
        ):
            parser.error(
                "LOAO credit requires either the sealed exact-80 prefix target "
                "schedule or explicit dynamic vLLM prefix epochs"
            )
        exact_service_fields = (
            args.reward_scorer_expected_slurm_job_id,
            args.reward_scorer_expected_host,
            args.reward_scorer_expected_rank,
            args.reward_scorer_expected_port,
            args.reward_gme_expected_slurm_job_id,
            args.reward_gme_expected_host,
            args.reward_gme_expected_rank,
            args.reward_gme_expected_scheduler_procid,
            args.reward_gme_expected_port,
        )
        if any(value is None for value in exact_service_fields):
            parser.error("LOAO credit requires exact scorer/GME scheduler bindings")
        expected_rank = int(os.environ.get("RANK", "-1"))
        try:
            validate_loao_service_scheduler_binding(
                policy_rank=expected_rank,
                scorer_service_rank=args.reward_scorer_expected_rank,
                scorer_port=args.reward_scorer_expected_port,
                gme_service_rank=args.reward_gme_expected_rank,
                gme_scheduler_procid=args.reward_gme_expected_scheduler_procid,
                gme_port=args.reward_gme_expected_port,
                smoke=args.loao_prelaunch_smoke_dry_run,
            )
        except ValueError as error:
            parser.error(str(error))
    if args.session_chunk_turns < 1:
        parser.error("--session_chunk_turns must be positive")
    if args.max_optimizer_steps is not None and args.max_optimizer_steps < 1:
        parser.error("--max_optimizer_steps must be positive")
    if args.optimizer_step_offset < 0:
        parser.error("--optimizer-step-offset must be nonnegative")
    if args.optimizer_step_offset:
        if args.max_optimizer_steps is None:
            parser.error("--optimizer-step-offset requires --max_optimizer_steps")
        if args.optimizer_step_offset >= args.max_optimizer_steps:
            parser.error(
                "--optimizer-step-offset must be smaller than --max_optimizer_steps"
            )
        if any(
            step <= args.optimizer_step_offset
            for step in args._checkpoint_milestones
        ):
            parser.error(
                "checkpoint milestones must be later than --optimizer-step-offset"
            )
    replay_requested = bool(args.sft_replay_jsonl) or args.sft_replay_fraction != 0.0
    if args.sft_replay_schedule_mode != "legacy_target_bucket" and not replay_requested:
        parser.error("non-default SFT replay schedule mode requires SFT replay")
    if replay_requested:
        if not args.sft_replay_jsonl or not 0.0 < args.sft_replay_fraction < 1.0:
            parser.error(
                "SFT replay requires --sft_replay_jsonl and a fraction strictly in (0, 1)"
            )
        if args.credit_assignment != "hierarchical_v3":
            parser.error("SFT replay is gated to --credit_assignment hierarchical_v3")
        if args.sft_replay_rows_per_step != 2:
            parser.error(
                "the sealed proposal currently requires --sft_replay_rows_per_step 2"
            )
        if not 0.0 <= args.sft_replay_decision_aux_fraction <= 1.0:
            parser.error("SFT replay decision auxiliary fraction must be in [0, 1]")
        if not 0.0 <= args.sft_replay_target_share <= 1.0:
            parser.error("SFT replay target share must be in [0, 1]")
    args._sft_replay_enabled = replay_requested
    args._rl_loss_scale = 1.0 - args.sft_replay_fraction if replay_requested else 1.0
    if args.ddp and replay_requested:
        parser.error("DDP SFT replay is not validated; keep the three RL arms isolated")
    if args.difference_diagnostic:
        if args.credit_assignment != "hierarchical_v3" or args.granularity != "session":
            parser.error("difference diagnostic requires hierarchical_v3 session mode")
        if args.smoke or args.max_episodes is not None:
            parser.error(
                "difference diagnostic owns its fixed subset; do not combine with smoke/max_episodes"
            )
        if args.num_train_epochs != 1 or args.num_generations != 4:
            parser.error("difference diagnostic requires exactly one epoch and G=4")
        if args.difference_diagnostic_episodes != 12:
            parser.error("the sealed diagnostic requires exactly 12 episodes")
        if args.difference_diagnostic_max_ablations != 2:
            parser.error("the sealed diagnostic requires exactly two ablations per rollout")
        if not args.difference_diagnostic_include_retention:
            parser.error(
                "the sealed diagnostic requires balanced current/retention difference scoring"
            )
        if replay_requested:
            parser.error("difference diagnostic must isolate credit and cannot enable SFT replay")

    # Manager prompt version (env MEMORY_R1_MANAGER_PROMPT_VERSION, read when memory_manager is
    # imported). "original" = text-only, unchanged. "pixel_instruction" = OPTIONAL mode: rollouts,
    # the policy log-prob pass and the reference pass all receive the image tensors; supported
    # for the Qwen3.5 policy only, refused (not silently degraded) for any other architecture.
    from memengine.operation import memory_manager as _mm
    _mm.require_pixel_capable(f"train_manager_grpo_episodes with --policy_arch {args.policy_arch}",
                              feeds_pixels=(args.policy_arch == "qwen3_5"))
    args._manager_prompt_version = _mm.MANAGER_PROMPT_VERSION
    if any(cache_input_fields + cache_output_fields):
        if not args.init_adapter_path:
            parser.error("prefix cache requires a sealed initializer adapter")
        prefix_source_episodes = read_episodes_jsonl(args.episodes_jsonl)
        prefix_target = None
        if args.prefix_cache_target_schedule_manifest:
            try:
                prefix_target = load_prefix_target_schedule(
                    args.prefix_cache_target_schedule_manifest,
                    episodes=prefix_source_episodes,
                    expected_schedule_sha256=args.prefix_cache_schedule_sha256,
                    optimizer_steps=args.max_optimizer_steps,
                )
            except (OSError, ValueError, json.JSONDecodeError) as error:
                parser.error(str(error))
            args._prefix_cache_target_indices = list(
                prefix_target["target_indices"]
            )
            prefix_keys = list(prefix_target["ordered_keys"])
        else:
            prefix_keys = [
                (str(row["data_name"]), int(row["start_turn"]))
                for row in prefix_source_episodes
            ]
        args._prefix_cache_expected_keys = list(prefix_keys)
        prefix_keys_sha256 = hashlib.sha256(
            json.dumps(
                sorted(prefix_keys), ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        prefix_key_order_sha256 = hashlib.sha256(
            json.dumps(
                prefix_keys, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        raw_inputs_manifest = os.path.realpath(args.prefix_cache_raw_inputs_manifest)
        if file_sha256(raw_inputs_manifest) != args.prefix_cache_raw_inputs_manifest_sha256:
            parser.error("prefix-cache raw-input manifest SHA mismatch")
        with open(raw_inputs_manifest, "r", encoding="utf-8") as handle:
            raw_inputs_document = json.load(handle)
        raw_semantic_payload = {
            "dialogues": raw_inputs_document.get("dialogues"),
            "files": raw_inputs_document.get("files"),
        }
        raw_semantic_sha256 = hashlib.sha256(
            json.dumps(
                raw_semantic_payload, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if raw_inputs_document.get("semantic_sha256") != raw_semantic_sha256:
            parser.error("prefix-cache raw-input semantic SHA mismatch")
        initializer_files = {}
        for name in (
            "adapter_model.safetensors", "adapter_config.json",
            "tokenizer.json", "tokenizer_config.json",
        ):
            path = os.path.join(args.init_adapter_path, name)
            if not os.path.isfile(path) or os.path.islink(path):
                parser.error(f"prefix-cache initializer artifact missing: {name}")
            initializer_files[name] = {
                "bytes": os.path.getsize(path), "sha256": file_sha256(path),
            }
        initializer_semantic_sha256 = hashlib.sha256(
            json.dumps(
                initializer_files, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        prefix_affecting_files = {
            "episode_rollout": os.path.join(THIS_DIR, "episode_rollout.py"),
            "episode_memory_env": os.path.join(THIS_DIR, "episode_memory_env.py"),
            "memory_ops": os.path.join(THIS_DIR, "memory_ops.py"),
            "run_bench": os.path.join(RUN_DIR, "run_bench.py"),
            "manager_executor": _mm.__file__,
            "multimodal_encoder": os.path.join(
                BENCHMARK_DIR, "memengine/function/MultiModalEncoder.py"
            ),
            "default_manager_answer_setting": os.path.join(
                REPO_ROOT, "experiment_configs/default_manager_answer_setting_v1.json"
            ),
        }
        args._prefix_cache_binding = {
            "schema_version": "learning-harness-prefix-binding-v1",
            "episodes_sha256": file_sha256(args.episodes_jsonl),
            "short_schedule_sha256": args.prefix_cache_schedule_sha256,
            "expected_prefix_key_count": len(prefix_keys),
            "expected_prefix_keys_sha256": prefix_keys_sha256,
            "expected_prefix_key_order_sha256": prefix_key_order_sha256,
            "prefix_target_schedule": (
                {
                    "mode": "exact_consumed_optimizer_schedule",
                    "history_mode": (
                        "complete_raw_dialogue_prefix_from_turn0_through_"
                        "max_selected_start"
                    ),
                    "target_indices_sha256": prefix_target["target_indices_sha256"],
                    "ordered_keys_sha256": prefix_target["ordered_keys_sha256"],
                    "sorted_keys_sha256": prefix_target["sorted_keys_sha256"],
                }
                if prefix_target is not None else {"mode": "all_source_episodes"}
            ),
            "raw_inputs_semantic_sha256": raw_semantic_sha256,
            "initializer_files": initializer_files,
            "initializer_semantic_sha256": initializer_semantic_sha256,
            "base_model_integrity_manifest_sha256": (
                args.reward_scorer_model_integrity_manifest_sha256
            ),
            "manager_prompt_version": _mm.MANAGER_PROMPT_VERSION,
            "manager_prompt_sha256": hashlib.sha256(
                _mm.MANAGER_SYSTEM_PROMPT.encode("utf-8")
            ).hexdigest(),
            "prefix_affecting_code_sha256": {
                name: file_sha256(path)
                for name, path in sorted(prefix_affecting_files.items())
            },
            "prefix_generation_backend": (
                {
                    "name": "vllm-0.23-openai-tp1-continuous",
                    "greedy_temperature": 0.0,
                    "top_p": 1.0,
                    "wrapped_json_check_tokens": 8,
                    "manager_hp_vllm_rollout_sha256": file_sha256(
                        os.path.join(THIS_DIR, "manager_hp_vllm_rollout.py")
                    ),
                    "trainer_orchestration_sha256": file_sha256(__file__),
                }
                if args.vllm_rollout_pool_manifest else {
                    "name": "transformers-generate",
                    "greedy_temperature": 0.0,
                    "wrapped_json_check_tokens": 8,
                }
            ),
            "manager_runtime_environment": {
                "MEMENGINE_ENCODER": os.environ.get("MEMENGINE_ENCODER"),
                "MEMENGINE_GME_BYPASS_VERSION_GUARD": os.environ.get(
                    "MEMENGINE_GME_BYPASS_VERSION_GUARD"
                ),
                "MEMORY_R1_MANAGER_PROMPT_VERSION": os.environ.get(
                    "MEMORY_R1_MANAGER_PROMPT_VERSION"
                ),
                "MEMORY_R1_PROVENANCE_CLOSURE": os.environ.get(
                    "MEMORY_R1_PROVENANCE_CLOSURE"
                ),
                "MEMORY_R1_RECONCILIATION_PACKET": os.environ.get(
                    "MEMORY_R1_RECONCILIATION_PACKET"
                ),
            },
            "runtime_versions": {
                "torch": torch.__version__,
                "transformers": importlib.metadata.version("transformers"),
                "peft": importlib.metadata.version("peft"),
            },
            "gme_overlay_manifest_sha256": args.reward_gme_overlay_manifest_sha256,
            "related_topk": args.related_topk,
            "max_prompt_text_chars": args.max_prompt_text_chars,
            "max_prompt_length": args.max_prompt_length,
            "max_new_tokens": args.max_new_tokens,
            "prefix_policy": args.prefix_policy,
            "prefix_refresh": args.prefix_refresh,
            "seed": args.seed,
        }
        if all(source_reuse_fields):
            try:
                (
                    args._prefix_cache_binding,
                    args._prefix_cache_source_reuse_receipt,
                ) = validate_prefix_cache_source_binding_reuse(
                    cache_path=args.prefix_cache_input,
                    current_binding=args._prefix_cache_binding,
                    source_code_root=args.prefix_cache_reuse_source_code_root,
                    expected_source_commit=args.prefix_cache_reuse_source_commit,
                    expected_source_tree=args.prefix_cache_reuse_source_tree,
                )
            except ValueError as error:
                parser.error(str(error))
    print(f"[train] MANAGER PROMPT VERSION: {_mm.MANAGER_PROMPT_VERSION}")

    init_ddp_if_requested(args)
    torch.manual_seed(args.seed + ddp_rank() * 100003)
    if ddp_rank() == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        if args._manager_only_p_step_binding is not None:
            receipt_path = os.path.join(
                args.output_dir, "manager_only_p_step_binding.json"
            )
            receipt_text = json.dumps(
                args._manager_only_p_step_binding,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ) + "\n"
            if os.path.exists(receipt_path):
                with open(receipt_path, "r", encoding="utf-8") as handle:
                    if handle.read() != receipt_text:
                        raise RuntimeError(
                            "refusing output_dir with a different manager-only binding"
                        )
            else:
                temporary = f"{receipt_path}.tmp.{os.getpid()}"
                with open(temporary, "w", encoding="utf-8") as handle:
                    handle.write(receipt_text)
                os.replace(temporary, receipt_path)
            print("[train] MANAGER-ONLY P-STEP BINDING PASS", flush=True)
        if args._reward_scorer_binding is not None:
            receipt_path = os.path.join(
                args.output_dir, "reward_scorer_binding.json"
            )
            receipt_text = json.dumps(
                args._reward_scorer_binding,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ) + "\n"
            if os.path.exists(receipt_path):
                with open(receipt_path, "r", encoding="utf-8") as handle:
                    if handle.read() != receipt_text:
                        raise RuntimeError(
                            "refusing to reuse output_dir with a different reward scorer binding"
                        )
            else:
                temporary = f"{receipt_path}.tmp.{os.getpid()}"
                with open(temporary, "w", encoding="utf-8") as handle:
                    handle.write(receipt_text)
                os.replace(temporary, receipt_path)
            print(
                "[train] REWARD SCORER BINDING PASS: "
                f"manifest_sha256={args._reward_scorer_binding['manifest_sha256']} "
                f"audit_sha256={args._reward_scorer_binding['selected_audit_sha256']}",
                flush=True,
            )
        if args._reward_gme_sidecar_binding is not None:
            receipt_path = os.path.join(
                args.output_dir, "reward_gme_sidecar_binding.rank0.json"
            )
            persisted_gme_binding = {
                key: value
                for key, value in args._reward_gme_sidecar_binding.items()
                if key != "auth_token"
            }
            receipt_text = json.dumps(
                persisted_gme_binding,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ) + "\n"
            if os.path.exists(receipt_path):
                with open(receipt_path, "r", encoding="utf-8") as handle:
                    if handle.read() != receipt_text:
                        raise RuntimeError(
                            "refusing output_dir with a different GME sidecar binding"
                        )
            else:
                temporary = f"{receipt_path}.tmp.{os.getpid()}"
                with open(temporary, "w", encoding="utf-8") as handle:
                    handle.write(receipt_text)
                os.replace(temporary, receipt_path)
            print(
                "[train] GME 4.51 SIDECAR BINDING PASS: "
                f"overlay={args._reward_gme_sidecar_binding['overlay_manifest_sha256']} "
                f"boot_id={args._reward_gme_sidecar_binding['boot_id']}",
                flush=True,
            )
    if ddp_enabled():
        dist.barrier()

    data_dir = args.data_dir
    if not data_dir:
        for base in (os.path.join(REPO_ROOT, "data"), os.path.join(BENCHMARK_DIR, "data")):
            if os.path.isdir(os.path.join(base, "dialog")):
                data_dir = base
                break

    import run_bench as rb  # noqa: E402
    rb.DATA_DIR = data_dir
    rb.DIALOG_DIR = os.path.join(data_dir, "dialog")
    rb.IMAGE_DIR = os.path.join(data_dir, "image")

    episodes = read_episodes_jsonl(args.episodes_jsonl)
    if args.difference_diagnostic:
        from audit_difference_reward_budget import _diagnostic_subset

        if len(episodes) < args.difference_diagnostic_episodes:
            parser.error("difference diagnostic source has fewer than 12 episodes")
        episodes = _diagnostic_subset(
            episodes, args.difference_diagnostic_episodes
        )
        print(
            "[train] fixed-action difference diagnostic: 12 deterministic "
            "domain-diverse episodes, G=4, max 2 ablations; logging only",
            flush=True,
        )
    elif args.smoke:
        if args.smoke_episodes < 1:
            parser.error("--smoke_episodes must be >= 1")
        if args.credit_assignment in {
            "hierarchical_v1", "hierarchical_v2", "hierarchical_v3"
        }:
            retained = [row for row in episodes if row.get("retention_qa_group")]
            # Keep the smoke representative but cheap: retention-bearing rows
            # are preferred, then the shortest prefix is selected.  File order
            # previously chose a 43-turn prefix and spent ~54 minutes before
            # the first rollout, despite a valid 20-turn retention case.
            candidates = retained or episodes
            episodes = sorted(
                candidates,
                key=lambda row: (
                    int(row.get("num_prefix_turns", 0)),
                    int(row.get("num_turns", 0)),
                    str(row.get("data_name", "")),
                    int(row.get("episode_index", 0)),
                ),
            )[: args.smoke_episodes]
        else:
            episodes = episodes[: args.smoke_episodes]
        args.num_train_epochs = 1
    elif args.max_episodes:
        episodes = episodes[: args.max_episodes]

    # Validate and seal the optional replay schedule before loading a model or
    # occupying GPU memory. Historical/default runs leave both containers empty.
    sft_replay_rows_by_id: Dict[str, Dict[str, Any]] = {}
    sft_replay_schedule: List[Dict[str, Any]] = []
    sft_replay_input_sha256: Optional[str] = None
    sft_replay_schedule_sha256: Optional[str] = None
    sft_replay_unique_scheduled_rows = 0
    if args._sft_replay_enabled:
        from audit_v3_decision_replay_recipe import stable_row_id

        with open(args.sft_replay_jsonl, "r", encoding="utf-8") as handle:
            replay_rows = [json.loads(line) for line in handle if line.strip()]
        if not replay_rows:
            parser.error("SFT replay JSONL is empty")
        for row_index, row in enumerate(replay_rows):
            if not str(row.get("prompt") or "") or not str(row.get("completion") or ""):
                parser.error(f"SFT replay row {row_index} lacks prompt/completion")
            action_field_spans(str(row["completion"]))
            row_id = stable_row_id(row)
            if row_id in sft_replay_rows_by_id:
                parser.error(f"duplicate stable SFT replay row id: {row_id}")
            sft_replay_rows_by_id[row_id] = row
        planned_steps = args.num_train_epochs * math.ceil(
            len(episodes) / max(1, int(args.episodes_per_step))
        )
        sft_replay_input_sha256 = file_sha256(args.sft_replay_jsonl)
        if args.sft_replay_schedule_mode == "v6_sequence":
            from audit_v6_sequence_replay_recipe import PUBLISHED_V6_SHA256

            if sft_replay_input_sha256 != PUBLISHED_V6_SHA256:
                parser.error(
                    "v6_sequence requires the byte-exact published V6 replay: "
                    f"expected {PUBLISHED_V6_SHA256}, got {sft_replay_input_sha256}"
                )
            if planned_steps != 46:
                parser.error(
                    "v6_sequence is sealed for exactly 46 optimizer steps, "
                    f"but this run plans {planned_steps}"
                )
        try:
            sft_replay_schedule = build_sft_replay_schedule(
                replay_rows,
                steps=planned_steps,
                mode=args.sft_replay_schedule_mode,
            )
        except (TypeError, ValueError) as error:
            parser.error(f"invalid SFT replay schedule: {error}")
        scheduled_row_ids = [
            str(item["row_id"])
            for step in sft_replay_schedule
            for item in step["rows"]
        ]
        sft_replay_unique_scheduled_rows = len(set(scheduled_row_ids))
        if args.sft_replay_schedule_mode == "v6_sequence":
            if (
                len(sft_replay_schedule) != 46
                or len(scheduled_row_ids) != 92
                or sft_replay_unique_scheduled_rows != 92
                or any(len(step["rows"]) != 2 for step in sft_replay_schedule)
            ):
                parser.error("v6_sequence schedule failed its sealed 46x2 uniqueness contract")
        schedule_bytes = json.dumps(
            sft_replay_schedule, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        sft_replay_schedule_sha256 = hashlib.sha256(schedule_bytes).hexdigest()
        print(
            f"[train] optional SFT replay preflight: rows={len(replay_rows)} "
            f"schedule_steps={len(sft_replay_schedule)} rows/step=2 "
            f"mode={args.sft_replay_schedule_mode} "
            f"mix={args._rl_loss_scale:.3f}*RL+{args.sft_replay_fraction:.3f}*SFT",
            flush=True,
        )
    print(f"[train] {len(episodes)} episodes, G={args.num_generations}, "
          f"epochs={args.num_train_epochs}")
    if args.credit_assignment in {
        "hierarchical_v1", "hierarchical_v2", "hierarchical_v3",
        *LOAO_CREDIT_ASSIGNMENTS,
    }:
        retained = sum(bool(row.get("retention_qa_group")) for row in episodes)
        reported_weights = (
            v3_credit_weights
            if args.credit_assignment == "hierarchical_v3"
            else credit_weights
        )
        if args.credit_assignment in LOAO_CREDIT_ASSIGNMENTS:
            print(
                f"[train] {args.credit_assignment} action credit enabled: "
                f"max_ablations={args.loao_max_ablations_per_rollout} "
                f"min_pool={args.loao_min_scored_actions} "
                f"min_fraction={args.loao_min_scored_fraction:.3f} "
                f"clip={args.loao_adv_clip}"
            )
        else:
            print(
                f"[train] hierarchical credit enabled: weights={reported_weights}, "
                f"episodes_with_retention={retained}/{len(episodes)}"
            )

    model, tokenizer = load_policy_and_tokenizer(args)
    model = wrap_ddp(model)
    if args.credit_assignment in {
        "hierarchical_v1", "hierarchical_v2", "hierarchical_v3",
        *LOAO_CREDIT_ASSIGNMENTS,
    } and not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("hierarchical credit requires a fast tokenizer with offset mappings")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.learning_rate
    )

    # One tiny forward+backward now, while the GPUs are still empty. The first
    # real backward otherwise lands hours into the run (after the greedy prefix
    # rollforward) with the caching allocator near the ceiling, and the cuBLAS
    # handle creation + Triton/fla autotune it triggers allocate through raw
    # cudaMalloc, which cannot use torch-reserved memory (job 12790361 died
    # there with CUBLAS_STATUS_ALLOC_FAILED after 8h). Warming up here creates
    # those handles / caches those kernel configs up front, and turns any
    # residual allocation problem into a fail-fast at minute zero.
    try:
        core = policy_core(model)
        warm_device = next(core.parameters()).device
        warm_ids = tokenizer(
            "warmup " * 256, return_tensors="pt"
        ).input_ids.to(warm_device)
        model.train()
        core.config.use_cache = False
        model(input_ids=warm_ids, labels=warm_ids).loss.backward()
        print("[train] backward warmup ok "
              f"({warm_ids.shape[1]} tokens)", flush=True)
    except Exception as exc:  # a benign warmup failure must not kill the run
        print(f"[train] WARNING: backward warmup failed ({exc}); continuing",
              flush=True)
    finally:
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    answer_config = None
    if args.answerer_backend == "ollama":
        think_on = args.answerer_think == "on"
        answer_config = {
            "model": args.answerer_model_name,
            "base_url": args.answerer_base_url,
            "think": think_on,
            "max_tokens": args.answerer_max_tokens or (4096 if think_on else 256),
            "fallback_max_tokens": 256,
            "num_ctx": args.answerer_num_ctx,
            "image_max_pixels": args.answerer_image_max_pixels,
            "timeout": args.answerer_timeout,
            "temperature": 0.0,
            "seed": args.seed,
        }
    elif args.answerer_backend == "vllm-openai":
        answer_config = {
            "model": args.answerer_model_name,
            "base_url": args.answerer_base_url,
            "think": False,
            "max_tokens": 256,
            "num_ctx": 32768,
            "image_max_pixels": 1003520,
            "timeout": args.answerer_timeout,
            "temperature": 0.0,
            "top_p": 1.0,
            "stop_sequences": [
                "<|endoftext|>",
                "<|im_start|>",
                "<|im_end|>",
                "<|eot_id|>",
            ],
            "strict_output_contract": True,
        }
    rounding_config = None
    if args.rounding_retrieval:
        _k = int(args.rounding_topk) if args.rounding_topk else 10
        rounding_config = {
            "topk_rounds": _k,
            "candidate_topk": int(args.rounding_candidate_topk) if args.rounding_candidate_topk else 3 * _k,
            "image_join": not args.rounding_no_image_join,
        }
    print(f"[train] REWARD RETRIEVAL: {'rounding ' + str(rounding_config) if rounding_config else 'default record-level recall'}")
    scorer = CheckpointScorer(
        answerer_model_name=args.answerer_model_name,
        truncation_tokenizer=args.truncation_tokenizer,
        answer_backend=args.answerer_backend,
        answer_config=answer_config,
        rounding_config=rounding_config,
        reward_gme_sidecar_binding=args._reward_gme_sidecar_binding,
    )
    args._rounding_config = rounding_config
    scorer.ensure_agent()    # load VLM+GME up front; OOM surfaces immediately
    if args.require_manager_only_p_step_binding:
        base_encoder = getattr(scorer.cache, "base_encoder", None)
        encoder_name = type(base_encoder).__name__
        if (
            encoder_name != "GMEHTTPEncoder"
            or os.environ.get("MEMENGINE_ENCODER") != "gme"
            or args._reward_gme_sidecar_binding is None
        ):
            raise RuntimeError(
                "manager-only P-step requires exact sidecar-bound GME reward retrieval; "
                f"got encoder={encoder_name} env={os.environ.get('MEMENGINE_ENCODER')!r}"
            )
        retrieval_config = scorer._agent.memory.multimodal_retrieval.config
        if int(getattr(retrieval_config, "topk", -1)) != 10:
            raise RuntimeError(
                "manager-only P-step reward retrieval must remain record-level Top-10"
            )

    args._r4_image_rewards = None
    if args.reward_version == "r4":
        from image_rewards_r4 import GeminiVLMJudge, OllamaVLMJudge, R4ImageRewards, build_image_pool
        pool = build_image_pool(episodes)
        if args.r4_judge_backend == "gemini":
            judge = GeminiVLMJudge(model=args.r4_judge_model, image_max_pixels=args.r4_judge_image_max_pixels,
                                   thinking=args.r4_judge_thinking)
            judge_model = f"{judge.model} (thinking={judge.thinking})"
            workers, where = args.r4_judge_workers, "Vertex express REST"
        else:
            where = args.r4_judge_base_url or args.answerer_base_url
            judge_model = args.r4_judge_model or args.answerer_model_name
            if args.answerer_backend != "ollama" and not args.r4_judge_base_url:
                raise SystemExit("--r4_judge_backend ollama needs an Ollama endpoint: use "
                                 "--answerer_backend ollama or pass --r4_judge_base_url")
            # same num_ctx as the answerer: Ollama RELOADS the model when a request changes the
            # context size, so a different value would thrash the shared sidecar on every switch
            judge = OllamaVLMJudge(where, judge_model, image_max_pixels=args.r4_judge_image_max_pixels,
                                   num_ctx=args.answerer_num_ctx, timeout=args.answerer_timeout)
            workers = 1
        args._r4_judge_model = judge_model
        args._r4_image_rewards = R4ImageRewards(judge, pool, max_memories_per_rollout=args.r4_max_image_memories,
                                                workers=workers)
        print(f"[train] REWARD VERSION r4: judge={args.r4_judge_backend}:{judge_model} ({where}, workers={workers}) "
              f"lambda_ground={args.r4_lambda_ground} lambda_contrast={args.r4_lambda_contrast} "
              f"image pool={sum(len(v) for v in pool.values())} images over {len(pool)} dialogues")
    else:
        print("[train] REWARD VERSION r3 (unchanged reward)")

    if args.loao_prelaunch_smoke_dry_run:
        run_loao_prelaunch_smoke(
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            scorer=scorer,
            episodes=episodes,
            data_dir=data_dir,
            args=args,
        )
        return

    if args.ddp:
        ddp_print(
            "[train] distributed contract: 8 ranks x 1 episode group/rank x "
            "G=8 = 64 trajectories/global optimizer step; 1 policy GPU/rank "
            "+ remote BF16 scorer tier + remote GME tier",
            flush=True,
        )
        run_ddp_training_loop(
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            scorer=scorer,
            episodes=episodes,
            data_dir=data_dir,
            args=args,
        )
        return

    log_path = os.path.join(args.output_dir, "episode_train_logs.jsonl")
    logf = open(log_path, "w", encoding="utf-8")
    difference_log_path = os.path.join(
        args.output_dir, "action_difference_diagnostic_pairs.jsonl"
    )
    difference_logf = (
        open(difference_log_path, "w", encoding="utf-8")
        if args.difference_diagnostic else None
    )

    accum = max(1, int(args.episodes_per_step))   # GRPO groups per optimizer step
    print(f"[train] gradient accumulation: {accum} episodes/optimizer step")

    global_step = 0          # optimizer steps
    episode_count = 0        # episodes processed (across epochs)
    accum_in_window = 0
    qa_coherence_effective_segments_in_window = 0
    qa_coherence_effective_trajectories_in_window = 0
    coalition_effective_components_in_window = 0
    coalition_effective_trajectories_in_window = 0
    coalition_changed_weight_trajectories_in_window = 0
    coalition_final_weight_difference_max_in_window = 0.0
    ordered_prefix_linked_components_in_window = 0
    ordered_prefix_linked_trajectories_in_window = 0
    trunk_branch_effective_segments_in_window = 0
    trunk_branch_effective_trajectories_in_window = 0
    trunk_branch_scored_trunks_in_window = 0
    trunk_branch_eligible_segments_in_window = 0
    trunk_branch_final_weight_difference_max_in_window = 0.0
    optimizer.zero_grad(set_to_none=True)

    use_epoch_prefixes = (
        args.granularity in {"session", "chunked_session"}
        and args.prefix_policy == "greedy_manager"
        and args.prefix_refresh == "epoch"
    )

    for epoch in range(args.num_train_epochs):
        # Epoch prefix cache: one greedy pass of the CURRENT policy per dialogue,
        # snapshotting the bank before each episode's session (see
        # rollforward_dialogue_prefixes) — instead of rebuilding the prefix from
        # scratch (quadratic in sessions) for every episode.
        prefix_map: Dict[Any, List[Dict[str, Any]]] = {}
        if use_epoch_prefixes:
            # The backward warmup above deliberately disables the KV cache for
            # gradient checkpointing. Prefix rollforward is eval/no-grad
            # generation, so restore caching here; otherwise every generated
            # token recomputes the full 10k--24k manager prompt and this phase
            # becomes orders of magnitude slower. accumulate_episode() already
            # performs the same transition for sampled rollouts.
            core = policy_core(model)
            core.eval()
            core.config.use_cache = True
            by_dialogue: Dict[str, List[Dict[str, Any]]] = {}
            for ep in episodes:
                by_dialogue.setdefault(ep["data_name"], []).append(ep)
            t_pref0 = time.time()
            for data_name, eps in sorted(by_dialogue.items()):
                snaps = rollforward_dialogue_prefixes(
                    model=core, tokenizer=tokenizer, data_name=data_name,
                    episode_rows=eps, cache=scorer.cache, data_dir=data_dir,
                    related_topk=args.related_topk,
                    max_prompt_text_chars=args.max_prompt_text_chars,
                    max_prompt_length=args.max_prompt_length,
                    max_new_tokens=args.max_new_tokens,
                )
                for sturn, recs in snaps.items():
                    prefix_map[(data_name, sturn)] = recs
            print(f"[e{epoch}] greedy prefix rollforward: "
                  f"{len(prefix_map)} snapshots in {time.time() - t_pref0:.0f}s",
                  flush=True)
            # Hours of greedy generation leave the caching allocator holding
            # nearly the whole GPU as reserved-but-free blocks. Hand those
            # pages back before training so external raw cudaMalloc callers
            # (cuBLAS handles on autograd threads, Triton autotune buffers,
            # the Ollama sidecar sharing GPU 1) are not starved (12790361).
            gc.collect()
            torch.cuda.empty_cache()

        # simple shuffle by seed+epoch for reproducibility
        order = list(range(len(episodes)))
        torch.manual_seed(args.seed + epoch)
        perm = torch.randperm(len(order)).tolist()
        order = [order[i] for i in perm]

        for ep_pos, ep_idx in enumerate(order):
            ep_row = episodes[ep_idx]
            try:
                stats = accumulate_episode(
                    model=model,
                    tokenizer=tokenizer,
                    scorer=scorer,
                    episode_row=ep_row,
                    data_dir=data_dir,
                    args=args,
                    accum_steps=accum,
                    prefix_records=prefix_map.get(
                        (ep_row["data_name"], int(ep_row["start_turn"]))
                    ) if use_epoch_prefixes else None,
                )
            except ValueError as exc:
                if "max_prompt_length" not in str(exc):
                    raise
                # Over-long rollout prompt even after caption capping: skip the
                # episode (no gradient) rather than kill a multi-day run.
                print(f"[e{epoch}] SKIP {ep_row['data_name']}/ep"
                      f"{ep_row['episode_index']}: {exc}", flush=True)
                continue
            episode_count += 1
            accum_in_window += 1
            if args.credit_assignment == QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT:
                credit = dict(stats.get("credit_assignment") or {})
                qa_coherence_effective_segments_in_window += int(
                    credit.get("qa_sign_coherence_effective_segment_count", 0)
                )
                qa_coherence_effective_trajectories_in_window += int(
                    credit.get("qa_sign_coherence_effective_trajectory_count", 0)
                )
            if args.credit_assignment == PROVENANCE_COALITION_CREDIT_ASSIGNMENT:
                credit = dict(stats.get("credit_assignment") or {})
                diagnostic = dict(
                    stats.get("action_difference_diagnostic") or {}
                )
                if (
                    credit.get("provenance_coalition_interaction_active")
                    is not True
                    or credit.get("coalition_round09_masks_exact") is not True
                    or credit.get("coalition_stop_gradient_metadata") is not True
                    or float(credit.get(
                        "support_confined_zero_mask_residual_max", math.inf,
                    )) != 0.0
                    or float(credit.get(
                        "coalition_round09_baseline_zero_mask_residual_max",
                        math.inf,
                    )) != 0.0
                    or float(credit.get(
                        "coalition_score_conservation_residual_max", math.inf,
                    )) > 1e-12
                    or float(credit.get(
                        "conservation_residual_max", math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "segment_conservation_residual_max", math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "coalition_round09_baseline_conservation_residual_max",
                        math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "coalition_round09_baseline_segment_conservation_residual_max",
                        math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "token_mass_residual_max", math.inf,
                    )) > args.loao_activation_max_token_mass_residual
                    or int(diagnostic.get(
                        "trace_processing_failed_rollouts", 0,
                    )) != 0
                ):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        "provenance-coalition structural contract failed "
                        "before optimizer update"
                    )
                coalition_effective_components_in_window += int(
                    credit.get("coalition_effective_component_count", 0)
                )
                coalition_effective_trajectories_in_window += int(
                    credit.get("coalition_effective_trajectory_count", 0)
                )
                coalition_changed_weight_trajectories_in_window += int(
                    credit.get(
                        "coalition_changed_weight_trajectory_count", 0,
                    )
                )
                coalition_final_weight_difference_max_in_window = max(
                    coalition_final_weight_difference_max_in_window,
                    float(credit.get(
                        "coalition_final_weight_difference_max", 0.0,
                    )),
                )
            if args.credit_assignment == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT:
                credit = dict(stats.get("credit_assignment") or {})
                diagnostic = dict(
                    stats.get("action_difference_diagnostic") or {}
                )
                rollouts = int(diagnostic.get("rollouts", 0))
                if (
                    credit.get("ordered_prefix_path_active") is not True
                    or credit.get("ordered_prefix_round09_masks_exact") is not True
                    or credit.get("ordered_prefix_stop_gradient_metadata") is not True
                    or credit.get("ordered_prefix_scores_finite") is not True
                    or credit.get("ordered_prefix_same_rollout_same_segment") is not True
                    or float(credit.get(
                        "ordered_prefix_candidate_zero_mask_residual_max",
                        math.inf,
                    )) != 0.0
                    or float(credit.get(
                        "ordered_prefix_round09_baseline_zero_mask_residual_max",
                        math.inf,
                    )) != 0.0
                    or float(credit.get(
                        "ordered_prefix_telescoping_residual_max", math.inf,
                    )) > 1e-12
                    or float(credit.get(
                        "conservation_residual_max", math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "segment_conservation_residual_max", math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "ordered_prefix_round09_baseline_conservation_residual_max",
                        math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "ordered_prefix_round09_baseline_segment_conservation_residual_max",
                        math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "token_mass_residual_max", math.inf,
                    )) > args.loao_activation_max_token_mass_residual
                    or int(diagnostic.get(
                        "trace_processing_failed_rollouts", 0,
                    )) != 0
                    or int(diagnostic.get(
                        "max_ordered_prefix_scorer_calls_per_rollout", -1,
                    )) != 4
                    or int(diagnostic.get(
                        "max_ordered_prefix_answer_qa_calls_per_rollout", -1,
                    )) != 64
                    or not (
                        0 <= int(diagnostic.get("ordered_prefix_scorer_calls", -1))
                        <= 4 * rollouts
                    )
                    or not (
                        0 <= int(diagnostic.get("ordered_prefix_answer_qa_calls", -1))
                        <= 64 * rollouts
                    )
                    or not (
                        0 <= int(diagnostic.get("total_scorer_calls", -1))
                        <= 8 * rollouts
                    )
                    or not (
                        0 <= int(diagnostic.get("total_answer_qa_calls", -1))
                        <= 80 * rollouts
                    )
                ):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        "ordered-prefix structural contract failed before "
                        "optimizer update"
                    )
                # These counts are produced by one per-component boolean that
                # already links both score and final-route changes to the same
                # rollout and logical segment.
                ordered_prefix_linked_components_in_window += int(
                    credit.get(
                        "ordered_prefix_linked_effective_component_count", 0,
                    )
                )
                ordered_prefix_linked_trajectories_in_window += int(
                    credit.get(
                        "ordered_prefix_linked_effective_trajectory_count", 0,
                    )
                )
            if (
                args.credit_assignment
                == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
            ):
                credit = dict(stats.get("credit_assignment") or {})
                diagnostic = dict(
                    stats.get("action_difference_diagnostic") or {}
                )
                rollouts = int(diagnostic.get("rollouts", 0))
                finite_fields = (
                    "state_transition_trunk_advantage_mean",
                    "state_transition_branch_advantage_mean",
                    "state_transition_trunk_difference_max",
                    "state_transition_branch_difference_max",
                    "state_transition_final_weight_difference_max",
                )
                if (
                    credit.get("state_transition_trunk_branch_active") is not True
                    or credit.get("state_transition_round09_masks_exact") is not True
                    or credit.get("state_transition_comparison_masks_exact") is not True
                    or credit.get("state_transition_stop_gradient_metadata") is not True
                    or float(credit.get(
                        "state_transition_hard_zero_residual_max", math.inf,
                    )) != 0.0
                    or float(credit.get(
                        "state_transition_segment_conservation_residual_max",
                        math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "conservation_residual_max", math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "state_transition_round09_baseline_conservation_residual_max",
                        math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "state_transition_round09_baseline_segment_residual_max",
                        math.inf,
                    )) > 1e-4
                    or float(credit.get(
                        "token_mass_residual_max", math.inf,
                    )) > args.loao_activation_max_token_mass_residual
                    or any(
                        not math.isfinite(float(credit.get(field, math.nan)))
                        for field in finite_fields
                    )
                    or int(diagnostic.get(
                        "trace_processing_failed_rollouts", 0,
                    )) != 0
                    or diagnostic.get(
                        "state_transition_additive_trunk_enabled"
                    ) is not True
                    or int(diagnostic.get(
                        "max_state_transition_scorer_calls_per_rollout", -1,
                    )) != 1
                    or int(diagnostic.get(
                        "max_state_transition_answer_qa_calls_per_rollout", -1,
                    )) != 16
                    or not (
                        0 <= int(diagnostic.get(
                            "state_transition_scorer_calls", -1,
                        )) <= rollouts
                    )
                    or not (
                        0 <= int(diagnostic.get(
                            "state_transition_answer_qa_calls", -1,
                        )) <= 16 * rollouts
                    )
                    or not (
                        0 <= int(diagnostic.get("total_scorer_calls", -1))
                        <= 5 * rollouts
                    )
                    or not (
                        0 <= int(diagnostic.get("total_answer_qa_calls", -1))
                        <= 32 * rollouts
                    )
                ):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        "state-transition trunk/branch structural contract "
                        "failed before optimizer update"
                    )
                trunk_branch_effective_segments_in_window += int(
                    credit.get("state_transition_effective_segment_count", 0)
                )
                trunk_branch_effective_trajectories_in_window += int(
                    credit.get("state_transition_effective_trajectory_count", 0)
                )
                trunk_branch_scored_trunks_in_window += int(
                    credit.get("state_transition_scored_trunk_count", 0)
                )
                trunk_branch_eligible_segments_in_window += int(
                    credit.get("state_transition_eligible_segment_count", 0)
                )
                trunk_branch_final_weight_difference_max_in_window = max(
                    trunk_branch_final_weight_difference_max_in_window,
                    float(credit.get(
                        "state_transition_final_weight_difference_max", 0.0,
                    )),
                )

            # step at the end of the accumulation window OR the end of an epoch
            # (so a window never straddles the per-epoch reshuffle).
            is_epoch_end = ep_pos == len(order) - 1
            do_step = (accum_in_window >= accum) or is_epoch_end

            grad_norm = None
            accumulation_rescale_factor = None
            accumulation_scaled_gradients = None
            accumulation_window_size = accum_in_window
            sft_replay_stats = None
            if do_step:
                trunk_branch_global_effective_segments = (
                    trunk_branch_effective_segments_in_window
                )
                trunk_branch_global_effective_trajectories = (
                    trunk_branch_effective_trajectories_in_window
                )
                trunk_branch_global_scored_trunks = (
                    trunk_branch_scored_trunks_in_window
                )
                trunk_branch_global_eligible_segments = (
                    trunk_branch_eligible_segments_in_window
                )
                trunk_branch_global_weight_difference_max = (
                    trunk_branch_final_weight_difference_max_in_window
                )
                if (
                    args.credit_assignment
                    == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
                    and ddp_enabled()
                ):
                    collective_device = next(model.parameters()).device
                    count_tensor = torch.tensor(
                        [
                            trunk_branch_scored_trunks_in_window,
                            trunk_branch_eligible_segments_in_window,
                            trunk_branch_effective_segments_in_window,
                            trunk_branch_effective_trajectories_in_window,
                        ],
                        dtype=torch.int64,
                        device=collective_device,
                    )
                    difference_tensor = torch.tensor(
                        [trunk_branch_final_weight_difference_max_in_window],
                        dtype=torch.float64,
                        device=collective_device,
                    )
                    torch.distributed.all_reduce(
                        count_tensor, op=torch.distributed.ReduceOp.SUM
                    )
                    torch.distributed.all_reduce(
                        difference_tensor, op=torch.distributed.ReduceOp.MAX
                    )
                    trunk_branch_global_scored_trunks = int(
                        count_tensor[0].item()
                    )
                    trunk_branch_global_eligible_segments = int(
                        count_tensor[1].item()
                    )
                    trunk_branch_global_effective_segments = int(
                        count_tensor[2].item()
                    )
                    trunk_branch_global_effective_trajectories = int(
                        count_tensor[3].item()
                    )
                    trunk_branch_global_weight_difference_max = float(
                        difference_tensor[0].item()
                    )
                if (
                    args.credit_assignment
                    == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
                ):
                    trunk_branch_global_exact_identity = (
                        trunk_branch_global_effective_segments == 0
                        and trunk_branch_global_effective_trajectories == 0
                        and trunk_branch_global_weight_difference_max == 0.0
                    )
                    stats["credit_assignment"].update({
                        "state_transition_global_collective_decision": True,
                        "state_transition_global_scored_trunk_count": (
                            trunk_branch_global_scored_trunks
                        ),
                        "state_transition_global_eligible_segment_count": (
                            trunk_branch_global_eligible_segments
                        ),
                        "state_transition_global_effective_segment_count": (
                            trunk_branch_global_effective_segments
                        ),
                        "state_transition_global_effective_trajectory_count": (
                            trunk_branch_global_effective_trajectories
                        ),
                        "state_transition_global_final_weight_difference_max": (
                            trunk_branch_global_weight_difference_max
                        ),
                        "state_transition_global_identity_step": (
                            trunk_branch_global_exact_identity
                        ),
                    })
                if (
                    args.credit_assignment
                    == QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT
                    and (
                        qa_coherence_effective_segments_in_window < 1
                        or qa_coherence_effective_trajectories_in_window < 1
                    )
                ):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        "per-QA sign-coherence activation gate failed before "
                        f"optimizer step {global_step + 1}: requires at least "
                        "one segment and trajectory effectively changed versus "
                        "Round 09"
                    )
                if (
                    args.credit_assignment
                    == PROVENANCE_COALITION_CREDIT_ASSIGNMENT
                    and (
                        coalition_effective_components_in_window < 1
                        or coalition_effective_trajectories_in_window < 1
                        or coalition_changed_weight_trajectories_in_window < 1
                        or coalition_final_weight_difference_max_in_window
                        <= 1e-6
                    )
                ):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        "provenance-coalition activation gate failed before "
                        f"optimizer step {global_step + 1}: requires an "
                        "effective component and trajectory plus a final "
                        "routed weight change versus exact Round 09 above 1e-6"
                    )
                if (
                    args.credit_assignment
                    == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT
                    and (
                        ordered_prefix_linked_components_in_window < 1
                        or ordered_prefix_linked_trajectories_in_window < 1
                    )
                ):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        "ordered-prefix activation gate failed before "
                        f"optimizer step {global_step + 1}: requires a single "
                        "component boolean linking complete path, centered "
                        "contrast, and final routed-weight change above 1e-6 "
                        "on the same rollout and logical segment"
                    )
                if (
                    args.credit_assignment
                    == STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT
                    and (
                        not (
                            trunk_branch_global_exact_identity
                            or (
                                trunk_branch_global_effective_segments > 0
                                and trunk_branch_global_effective_trajectories > 0
                                and trunk_branch_global_weight_difference_max
                                > 1e-6
                            )
                        )
                    )
                ):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        "state-transition trunk/branch activation gate failed "
                        f"before optimizer step {global_step + 1}: requires a "
                        "linked effective segment and trajectory plus a final "
                        "routed-weight change versus independent Round 09 above "
                        "1e-6, or exact candidate identity with zero effective "
                        "counts and exactly zero routed-weight delta"
                    )
                (
                    accumulation_rescale_factor,
                    accumulation_scaled_gradients,
                ) = rescale_partial_window_gradients(
                    [p for p in model.parameters() if p.requires_grad],
                    configured_window_size=accum,
                    observed_window_size=accum_in_window,
                )
                if args._sft_replay_enabled:
                    if global_step >= len(sft_replay_schedule):
                        raise RuntimeError("SFT replay schedule exhausted before training")
                    scheduled = sft_replay_schedule[global_step]
                    step_rows = [
                        sft_replay_rows_by_id[str(item["row_id"])]
                        for item in scheduled["rows"]
                    ]
                    sft_replay_stats = accumulate_sft_replay(
                        model, tokenizer, step_rows, args
                    )
                    sft_replay_stats["schedule_step"] = int(
                        scheduled["optimizer_step"]
                    )
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.max_grad_norm,
                ))
                if (
                    args.credit_assignment in {
                        PROVENANCE_COALITION_CREDIT_ASSIGNMENT,
                        ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT,
                        STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT,
                    }
                    and not math.isfinite(grad_norm)
                ):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        f"{args.credit_assignment} gradient norm is nonfinite "
                        "before optimizer update"
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                accum_in_window = 0
                qa_coherence_effective_segments_in_window = 0
                qa_coherence_effective_trajectories_in_window = 0
                coalition_effective_components_in_window = 0
                coalition_effective_trajectories_in_window = 0
                coalition_changed_weight_trajectories_in_window = 0
                coalition_final_weight_difference_max_in_window = 0.0
                ordered_prefix_linked_components_in_window = 0
                ordered_prefix_linked_trajectories_in_window = 0
                trunk_branch_effective_segments_in_window = 0
                trunk_branch_effective_trajectories_in_window = 0
                trunk_branch_scored_trunks_in_window = 0
                trunk_branch_eligible_segments_in_window = 0
                trunk_branch_final_weight_difference_max_in_window = 0.0

            stats["epoch"] = epoch
            stats["episode_count"] = episode_count
            stats["global_step"] = global_step
            stats["did_optimizer_step"] = bool(do_step)
            stats["grad_norm"] = grad_norm           # None except on step episodes
            stats["gradient_accumulation"] = {
                "configured_window_size": accum,
                "observed_window_size": accumulation_window_size,
                "rescale_factor": accumulation_rescale_factor,
                "scaled_gradient_tensors": accumulation_scaled_gradients,
            }
            stats["sft_replay"] = sft_replay_stats or {
                "enabled": bool(args._sft_replay_enabled),
                "applied_on_this_episode": False,
                "rl_loss_scale": float(args._rl_loss_scale),
            }
            diagnostic_rows = stats.pop("action_difference_diagnostic_rows", [])
            if difference_logf is not None:
                for diagnostic_row in diagnostic_rows:
                    difference_logf.write(
                        json.dumps(json_safe(diagnostic_row), ensure_ascii=False) + "\n"
                    )
                difference_logf.flush()
            logf.write(json.dumps(json_safe(stats), ensure_ascii=False) + "\n")
            logf.flush()

            if episode_count % args.logging_steps == 0 or do_step:
                gn = f"{grad_norm:.3f}" if grad_norm is not None else "-"
                accum_str = ""
                if do_step:
                    accum_str = (
                        f" accum={accumulation_window_size}/{accum}"
                        f"x{accumulation_rescale_factor:.3f}"
                    )
                beh = stats.get("behavior") or {}
                beh_str = (
                    f" trunc={beh['trunc_frac']:.2f} dup={beh['dup_frac']:.2f} "
                    f"noEOS={beh['no_eos_frac']:.2f} "
                    f"phantom={beh.get('phantom_frac', 0.0):.2f} "
                    f"guard={beh['guard_stops']}"
                    if beh else ""
                )
                if beh.get("reward_version") == "r4":
                    f3 = lambda v: "-" if v is None else f"{v:.3f}"
                    beh_str += (f" | r4: existing={f3(beh.get('reward_existing'))} "
                                f"ground={f3(beh.get('r_ground'))} contrast={f3(beh.get('r_contrast'))} "
                                f"S+={f3(beh.get('s_pos'))} S-={f3(beh.get('s_neg'))} "
                                f"imgmem={beh.get('image_memories')} judgefail={beh.get('judge_failures')}")
                credit = stats.get("credit_assignment") or {}
                credit_str = ""
                if credit.get("mode") in {"hierarchical_v1", "hierarchical_v2"}:
                    credit_str = (
                        f" credit={credit.get('mode')}(action_clue={credit.get('action_clue_coverage', 0):.2f},"
                        f"retrieved={credit.get('action_retrieval_use', 0):.2f},"
                        f"eligible={credit.get('actions_with_local_score', 0)},"
                        f"masked={credit.get('actions_masked_without_counterfactual', 0)},"
                        f"retQA={credit.get('retention_qas', 0)})"
                    )
                elif credit.get("mode") == "hierarchical_v3":
                    credit_str = (
                        f" credit=hierarchical_v3(active={','.join(credit.get('active_channels', [])) or '-'},"
                        f"valid={credit.get('prepared_rollouts_valid', 0)},"
                        f"invalid={credit.get('prepared_rollouts_invalid', 0)},"
                        f"content={credit.get('content_actions_scored', 0)},"
                        f"decision={credit.get('decision_actions_scored', 0)},"
                        f"retLocal={credit.get('retention_localized_actions', 0)})"
                    )
                replay = stats.get("sft_replay") or {}
                replay_str = ""
                if replay.get("enabled") and replay.get("rows"):
                    replay_str = (
                        f" sftReplay={replay.get('rows')}x"
                        f"{replay.get('fraction', 0):.3f}"
                        f"({','.join(replay.get('target_operations', []))})"
                    )
                difference = stats.get("action_difference_diagnostic") or {}
                difference_str = ""
                if difference.get("enabled"):
                    difference_str = (
                        f" diffDiag=pairs{difference.get('paired_rows', 0)}"
                        f"/calls{difference.get('scorer_calls', 0)}"
                    )
                print(
                    f"[e{epoch} ep{episode_count} step{global_step}"
                    f"{'*' if do_step else ''}] "
                    f"{stats['data_name'][:18]}/ep{stats['episode_index']} "
                    f"R={stats['reward_mean']:.3f}+-{stats['reward_std']:.3f} "
                    f"F1={stats['mean_f1_mean']:.3f} "
                    f"A=[{stats['advantage_min']:.2f},{stats['advantage_max']:.2f}] "
                    f"loss={stats['loss']:.5f} kl={stats['kl_per_token']:.5f} "
                    f"gnorm={gn}{accum_str} inval={stats['num_invalid_turns']}"
                    f"{beh_str}{credit_str}{replay_str}{difference_str} "
                    f"ops={stats['applied_operation_distribution']} "
                    f"gen={stats['gen_seconds']}s score={stats['score_seconds']}s "
                    f"cache={scorer.cache.stats()}",
                    flush=True,
                )

            if do_step and should_save_periodic_checkpoint(args, global_step):
                p = save_checkpoint(model, tokenizer, args, f"checkpoint-{global_step}")
                print(f"  saved -> {p}", flush=True)

    logf.close()
    if difference_logf is not None:
        difference_logf.close()
    final_tag = "epoch-1-final" if args.epoch_end_checkpoint_only else "final"
    final = save_checkpoint(model, tokenizer, args, final_tag)

    metadata = {
        "episodes_jsonl": args.episodes_jsonl,
        "model_name_or_path": args.model_name_or_path,
        "policy_arch": args.policy_arch,
        "init_adapter_path": args.init_adapter_path,
        "ref_adapter_path": args.ref_adapter_path or args.init_adapter_path,
        "granularity": args.granularity,
        "session_chunk_turns": (
            args.session_chunk_turns
            if args.granularity == "chunked_session" else None
        ),
        "prefix_policy": args.prefix_policy,
        "prefix_refresh": args.prefix_refresh,
        "num_episodes": len(episodes),
        "num_train_epochs": args.num_train_epochs,
        "checkpoint_policy": (
            "unique_epoch_end_only"
            if args.epoch_end_checkpoint_only
            else (
                "explicit_milestones_and_final"
                if args._checkpoint_milestones
                else "periodic_and_final"
            )
        ),
        "checkpoint_milestones": list(args._checkpoint_milestones),
        "episodes_per_step": accum,
        "optimizer_steps": global_step,
        "num_generations": args.num_generations,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "reward_form": args.reward_form,
        "credit_assignment": args.credit_assignment,
        "credit_weights": {
            "session": args.credit_session_weight,
            "action": args.credit_action_weight,
            "conversation": args.credit_conversation_weight,
        },
        "v3_credit_weights": {
            "session": args.v3_session_weight,
            "content": args.v3_content_weight,
            "conversation": args.v3_conversation_weight,
            "decision": args.v3_decision_weight,
        },
        "v3_field_projection": args.v3_field_projection,
        "v3_content_normalization": args.v3_content_normalization,
        "sft_replay": {
            "enabled": bool(args._sft_replay_enabled),
            "jsonl": args.sft_replay_jsonl,
            "input_sha256": sft_replay_input_sha256,
            "schedule_mode": (
                args.sft_replay_schedule_mode if args._sft_replay_enabled else None
            ),
            "fraction": args.sft_replay_fraction if args._sft_replay_enabled else None,
            "rl_fraction": args._rl_loss_scale,
            "rows_per_step": (
                args.sft_replay_rows_per_step if args._sft_replay_enabled else None
            ),
            "decision_aux_fraction": (
                args.sft_replay_decision_aux_fraction
                if args._sft_replay_enabled else None
            ),
            "target_share": (
                args.sft_replay_target_share if args._sft_replay_enabled else None
            ),
            "schedule_steps": len(sft_replay_schedule),
            "unique_scheduled_rows": sft_replay_unique_scheduled_rows,
            "schedule_sha256": sft_replay_schedule_sha256,
        },
        "action_difference_diagnostic": {
            "enabled": bool(args.difference_diagnostic),
            "logging_only_no_difference_gradient": True,
            "episodes": (
                args.difference_diagnostic_episodes
                if args.difference_diagnostic else None
            ),
            "max_ablations_per_rollout": (
                args.difference_diagnostic_max_ablations
                if args.difference_diagnostic else None
            ),
            "include_retention": (
                bool(args.difference_diagnostic_include_retention)
                if args.difference_diagnostic else None
            ),
            "per_channel_max_ablations": (
                {"current": 1, "retention": 1}
                if args.difference_diagnostic else None
            ),
            "pairs_jsonl": difference_log_path if args.difference_diagnostic else None,
        },
        "manager_prompt_version": getattr(args, "_manager_prompt_version", "original"),
        "reward_rounding_retrieval": getattr(args, "_rounding_config", None) or False,
        "reward_scorer_binding": args._reward_scorer_binding,
        "reward_gme_sidecar_binding": (
            {
                key: value
                for key, value in args._reward_gme_sidecar_binding.items()
                if key != "auth_token"
            }
            if args._reward_gme_sidecar_binding is not None
            else None
        ),
        "manager_only_p_step_binding": args._manager_only_p_step_binding,
        "reward_version": args.reward_version,
        "r4_lambda_ground": args.r4_lambda_ground if args.reward_version == "r4" else None,
        "r4_lambda_contrast": args.r4_lambda_contrast if args.reward_version == "r4" else None,
        "r4_judge_backend": args.r4_judge_backend if args.reward_version == "r4" else None,
        "r4_judge_model": getattr(args, "_r4_judge_model", None),
        "length_penalty": args.length_penalty,
        "validity_penalty": args.validity_penalty,
        "truncation_penalty": args.truncation_penalty,
        "duplicate_penalty": args.duplicate_penalty,
        "no_eos_penalty": args.no_eos_penalty,
        "phantom_image_penalty": args.phantom_image_penalty,
        "loop_guard": not args.no_loop_guard,
        "loop_guard_dup_stop": args.loop_guard_dup_stop,
        "loop_guard_op_cap": args.loop_guard_op_cap,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "global_steps": global_step,
        "train_log": log_path,
    }
    with open(os.path.join(args.output_dir, "training_metadata.json"), "w") as f:
        json.dump(json_safe(metadata), f, ensure_ascii=False, indent=2)

    print(f"\n[train] done. global_steps={global_step}")
    print(f"[train] final adapter -> {final}")
    print(f"[train] logs -> {log_path}")


if __name__ == "__main__":
    main()
