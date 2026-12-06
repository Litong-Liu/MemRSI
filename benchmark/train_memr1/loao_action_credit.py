#!/usr/bin/env python3
"""Group-centered leave-one-action-out credit (the E1 to E4 routers).

This module is intentionally pure: it does not sample a policy, execute a
memory action, or call the answer scorer.  The trainer supplies sparse bounded
LOAO marginals produced by the repository's existing exact executor
intervention.  Unscored actions remain ``None`` throughout normalization and
projection, so a missing counterfactual can never become a fabricated zero.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Optional, Sequence

from hierarchical_credit import ActionFieldSpans


@dataclass(frozen=True)
class GroupCenteredLOAOResult:
    """Sparse per-action advantages plus auditable group statistics."""

    action_advantages: tuple[tuple[Optional[float], ...], ...]
    active: bool
    gate_reason: str
    scored_action_count: int
    total_action_count: int
    scored_action_fraction: float
    marginal_mean: float
    marginal_std: float
    advantage_mean: float
    advantage_std: float
    clipped_fraction: float
    by_operation: dict[str, dict[str, float | int]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActionTokenProjection:
    """Per-completion token credit and conservation diagnostics."""

    token_advantages: tuple[tuple[float, ...], ...]
    scored_actions: int
    scored_tokens: int
    token_mass_residual_max: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GroupFallbackRoutingResult:
    """Dense action routing formed from sparse LOAO plus GRPO fallback."""

    action_advantages: tuple[tuple[float, ...], ...]
    local_credit_active: bool
    local_observed_action_count: int
    local_routed_action_count: int
    fallback_action_count: int
    routed_action_count: int
    total_action_count: int
    fallback_action_fraction: float
    fallback_advantage_mean: float
    fallback_advantage_std: float
    fallback_abs_advantage_mass: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActionRoutingComparison:
    weight_difference_max: float
    weight_difference_abs_sum: float
    changed_action_count: int
    changed_trajectory_count: int
    effectively_changed: bool
    normalization_epsilon: float
    masks_exact: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FinalStateAnchoredRoutingResult:
    """Sparse action routing that conserves final-state GRPO mass per rollout."""

    action_advantages: tuple[tuple[Optional[float], ...], ...]
    active: bool
    final_state_anchored: bool
    scored_action_count: int
    routed_action_count: int
    total_action_count: int
    scored_action_fraction: float
    routed_action_fraction: float
    active_trajectory_count: int
    inactive_trajectory_count: int
    directional_trajectory_count: int
    uniform_small_set_trajectory_count: int
    uniform_tie_trajectory_count: int
    zero_advantage_trajectory_count: int
    trajectory_abs_advantage_mass: float
    routed_abs_advantage_mass: float
    conservation_residual_max: float
    min_directional_actions: int
    normalization_epsilon: float
    conservation_tolerance: float
    routing_unit_scope: str = "trajectory"
    adaptive_temporal_boundaries: bool = False
    logical_segment_count: int = 0
    active_segment_count: int = 0
    inactive_segment_count: int = 0
    state_modifying_boundary_count: int = 0
    multi_segment_trajectory_count: int = 0
    trajectories_with_state_modifying_actions: int = 0
    segment_conservation_residual_max: float = 0.0
    scored_state_modifying_action_count: int = 0
    nonzero_state_modifying_action_count: int = 0
    logical_segments_by_trajectory: tuple[int, ...] = ()
    active_segments_by_trajectory: tuple[int, ...] = ()
    segment_mass_allocation: str = "not_applicable"
    active_segment_scored_action_counts: tuple[int, ...] = ()
    active_segment_mass_fractions: tuple[float, ...] = ()
    confidence_shrinkage_active: bool = False
    confidence_shrinkage_constant: float = 0.0
    confidence_shrinkage_segment_count: int = 0
    confidence_shrinkage_effective_segment_count: int = 0
    confidence_shrinkage_trajectory_count: int = 0
    active_segment_confidence_factors: tuple[float, ...] = ()
    active_segment_pre_shrinkage_dispersion: tuple[float, ...] = ()
    active_segment_post_shrinkage_dispersion: tuple[float, ...] = ()
    support_confined_variance_control_active: bool = False
    support_confined_evaluated_segment_count: int = 0
    support_confined_eligible_segment_count: int = 0
    support_confined_effective_segment_count: int = 0
    support_confined_effective_trajectory_count: int = 0
    active_segment_directional_support_sizes: tuple[int, ...] = ()
    active_segment_support_dispersions: tuple[float, ...] = ()
    active_segment_support_mixing_coefficients: tuple[float, ...] = ()
    active_segment_pre_support_weight_dispersions: tuple[float, ...] = ()
    active_segment_post_support_weight_dispersions: tuple[float, ...] = ()
    active_segment_support_routing_modes: tuple[str, ...] = ()
    support_confined_zero_mask_residual_max: float = 0.0
    qa_sign_coherence_active: bool = False
    qa_sign_coherence_evaluated_segment_count: int = 0
    qa_sign_coherence_eligible_segment_count: int = 0
    qa_sign_coherence_effective_segment_count: int = 0
    qa_sign_coherence_effective_trajectory_count: int = 0
    qa_sign_coherence_action_count: int = 0
    qa_sign_coherence_non_unity_action_count: int = 0
    qa_sign_coherence_non_unity_segment_count: int = 0
    qa_sign_coherence_zero_action_count: int = 0
    qa_sign_coherence_weighted_zero_fallback_segment_count: int = 0
    active_segment_qa_sign_coherences: tuple[tuple[float, ...], ...] = ()
    active_segment_pre_coherence_directional_distributions: tuple[
        tuple[float, ...], ...
    ] = ()
    active_segment_post_coherence_directional_distributions: tuple[
        tuple[float, ...], ...
    ] = ()
    active_segment_coherence_weighted_directional_sums: tuple[float, ...] = ()
    active_segment_qa_sign_coherence_routing_modes: tuple[str, ...] = ()
    qa_sign_coherence_histogram: dict[str, int] = field(default_factory=dict)
    qa_sign_coherence_zero_mask_residual_max: float = 0.0
    qa_sign_coherence_stop_gradient_metadata: bool = False
    state_transition_trunk_branch_active: bool = False
    state_transition_trunk_fraction: float = 0.0
    state_transition_evaluated_segment_count: int = 0
    state_transition_scored_trunk_count: int = 0
    state_transition_sign_matched_segment_count: int = 0
    state_transition_eligible_segment_count: int = 0
    state_transition_effective_segment_count: int = 0
    state_transition_effective_trajectory_count: int = 0
    state_transition_trunk_advantage_mean: float = 0.0
    state_transition_branch_advantage_mean: float = 0.0
    state_transition_trunk_abs_mass: float = 0.0
    state_transition_branch_abs_mass: float = 0.0
    state_transition_trunk_difference_max: float = 0.0
    state_transition_branch_difference_max: float = 0.0
    state_transition_round09_masks_exact: bool = True
    state_transition_hard_zero_residual_max: float = 0.0
    state_transition_segment_conservation_residual_max: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def per_qa_sign_coherence(per_qa_deltas: Sequence[float]) -> float:
    """Return the scale-invariant sign agreement of detached QA deltas."""
    values = [float(value) for value in per_qa_deltas]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("per-QA deltas must be finite")
    denominator = math.fsum(abs(value) for value in values)
    if denominator == 0.0:
        return 0.0
    coherence = abs(math.fsum(values)) / denominator
    if not math.isfinite(coherence) or coherence < 0.0 or coherence > 1.0 + 1e-12:
        raise RuntimeError("per-QA sign coherence is outside [0, 1]")
    # Guard only the last-bit triangle-inequality overshoot; this does not
    # alter the specified statistic in ordinary finite arithmetic.
    return min(1.0, coherence)


def _qa_sign_coherence_histogram(values: Sequence[float]) -> dict[str, int]:
    labels = ("0", "(0,0.25]", "(0.25,0.5]", "(0.5,0.75]", "(0.75,1)", "1")
    output = {label: 0 for label in labels}
    for value in values:
        if value == 0.0:
            label = "0"
        elif value <= 0.25:
            label = "(0,0.25]"
        elif value <= 0.5:
            label = "(0.25,0.5]"
        elif value <= 0.75:
            label = "(0.5,0.75]"
        elif value < 1.0:
            label = "(0.75,1)"
        else:
            label = "1"
        output[label] += 1
    return output


def _operation_summary(
    advantages: Sequence[Sequence[Optional[float]]],
    operations: Sequence[Sequence[str]],
) -> dict[str, dict[str, float | int]]:
    buckets: dict[str, list[float]] = {}
    for rollout_values, rollout_ops in zip(advantages, operations):
        for value, operation in zip(rollout_values, rollout_ops):
            if value is not None:
                buckets.setdefault(str(operation), []).append(float(value))
    output: dict[str, dict[str, float | int]] = {}
    for operation in sorted(set(buckets).union({"ADD", "UPDATE", "DELETE", "NOOP"})):
        values = buckets.get(operation, [])
        output[operation] = {
            "count": len(values),
            "mean": statistics.fmean(values) if values else 0.0,
            "mean_abs": statistics.fmean(abs(value) for value in values) if values else 0.0,
            "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        }
    return output


def compare_action_routing_to_baseline(
    *,
    candidate: Sequence[Sequence[Optional[float]]],
    baseline: Sequence[Sequence[Optional[float]]],
    pair_rollout_indices: Sequence[int],
    normalization_epsilon: float = 1e-6,
) -> ActionRoutingComparison:
    """Compare final detached weights with exact mask/alignment checks."""
    if not (
        len(candidate) == len(baseline) == len(pair_rollout_indices)
    ):
        raise ValueError("routing comparison pair counts differ")
    if (
        not math.isfinite(float(normalization_epsilon))
        or normalization_epsilon <= 0.0
    ):
        raise ValueError("routing comparison epsilon must be positive")
    differences: list[float] = []
    changed_trajectories: set[int] = set()
    for pair_index, (candidate_pair, baseline_pair, rollout_raw) in enumerate(
        zip(candidate, baseline, pair_rollout_indices)
    ):
        if len(candidate_pair) != len(baseline_pair):
            raise ValueError("routing comparison action counts differ")
        if isinstance(rollout_raw, bool) or not isinstance(rollout_raw, int):
            raise ValueError("routing comparison rollout index must be an integer")
        rollout_index = rollout_raw
        if rollout_index < 0:
            raise ValueError("routing comparison rollout index is negative")
        for action_index, (candidate_value, baseline_value) in enumerate(
            zip(candidate_pair, baseline_pair)
        ):
            if (candidate_value is None) != (baseline_value is None):
                raise RuntimeError(
                    "candidate and exact-R9 routing masks differ: "
                    f"pair={pair_index} action={action_index}"
                )
            if candidate_value is None:
                continue
            candidate_numeric = float(candidate_value)
            baseline_numeric = float(baseline_value)
            if not (
                math.isfinite(candidate_numeric)
                and math.isfinite(baseline_numeric)
            ):
                raise ValueError("routing comparison weights must be finite")
            difference = abs(candidate_numeric - baseline_numeric)
            differences.append(difference)
            if difference > normalization_epsilon:
                changed_trajectories.add(rollout_index)
    changed_actions = sum(
        difference > normalization_epsilon for difference in differences
    )
    return ActionRoutingComparison(
        weight_difference_max=max(differences, default=0.0),
        weight_difference_abs_sum=math.fsum(differences),
        changed_action_count=changed_actions,
        changed_trajectory_count=len(changed_trajectories),
        effectively_changed=changed_actions > 0,
        normalization_epsilon=float(normalization_epsilon),
        masks_exact=True,
    )


def group_center_loao_scores(
    scores_by_rollout: Sequence[Sequence[Optional[float]]],
    operations_by_rollout: Sequence[Sequence[str]],
    *,
    min_scored_actions: int = 4,
    min_scored_fraction: float = 0.30,
    zero_var_eps: float = 1e-6,
    advantage_clip: float = 3.0,
) -> GroupCenteredLOAOResult:
    """Normalize sparse LOAO marginals over a complete GRPO rollout group.

    Clipping is followed by zero-mean recentering and, if required, a common
    rescale.  The common rescale preserves zero mean while enforcing the bound;
    clipping each value a second time would silently break the conservation
    invariant.
    """
    if len(scores_by_rollout) != len(operations_by_rollout):
        raise ValueError("score and operation rollout counts differ")
    if min_scored_actions < 1:
        raise ValueError("min_scored_actions must be positive")
    if not 0.0 <= float(min_scored_fraction) <= 1.0:
        raise ValueError("min_scored_fraction must be in [0, 1]")
    if not math.isfinite(float(zero_var_eps)) or zero_var_eps <= 0:
        raise ValueError("zero_var_eps must be finite and positive")
    if not math.isfinite(float(advantage_clip)) or advantage_clip <= 0:
        raise ValueError("advantage_clip must be finite and positive")

    total_actions = 0
    flat: list[float] = []
    for rollout_scores, rollout_ops in zip(scores_by_rollout, operations_by_rollout):
        if len(rollout_scores) != len(rollout_ops):
            raise ValueError("score and operation action counts differ")
        total_actions += len(rollout_scores)
        for value in rollout_scores:
            if value is None:
                continue
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError("LOAO scores must be finite or None")
            flat.append(numeric)

    scored = len(flat)
    coverage = scored / max(1, total_actions)
    marginal_mean = statistics.fmean(flat) if flat else 0.0
    marginal_std = statistics.pstdev(flat) if len(flat) > 1 else 0.0
    gate_reason = "active"
    if scored < min_scored_actions:
        gate_reason = "insufficient_scored_actions"
    elif coverage < min_scored_fraction:
        gate_reason = "insufficient_scored_fraction"
    elif marginal_std < zero_var_eps:
        gate_reason = "zero_variance"

    if gate_reason != "active":
        sparse = tuple(
            tuple(0.0 if value is not None else None for value in rollout)
            for rollout in scores_by_rollout
        )
        return GroupCenteredLOAOResult(
            action_advantages=sparse,
            active=False,
            gate_reason=gate_reason,
            scored_action_count=scored,
            total_action_count=total_actions,
            scored_action_fraction=coverage,
            marginal_mean=marginal_mean,
            marginal_std=marginal_std,
            advantage_mean=0.0,
            advantage_std=0.0,
            clipped_fraction=0.0,
            by_operation=_operation_summary(sparse, operations_by_rollout),
        )

    raw = [(value - marginal_mean) / (marginal_std + 1e-8) for value in flat]
    clipped_fraction = sum(abs(value) > advantage_clip for value in raw) / len(raw)
    bounded = [max(-advantage_clip, min(advantage_clip, value)) for value in raw]
    bounded_mean = statistics.fmean(bounded)
    bounded = [value - bounded_mean for value in bounded]
    max_abs = max(abs(value) for value in bounded)
    if max_abs > advantage_clip:
        scale = advantage_clip / max_abs
        bounded = [value * scale for value in bounded]
    if abs(sum(bounded)) > 1e-8 * max(1, len(bounded)):
        raise RuntimeError("group-centered LOAO advantages do not conserve zero mean")

    cursor = 0
    routed: list[tuple[Optional[float], ...]] = []
    for rollout in scores_by_rollout:
        values: list[Optional[float]] = []
        for score in rollout:
            if score is None:
                values.append(None)
            else:
                values.append(float(bounded[cursor]))
                cursor += 1
        routed.append(tuple(values))
    if cursor != len(bounded):
        raise RuntimeError("failed to route every scored LOAO advantage")

    return GroupCenteredLOAOResult(
        action_advantages=tuple(routed),
        active=True,
        gate_reason="active",
        scored_action_count=scored,
        total_action_count=total_actions,
        scored_action_fraction=coverage,
        marginal_mean=marginal_mean,
        marginal_std=marginal_std,
        advantage_mean=statistics.fmean(bounded),
        advantage_std=statistics.pstdev(bounded) if len(bounded) > 1 else 0.0,
        clipped_fraction=clipped_fraction,
        by_operation=_operation_summary(routed, operations_by_rollout),
    )


def route_group_centered_fallback(
    *,
    local_action_advantages: Sequence[Sequence[Optional[float]]],
    pair_rollout_indices: Sequence[int],
    rollout_group_advantages: Sequence[float],
    local_credit_active: bool,
) -> GroupFallbackRoutingResult:
    """Route one group-centered trajectory advantage to missing local actions.

    Each completion pair belongs to exactly one rollout in the G-way group.
    When the sparse LOAO pool is active, its observed advantages are preserved
    and only ``None`` entries receive the corresponding rollout's ordinary
    group-centered GRPO advantage.  When the LOAO pool fails its group gate,
    none of its zero placeholders are causal credit, so every strict action
    receives the group fallback.  No reward is recomputed and all supplied
    values are treated as detached scalar targets by the caller.
    """
    if len(local_action_advantages) != len(pair_rollout_indices):
        raise ValueError("action-advantage and pair-rollout counts differ")
    group = [float(value) for value in rollout_group_advantages]
    if not group or any(not math.isfinite(value) for value in group):
        raise ValueError("rollout group advantages must be finite and nonempty")

    routed: list[tuple[float, ...]] = []
    fallback_values: list[float] = []
    local_observed = 0
    local_routed = 0
    total = 0
    for pair_values, rollout_index_raw in zip(
        local_action_advantages, pair_rollout_indices
    ):
        rollout_index = int(rollout_index_raw)
        if rollout_index < 0 or rollout_index >= len(group):
            raise ValueError("pair rollout index is outside the GRPO group")
        fallback = group[rollout_index]
        pair_routed: list[float] = []
        for local_value in pair_values:
            total += 1
            if local_value is not None:
                local_observed += 1
                numeric = float(local_value)
                if not math.isfinite(numeric):
                    raise ValueError("local action advantages must be finite or None")
            if local_credit_active and local_value is not None:
                pair_routed.append(float(local_value))
                local_routed += 1
            else:
                pair_routed.append(fallback)
                fallback_values.append(fallback)
        routed.append(tuple(pair_routed))

    fallback_count = len(fallback_values)
    routed_count = sum(len(values) for values in routed)
    if routed_count != total or local_routed + fallback_count != total:
        raise RuntimeError("group fallback failed to route every strict action")
    return GroupFallbackRoutingResult(
        action_advantages=tuple(routed),
        local_credit_active=bool(local_credit_active),
        local_observed_action_count=local_observed,
        local_routed_action_count=local_routed,
        fallback_action_count=fallback_count,
        routed_action_count=routed_count,
        total_action_count=total,
        fallback_action_fraction=fallback_count / max(1, total),
        fallback_advantage_mean=(
            statistics.fmean(fallback_values) if fallback_values else 0.0
        ),
        fallback_advantage_std=(
            statistics.pstdev(fallback_values) if len(fallback_values) > 1 else 0.0
        ),
        fallback_abs_advantage_mass=sum(abs(value) for value in fallback_values),
    )


def route_final_state_anchored_loao(
    *,
    marginal_scores: Sequence[Sequence[Optional[float]]],
    pair_rollout_indices: Sequence[int],
    rollout_group_advantages: Sequence[float],
    min_directional_actions: int = 4,
    normalization_epsilon: float = 1e-6,
    conservation_tolerance: float = 1e-4,
) -> FinalStateAnchoredRoutingResult:
    """Route each rollout's final-state GRPO advantage over its scored actions.

    The final session reward defines the ordinary group-centered trajectory
    advantage ``A_t``.  Exact-replay LOAO marginals only decide how that fixed
    mass is distributed among the trajectory's eligible actions.  Thus local
    counterfactual scale cannot replace or amplify the final-state objective.

    For four or more eligible actions, positive ``A_t`` is routed over the
    positive standardized marginals and negative ``A_t`` over the negative
    standardized marginals.  Small sets and tied directional weights use a
    uniform fallback.  Missing marginals remain ``None`` and receive no policy
    gradient.  Every active trajectory conserves ``sum_i adv_i == A_t``.
    """
    if len(marginal_scores) != len(pair_rollout_indices):
        raise ValueError("marginal-score and pair-rollout counts differ")
    group = [float(value) for value in rollout_group_advantages]
    if not group or any(not math.isfinite(value) for value in group):
        raise ValueError("rollout group advantages must be finite and nonempty")
    if min_directional_actions < 1:
        raise ValueError("min_directional_actions must be positive")
    if (
        not math.isfinite(float(normalization_epsilon))
        or normalization_epsilon <= 0
    ):
        raise ValueError("normalization_epsilon must be finite and positive")
    if (
        not math.isfinite(float(conservation_tolerance))
        or conservation_tolerance < 0
    ):
        raise ValueError("conservation_tolerance must be finite and nonnegative")

    routed: list[list[Optional[float]]] = []
    locations_by_rollout: list[list[tuple[int, int, float]]] = [
        [] for _ in group
    ]
    total_actions = 0
    for pair_index, (pair_scores, rollout_index_raw) in enumerate(zip(
        marginal_scores, pair_rollout_indices
    )):
        rollout_index = int(rollout_index_raw)
        if rollout_index < 0 or rollout_index >= len(group):
            raise ValueError("pair rollout index is outside the GRPO group")
        pair_routed: list[Optional[float]] = []
        for action_index, score in enumerate(pair_scores):
            total_actions += 1
            if score is None:
                pair_routed.append(None)
                continue
            numeric = float(score)
            if not math.isfinite(numeric):
                raise ValueError("LOAO marginal scores must be finite or None")
            pair_routed.append(0.0)
            locations_by_rollout[rollout_index].append(
                (pair_index, action_index, numeric)
            )
        routed.append(pair_routed)

    active_trajectories = 0
    inactive_trajectories = 0
    directional_trajectories = 0
    uniform_small = 0
    uniform_tie = 0
    zero_advantage = 0
    residuals: list[float] = []
    trajectory_abs_mass = 0.0
    routed_abs_mass = 0.0

    for rollout_index, locations in enumerate(locations_by_rollout):
        if not locations:
            inactive_trajectories += 1
            continue
        advantage = group[rollout_index]
        active_trajectories += 1
        trajectory_abs_mass += abs(advantage)
        count = len(locations)

        if advantage == 0.0:
            weights = [0.0] * count
            zero_advantage += 1
        elif count < min_directional_actions:
            weights = [advantage / count] * count
            uniform_small += 1
        else:
            marginals = [location[2] for location in locations]
            mean = statistics.fmean(marginals)
            std = statistics.pstdev(marginals)
            standardized = [
                (marginal - mean) / (std + normalization_epsilon)
                for marginal in marginals
            ]
            direction = (
                [max(0.0, value) for value in standardized]
                if advantage > 0.0
                else [max(0.0, -value) for value in standardized]
            )
            directional_mass = sum(direction)
            if directional_mass <= normalization_epsilon:
                weights = [advantage / count] * count
                uniform_tie += 1
            else:
                weights = [
                    advantage * value / directional_mass for value in direction
                ]
                directional_trajectories += 1

        residual = abs(sum(weights) - advantage)
        if residual > conservation_tolerance:
            raise RuntimeError(
                "final-state anchored action credit violated trajectory-mass "
                f"conservation: rollout={rollout_index} residual={residual}"
            )
        residuals.append(residual)
        routed_abs_mass += sum(abs(value) for value in weights)
        for (pair_index, action_index, _), value in zip(locations, weights):
            routed[pair_index][action_index] = float(value)

    scored_actions = sum(len(locations) for locations in locations_by_rollout)
    routed_actions = sum(
        value is not None for pair_values in routed for value in pair_values
    )
    if routed_actions != scored_actions:
        raise RuntimeError("failed to route every eligible final-state LOAO action")
    if active_trajectories + inactive_trajectories != len(group):
        raise RuntimeError("final-state LOAO trajectory accounting mismatch")

    return FinalStateAnchoredRoutingResult(
        action_advantages=tuple(tuple(values) for values in routed),
        active=(active_trajectories > 0 and routed_abs_mass > normalization_epsilon),
        final_state_anchored=True,
        scored_action_count=scored_actions,
        routed_action_count=routed_actions,
        total_action_count=total_actions,
        scored_action_fraction=scored_actions / max(1, total_actions),
        routed_action_fraction=routed_actions / max(1, total_actions),
        active_trajectory_count=active_trajectories,
        inactive_trajectory_count=inactive_trajectories,
        directional_trajectory_count=directional_trajectories,
        uniform_small_set_trajectory_count=uniform_small,
        uniform_tie_trajectory_count=uniform_tie,
        zero_advantage_trajectory_count=zero_advantage,
        trajectory_abs_advantage_mass=trajectory_abs_mass,
        routed_abs_advantage_mass=routed_abs_mass,
        conservation_residual_max=max(residuals, default=0.0),
        min_directional_actions=min_directional_actions,
        normalization_epsilon=float(normalization_epsilon),
        conservation_tolerance=float(conservation_tolerance),
    )


def route_adaptive_final_state_anchored_loao(
    *,
    marginal_scores: Sequence[Sequence[Optional[float]]],
    operations_by_pair: Sequence[Sequence[str]],
    pair_rollout_indices: Sequence[int],
    rollout_group_advantages: Sequence[float],
    min_directional_actions: int = 4,
    normalization_epsilon: float = 1e-6,
    conservation_tolerance: float = 1e-4,
    segment_mass_allocation: str = "equal_active_segments",
    confidence_shrinkage_constant: Optional[float] = None,
    support_confined_variance_control: bool = False,
    per_qa_deltas_by_pair: Optional[
        Sequence[Sequence[Optional[Sequence[float]]]]
    ] = None,
    qa_sign_coherence_credit: bool = False,
) -> FinalStateAnchoredRoutingResult:
    """Route one final-state advantage through operation-triggered segments.

    UPDATE and DELETE end the current temporal segment. The detached ordinary
    final-session GRPO advantage remains the only utility target. The retained
    Round-06 rule divides it equally over active segments. The density-aware
    rule instead gives each active segment a fraction proportional to its count
    of measured actions. The existing directional router then distributes each
    segment share among that segment's measured actions. When confidence
    shrinkage is enabled, each active segment's directional weights are mixed
    with its uniform mass-conserving baseline using
    ``c = n / (n + confidence_shrinkage_constant)``. The support-confined
    variant instead starts from the retained directional support and mixes its
    normalized directional weights with a uniform distribution over only that
    support. Its parameter-free coefficient is ``1 / (1 + sigma_D)``, where
    ``sigma_D`` is the population standard deviation of the already measured
    raw marginals on the support. The per-QA sign-coherence variant retains
    that exact support-uniform component and coefficient, and replaces only
    each directional magnitude ``d_i`` by ``d_i * rho_i``, where ``rho_i`` is
    the absolute net per-QA delta divided by its absolute per-QA delta mass.
    Thus all estimators change only
    temporal/action routing without another reward call or advantage-mass
    amplification. Unmeasured actions remain masked as ``None``.
    """
    if not (
        len(marginal_scores)
        == len(operations_by_pair)
        == len(pair_rollout_indices)
    ):
        raise ValueError("adaptive score, operation, and pair-rollout counts differ")
    group = [float(value) for value in rollout_group_advantages]
    if not group or any(not math.isfinite(value) for value in group):
        raise ValueError("rollout group advantages must be finite and nonempty")
    if segment_mass_allocation not in {
        "equal_active_segments",
        "scored_action_count",
    }:
        raise ValueError(
            "segment_mass_allocation must be equal_active_segments or "
            "scored_action_count"
        )
    if confidence_shrinkage_constant is not None and (
        not math.isfinite(float(confidence_shrinkage_constant))
        or float(confidence_shrinkage_constant) <= 0.0
    ):
        raise ValueError(
            "confidence_shrinkage_constant must be finite and positive"
        )
    if not isinstance(support_confined_variance_control, bool):
        raise TypeError("support_confined_variance_control must be boolean")
    if not isinstance(qa_sign_coherence_credit, bool):
        raise TypeError("qa_sign_coherence_credit must be boolean")
    if (
        support_confined_variance_control
        and confidence_shrinkage_constant is not None
    ):
        raise ValueError(
            "support-confined variance control and confidence shrinkage are "
            "mutually exclusive"
        )
    if qa_sign_coherence_credit and not support_confined_variance_control:
        raise ValueError(
            "per-QA sign coherence requires support-confined variance control"
        )
    if qa_sign_coherence_credit and per_qa_deltas_by_pair is None:
        raise ValueError("per-QA sign coherence requires per-QA delta metadata")
    if not qa_sign_coherence_credit and per_qa_deltas_by_pair is not None:
        raise ValueError(
            "per-QA delta metadata is accepted only for per-QA sign coherence"
        )
    detached_deltas_by_location: dict[
        tuple[int, int], Optional[tuple[float, ...]]
    ] = {}
    if qa_sign_coherence_credit:
        assert per_qa_deltas_by_pair is not None
        if len(per_qa_deltas_by_pair) != len(marginal_scores):
            raise ValueError("per-QA delta and marginal pair counts differ")
        for pair_index, (pair_scores, pair_deltas) in enumerate(zip(
            marginal_scores, per_qa_deltas_by_pair
        )):
            if len(pair_deltas) != len(pair_scores):
                raise ValueError(
                    "per-QA delta and marginal action counts differ"
                )
            for action_index, (score, deltas_raw) in enumerate(zip(
                pair_scores, pair_deltas
            )):
                if score is None:
                    if deltas_raw is not None:
                        raise ValueError(
                            "unscored action must not have per-QA delta metadata"
                        )
                    detached_deltas_by_location[(pair_index, action_index)] = None
                    continue
                if deltas_raw is None:
                    raise ValueError(
                        "scored action is missing per-QA delta metadata"
                    )
                if isinstance(deltas_raw, (str, bytes)) or not isinstance(
                    deltas_raw, Sequence
                ):
                    raise ValueError(
                        "scored action per-QA delta metadata must be a sequence"
                    )
                deltas = tuple(float(value) for value in deltas_raw)
                if not deltas:
                    raise ValueError(
                        "scored action per-QA delta metadata must be nonempty"
                    )
                if any(not math.isfinite(value) for value in deltas):
                    raise ValueError("per-QA deltas must be finite")
                detached_deltas_by_location[(pair_index, action_index)] = deltas

    # Each entry is (pair index, action index, marginal, operation). Segments
    # preserve the pair/action order used later by token projection.
    segments_by_rollout: list[list[list[tuple[int, int, Optional[float], str]]]] = [
        [] for _ in group
    ]
    current_by_rollout: list[list[tuple[int, int, Optional[float], str]]] = [
        [] for _ in group
    ]
    boundaries_by_rollout = [0 for _ in group]
    total_actions = 0
    for pair_index, (pair_scores, pair_operations, rollout_index_raw) in enumerate(
        zip(marginal_scores, operations_by_pair, pair_rollout_indices)
    ):
        rollout_index = int(rollout_index_raw)
        if rollout_index < 0 or rollout_index >= len(group):
            raise ValueError("pair rollout index is outside the GRPO group")
        if len(pair_scores) != len(pair_operations):
            raise ValueError("adaptive score and operation action counts differ")
        for action_index, (score, operation_raw) in enumerate(
            zip(pair_scores, pair_operations)
        ):
            total_actions += 1
            if score is not None and not math.isfinite(float(score)):
                raise ValueError("LOAO marginal scores must be finite or None")
            operation = str(operation_raw).upper()
            current_by_rollout[rollout_index].append(
                (pair_index, action_index, score, operation)
            )
            if operation in {"UPDATE", "DELETE"}:
                segments_by_rollout[rollout_index].append(
                    current_by_rollout[rollout_index]
                )
                current_by_rollout[rollout_index] = []
                boundaries_by_rollout[rollout_index] += 1
    for rollout_index, current in enumerate(current_by_rollout):
        if current:
            segments_by_rollout[rollout_index].append(current)

    routed: list[list[Optional[float]]] = [
        [None for _ in pair_scores] for pair_scores in marginal_scores
    ]
    pseudo_scores: list[list[Optional[float]]] = []
    pseudo_advantages: list[float] = []
    pseudo_locations: list[list[tuple[int, int]]] = []
    pseudo_rollout_indices: list[int] = []
    pseudo_per_qa_deltas: list[
        list[Optional[tuple[float, ...]]]
    ] = []
    logical_segments_by_trajectory: list[int] = []
    active_segments_by_trajectory: list[int] = []
    active_trajectories = 0
    inactive_trajectories = 0
    active_segment_scored_action_counts: list[int] = []
    active_segment_mass_fractions: list[float] = []

    for rollout_index, segments in enumerate(segments_by_rollout):
        logical_segments_by_trajectory.append(len(segments))
        scored_counts = [
            sum(item[2] is not None for item in segment) for segment in segments
        ]
        active_count = sum(count > 0 for count in scored_counts)
        total_scored = sum(scored_counts)
        active_segments_by_trajectory.append(active_count)
        if active_count:
            active_trajectories += 1
        else:
            inactive_trajectories += 1
        for segment, scored_count in zip(segments, scored_counts):
            is_active = scored_count > 0
            if not is_active:
                mass_fraction = 0.0
            elif segment_mass_allocation == "equal_active_segments":
                mass_fraction = 1.0 / active_count
            else:
                mass_fraction = scored_count / total_scored
            segment_share = group[rollout_index] * mass_fraction
            pseudo_scores.append([item[2] for item in segment])
            pseudo_advantages.append(segment_share if is_active else 0.0)
            pseudo_locations.append([(item[0], item[1]) for item in segment])
            pseudo_rollout_indices.append(rollout_index)
            if qa_sign_coherence_credit:
                pseudo_per_qa_deltas.append([
                    detached_deltas_by_location[(item[0], item[1])]
                    for item in segment
                ])
            if is_active:
                active_segment_scored_action_counts.append(scored_count)
                active_segment_mass_fractions.append(mass_fraction)

    # Each segment is one pseudo rollout. The retained router therefore applies
    # unchanged within a segment, including its small-set and tie fallbacks.
    if pseudo_scores:
        segment_result = route_final_state_anchored_loao(
            marginal_scores=pseudo_scores,
            pair_rollout_indices=list(range(len(pseudo_scores))),
            rollout_group_advantages=pseudo_advantages,
            min_directional_actions=min_directional_actions,
            normalization_epsilon=normalization_epsilon,
            conservation_tolerance=conservation_tolerance,
        )
    else:
        # Preserve the baseline fail-closed empty-action behavior without
        # inventing a pseudo segment or a pseudo advantage.
        segment_result = route_final_state_anchored_loao(
            marginal_scores=marginal_scores,
            pair_rollout_indices=pair_rollout_indices,
            rollout_group_advantages=group,
            min_directional_actions=min_directional_actions,
            normalization_epsilon=normalization_epsilon,
            conservation_tolerance=conservation_tolerance,
        )
    confidence_factors: list[float] = []
    pre_shrinkage_dispersion: list[float] = []
    post_shrinkage_dispersion: list[float] = []
    shrinkage_segment_count = 0
    effective_shrinkage_segment_count = 0
    shrinkage_rollout_indices: set[int] = set()
    post_shrinkage_segment_residuals: list[float] = []
    support_confined_evaluated_segment_count = 0
    support_confined_eligible_segment_count = 0
    support_confined_effective_segment_count = 0
    support_confined_effective_rollout_indices: set[int] = set()
    directional_support_sizes: list[int] = []
    support_dispersions: list[float] = []
    support_mixing_coefficients: list[float] = []
    pre_support_weight_dispersions: list[float] = []
    post_support_weight_dispersions: list[float] = []
    support_routing_modes: list[str] = []
    support_zero_mask_residuals: list[float] = []
    qa_coherence_evaluated_segment_count = 0
    qa_coherence_eligible_segment_count = 0
    qa_coherence_effective_segment_count = 0
    qa_coherence_effective_rollout_indices: set[int] = set()
    qa_coherence_all_values: list[float] = []
    qa_coherence_by_segment: list[tuple[float, ...]] = []
    pre_coherence_directional_distributions: list[tuple[float, ...]] = []
    post_coherence_directional_distributions: list[tuple[float, ...]] = []
    coherence_weighted_directional_sums: list[float] = []
    qa_coherence_routing_modes: list[str] = []
    qa_coherence_weighted_zero_fallback_segment_count = 0
    qa_coherence_zero_mask_residuals: list[float] = []
    routed_segment_values: list[tuple[Optional[float], ...]] = []
    for segment_index, segment_values_raw in enumerate(
        segment_result.action_advantages
    ):
        segment_values = list(segment_values_raw)
        scored_indices = [
            index for index, value in enumerate(segment_values) if value is not None
        ]
        if scored_indices and confidence_shrinkage_constant is not None:
            count = len(scored_indices)
            confidence = count / (count + float(confidence_shrinkage_constant))
            target_mass = float(pseudo_advantages[segment_index])
            baseline = target_mass / count
            original = [float(segment_values[index]) for index in scored_indices]
            shrunk = [
                (1.0 - confidence) * baseline + confidence * value
                for value in original
            ]
            for index, value in zip(scored_indices, shrunk):
                segment_values[index] = float(value)
            pre_dispersion = statistics.pstdev(original) if count > 1 else 0.0
            post_dispersion = statistics.pstdev(shrunk) if count > 1 else 0.0
            confidence_factors.append(confidence)
            pre_shrinkage_dispersion.append(pre_dispersion)
            post_shrinkage_dispersion.append(post_dispersion)
            shrinkage_segment_count += 1
            if pre_dispersion - post_dispersion > normalization_epsilon:
                effective_shrinkage_segment_count += 1
                shrinkage_rollout_indices.add(
                    pseudo_rollout_indices[segment_index]
                )
            residual = abs(sum(shrunk) - target_mass)
            if residual > conservation_tolerance:
                raise RuntimeError(
                    "confidence shrinkage violated segment-mass conservation: "
                    f"segment={segment_index} residual={residual}"
                )
            post_shrinkage_segment_residuals.append(residual)
        elif scored_indices and support_confined_variance_control:
            support_confined_evaluated_segment_count += 1
            target_mass = float(pseudo_advantages[segment_index])
            original = [float(segment_values[index]) for index in scored_indices]
            segment_coherences: list[float] = []
            if qa_sign_coherence_credit:
                qa_coherence_evaluated_segment_count += 1
                if segment_index >= len(pseudo_per_qa_deltas):
                    raise RuntimeError(
                        "per-QA delta metadata lost adaptive segment alignment"
                    )
                segment_metadata = pseudo_per_qa_deltas[segment_index]
                if len(segment_metadata) != len(segment_values):
                    raise RuntimeError(
                        "per-QA delta metadata lost adaptive action alignment"
                    )
                for index in scored_indices:
                    deltas = segment_metadata[index]
                    if deltas is None:
                        raise RuntimeError(
                            "scored adaptive action lost per-QA delta metadata"
                        )
                    segment_coherences.append(per_qa_sign_coherence(deltas))
                qa_coherence_all_values.extend(segment_coherences)
                qa_coherence_by_segment.append(tuple(segment_coherences))
            directional_values: list[float] = []
            support_local_indices: list[int] = []
            support_raw_marginals: list[float] = []
            routing_mode = "round06_fallback"
            coherence_routing_mode = "round09_fallback"
            pre_coherence_distribution: tuple[float, ...] = ()
            post_coherence_distribution: tuple[float, ...] = ()
            coherence_weighted_directional_sum = 0.0

            # Reconstruct the exact retained Round-06 support test. Segments on
            # its small-set, tie, or zero-advantage paths remain byte-semantically
            # unchanged; variance control is only meaningful after Round 06 has
            # admitted a sign-matched directional support.
            if target_mass == 0.0:
                routing_mode = "round06_zero_advantage"
            elif len(scored_indices) < min_directional_actions:
                routing_mode = "round06_small_set"
            else:
                raw_marginals = [
                    float(pseudo_scores[segment_index][index])
                    for index in scored_indices
                ]
                marginal_mean = statistics.fmean(raw_marginals)
                marginal_std = statistics.pstdev(raw_marginals)
                standardized = [
                    (value - marginal_mean)
                    / (marginal_std + normalization_epsilon)
                    for value in raw_marginals
                ]
                directional_values = (
                    [max(0.0, value) for value in standardized]
                    if target_mass > 0.0
                    else [max(0.0, -value) for value in standardized]
                )
                directional_mass = sum(directional_values)
                if directional_mass <= normalization_epsilon:
                    routing_mode = "round06_tie"
                    directional_values = []
                else:
                    support_local_indices = [
                        index
                        for index, value in enumerate(directional_values)
                        if value > 0.0
                    ]
                    support_raw_marginals = [
                        raw_marginals[index] for index in support_local_indices
                    ]
                    routing_mode = "round06_single_support"

            support_size = len(support_local_indices)
            support_dispersion = (
                statistics.pstdev(support_raw_marginals)
                if len(support_raw_marginals) > 1
                else 0.0
            )
            mixing_coefficient = 1.0
            pre_support_dispersion = (
                statistics.pstdev(
                    [original[index] for index in support_local_indices]
                )
                if support_size > 1
                else 0.0
            )
            post_support_dispersion = pre_support_dispersion

            if support_size >= 2:
                support_confined_eligible_segment_count += 1
                directional_mass = sum(directional_values)
                mixing_coefficient = 1.0 / (1.0 + support_dispersion)
                support_uniform_mass = target_mass / support_size
                round09_support_values = [
                    (1.0 - mixing_coefficient) * support_uniform_mass
                    + mixing_coefficient
                    * target_mass
                    * directional_values[index]
                    / directional_mass
                    for index in support_local_indices
                ]
                new_support_values = round09_support_values
                if qa_sign_coherence_credit:
                    qa_coherence_eligible_segment_count += 1
                    pre_coherence_distribution = tuple(
                        directional_values[index] / directional_mass
                        for index in support_local_indices
                    )
                    coherence_weighted_values = [
                        directional_values[index] * segment_coherences[index]
                        for index in support_local_indices
                    ]
                    coherence_weighted_directional_sum = sum(
                        coherence_weighted_values
                    )
                    if (
                        coherence_weighted_directional_sum
                        <= normalization_epsilon
                    ):
                        # The proposal's numerical fallback is the exact R9
                        # segment, including its support-uniform component.
                        qa_coherence_weighted_zero_fallback_segment_count += 1
                        post_coherence_distribution = (
                            pre_coherence_distribution
                        )
                        coherence_routing_mode = (
                            "round09_zero_weighted_directional_fallback"
                        )
                    else:
                        post_coherence_distribution = tuple(
                            value / coherence_weighted_directional_sum
                            for value in coherence_weighted_values
                        )
                        new_support_values = [
                            (1.0 - mixing_coefficient) * support_uniform_mass
                            + mixing_coefficient * target_mass * probability
                            for probability in post_coherence_distribution
                        ]
                        if max(
                            abs(new - old)
                            for new, old in zip(
                                new_support_values, round09_support_values
                            )
                        ) > normalization_epsilon:
                            qa_coherence_effective_segment_count += 1
                            qa_coherence_effective_rollout_indices.add(
                                pseudo_rollout_indices[segment_index]
                            )
                            coherence_routing_mode = "qa_sign_coherence"
                        else:
                            coherence_routing_mode = (
                                "qa_sign_coherence_identity"
                            )
                support_set = set(support_local_indices)
                support_positions = {
                    local_index: position
                    for position, local_index in enumerate(support_local_indices)
                }
                for local_index, scored_index in enumerate(scored_indices):
                    if local_index in support_set:
                        segment_values[scored_index] = float(
                            new_support_values[support_positions[local_index]]
                        )
                    else:
                        segment_values[scored_index] = 0.0
                routing_mode = (
                    coherence_routing_mode
                    if qa_sign_coherence_credit
                    else "support_confined_variance_control"
                )
                post_support_dispersion = statistics.pstdev(new_support_values)
                zero_mask_residual = max(
                    (
                        abs(float(segment_values[scored_indices[index]]))
                        for index in range(len(scored_indices))
                        if index not in support_set
                    ),
                    default=0.0,
                )
                support_zero_mask_residuals.append(zero_mask_residual)
                if qa_sign_coherence_credit:
                    qa_coherence_zero_mask_residuals.append(zero_mask_residual)
                if zero_mask_residual != 0.0:
                    raise RuntimeError(
                        "support-confined routing assigned mass outside the "
                        "directional support"
                    )
                if max(
                    abs(float(segment_values[index]) - old)
                    for index, old in zip(scored_indices, original)
                ) > normalization_epsilon:
                    support_confined_effective_segment_count += 1
                    support_confined_effective_rollout_indices.add(
                        pseudo_rollout_indices[segment_index]
                    )

                residual = abs(
                    sum(float(segment_values[index]) for index in scored_indices)
                    - target_mass
                )
                if residual > conservation_tolerance:
                    raise RuntimeError(
                        "support-confined variance control violated segment-mass "
                        f"conservation: segment={segment_index} residual={residual}"
                    )
                post_shrinkage_segment_residuals.append(residual)

            if qa_sign_coherence_credit:
                if support_size < 2:
                    coherence_routing_mode = f"exact_round09:{routing_mode}"
                pre_coherence_directional_distributions.append(
                    pre_coherence_distribution
                )
                post_coherence_directional_distributions.append(
                    post_coherence_distribution
                )
                coherence_weighted_directional_sums.append(
                    coherence_weighted_directional_sum
                )
                qa_coherence_routing_modes.append(coherence_routing_mode)

            directional_support_sizes.append(support_size)
            support_dispersions.append(support_dispersion)
            support_mixing_coefficients.append(mixing_coefficient)
            pre_support_weight_dispersions.append(pre_support_dispersion)
            post_support_weight_dispersions.append(post_support_dispersion)
            support_routing_modes.append(routing_mode)
        elif scored_indices:
            original = [float(segment_values[index]) for index in scored_indices]
            dispersion = (
                statistics.pstdev(original) if len(original) > 1 else 0.0
            )
            confidence_factors.append(1.0)
            pre_shrinkage_dispersion.append(dispersion)
            post_shrinkage_dispersion.append(dispersion)
        routed_segment_values.append(tuple(segment_values))

    for locations, segment_values in zip(
        pseudo_locations, routed_segment_values
    ):
        if len(locations) != len(segment_values):
            raise RuntimeError("adaptive segment routing lost an action")
        for (pair_index, action_index), value in zip(locations, segment_values):
            routed[pair_index][action_index] = value

    residuals: list[float] = []
    trajectory_abs_mass = 0.0
    routed_abs_mass = 0.0
    scored_state_modifying = 0
    nonzero_state_modifying = 0
    values_by_rollout: list[list[float]] = [[] for _ in group]
    for pair_values, pair_operations, rollout_index_raw in zip(
        routed, operations_by_pair, pair_rollout_indices
    ):
        rollout_index = int(rollout_index_raw)
        for value, operation_raw in zip(pair_values, pair_operations):
            if value is None:
                continue
            numeric = float(value)
            values_by_rollout[rollout_index].append(numeric)
            if str(operation_raw).upper() in {"UPDATE", "DELETE"}:
                scored_state_modifying += 1
                nonzero_state_modifying += int(abs(numeric) > normalization_epsilon)
    for rollout_index, values in enumerate(values_by_rollout):
        if not values:
            continue
        advantage = group[rollout_index]
        residual = abs(sum(values) - advantage)
        if residual > conservation_tolerance:
            raise RuntimeError(
                "adaptive final-state credit violated trajectory-mass "
                f"conservation: rollout={rollout_index} residual={residual}"
            )
        residuals.append(residual)
        trajectory_abs_mass += abs(advantage)
        routed_abs_mass += sum(abs(value) for value in values)

    scored_actions = sum(
        value is not None for pair in marginal_scores for value in pair
    )
    routed_actions = sum(value is not None for pair in routed for value in pair)
    if routed_actions != scored_actions:
        raise RuntimeError("adaptive routing failed to route every scored action")
    logical_segment_count = sum(logical_segments_by_trajectory)
    active_segment_count = sum(active_segments_by_trajectory)
    return FinalStateAnchoredRoutingResult(
        action_advantages=tuple(tuple(values) for values in routed),
        active=(active_trajectories > 0 and routed_abs_mass > normalization_epsilon),
        final_state_anchored=True,
        scored_action_count=scored_actions,
        routed_action_count=routed_actions,
        total_action_count=total_actions,
        scored_action_fraction=scored_actions / max(1, total_actions),
        routed_action_fraction=routed_actions / max(1, total_actions),
        active_trajectory_count=active_trajectories,
        inactive_trajectory_count=inactive_trajectories,
        # These legacy counters count routing units; routing_unit_scope makes
        # the adaptive interpretation explicit in every serialized log.
        directional_trajectory_count=segment_result.directional_trajectory_count,
        uniform_small_set_trajectory_count=(
            segment_result.uniform_small_set_trajectory_count
        ),
        uniform_tie_trajectory_count=segment_result.uniform_tie_trajectory_count,
        zero_advantage_trajectory_count=sum(
            bool(values) and group[index] == 0.0
            for index, values in enumerate(values_by_rollout)
        ),
        trajectory_abs_advantage_mass=trajectory_abs_mass,
        routed_abs_advantage_mass=routed_abs_mass,
        conservation_residual_max=max(residuals, default=0.0),
        min_directional_actions=min_directional_actions,
        normalization_epsilon=float(normalization_epsilon),
        conservation_tolerance=float(conservation_tolerance),
        routing_unit_scope="adaptive_segment",
        adaptive_temporal_boundaries=True,
        logical_segment_count=logical_segment_count,
        active_segment_count=active_segment_count,
        inactive_segment_count=logical_segment_count - active_segment_count,
        state_modifying_boundary_count=sum(boundaries_by_rollout),
        multi_segment_trajectory_count=sum(
            count > 1 for count in logical_segments_by_trajectory
        ),
        trajectories_with_state_modifying_actions=sum(
            count > 0 for count in boundaries_by_rollout
        ),
        segment_conservation_residual_max=max(
            segment_result.conservation_residual_max,
            max(post_shrinkage_segment_residuals, default=0.0),
        ),
        scored_state_modifying_action_count=scored_state_modifying,
        nonzero_state_modifying_action_count=nonzero_state_modifying,
        logical_segments_by_trajectory=tuple(logical_segments_by_trajectory),
        active_segments_by_trajectory=tuple(active_segments_by_trajectory),
        segment_mass_allocation=segment_mass_allocation,
        active_segment_scored_action_counts=tuple(
            active_segment_scored_action_counts
        ),
        active_segment_mass_fractions=tuple(active_segment_mass_fractions),
        confidence_shrinkage_active=(confidence_shrinkage_constant is not None),
        confidence_shrinkage_constant=(
            float(confidence_shrinkage_constant)
            if confidence_shrinkage_constant is not None
            else 0.0
        ),
        confidence_shrinkage_segment_count=shrinkage_segment_count,
        confidence_shrinkage_effective_segment_count=(
            effective_shrinkage_segment_count
        ),
        confidence_shrinkage_trajectory_count=len(shrinkage_rollout_indices),
        active_segment_confidence_factors=tuple(confidence_factors),
        active_segment_pre_shrinkage_dispersion=tuple(
            pre_shrinkage_dispersion
        ),
        active_segment_post_shrinkage_dispersion=tuple(
            post_shrinkage_dispersion
        ),
        support_confined_variance_control_active=(
            support_confined_variance_control
        ),
        support_confined_evaluated_segment_count=(
            support_confined_evaluated_segment_count
        ),
        support_confined_eligible_segment_count=(
            support_confined_eligible_segment_count
        ),
        support_confined_effective_segment_count=(
            support_confined_effective_segment_count
        ),
        support_confined_effective_trajectory_count=len(
            support_confined_effective_rollout_indices
        ),
        active_segment_directional_support_sizes=tuple(
            directional_support_sizes
        ),
        active_segment_support_dispersions=tuple(support_dispersions),
        active_segment_support_mixing_coefficients=tuple(
            support_mixing_coefficients
        ),
        active_segment_pre_support_weight_dispersions=tuple(
            pre_support_weight_dispersions
        ),
        active_segment_post_support_weight_dispersions=tuple(
            post_support_weight_dispersions
        ),
        active_segment_support_routing_modes=tuple(support_routing_modes),
        support_confined_zero_mask_residual_max=max(
            support_zero_mask_residuals, default=0.0
        ),
        qa_sign_coherence_active=qa_sign_coherence_credit,
        qa_sign_coherence_evaluated_segment_count=(
            qa_coherence_evaluated_segment_count
        ),
        qa_sign_coherence_eligible_segment_count=(
            qa_coherence_eligible_segment_count
        ),
        qa_sign_coherence_effective_segment_count=(
            qa_coherence_effective_segment_count
        ),
        qa_sign_coherence_effective_trajectory_count=len(
            qa_coherence_effective_rollout_indices
        ),
        qa_sign_coherence_action_count=len(qa_coherence_all_values),
        qa_sign_coherence_non_unity_action_count=sum(
            value < 1.0 for value in qa_coherence_all_values
        ),
        qa_sign_coherence_non_unity_segment_count=sum(
            any(value < 1.0 for value in segment)
            for segment in qa_coherence_by_segment
        ),
        qa_sign_coherence_zero_action_count=sum(
            value == 0.0 for value in qa_coherence_all_values
        ),
        qa_sign_coherence_weighted_zero_fallback_segment_count=(
            qa_coherence_weighted_zero_fallback_segment_count
        ),
        active_segment_qa_sign_coherences=tuple(qa_coherence_by_segment),
        active_segment_pre_coherence_directional_distributions=tuple(
            pre_coherence_directional_distributions
        ),
        active_segment_post_coherence_directional_distributions=tuple(
            post_coherence_directional_distributions
        ),
        active_segment_coherence_weighted_directional_sums=tuple(
            coherence_weighted_directional_sums
        ),
        active_segment_qa_sign_coherence_routing_modes=tuple(
            qa_coherence_routing_modes
        ),
        qa_sign_coherence_histogram=_qa_sign_coherence_histogram(
            qa_coherence_all_values
        ) if qa_sign_coherence_credit else {},
        qa_sign_coherence_zero_mask_residual_max=max(
            qa_coherence_zero_mask_residuals, default=0.0
        ),
        qa_sign_coherence_stop_gradient_metadata=qa_sign_coherence_credit,
    )


def apply_state_transition_trunk_branch_credit(
    *,
    round09: FinalStateAnchoredRoutingResult,
    marginal_scores: Sequence[Sequence[Optional[float]]],
    operations_by_pair: Sequence[Sequence[str]],
    pair_rollout_indices: Sequence[int],
    rollout_group_advantages: Sequence[float],
    trunk_fraction: float = 0.5,
    normalization_epsilon: float = 1e-6,
    conservation_tolerance: float = 1e-4,
) -> FinalStateAnchoredRoutingResult:
    """Apply the Round-13 state-transition trunk/branch estimator.

    ``round09`` must be an independently routed Round-09 adaptive,
    support-confined result over the exact same scored action mask.  For an
    eligible logical segment, the sole scored UPDATE/DELETE action receives a
    fixed ``trunk_fraction`` of the segment's already-conserved final-state
    mass.  The remaining mass is renormalized over the nonzero, same-sign
    Round-09 branch support.  Every ineligible segment is byte-numerically
    identical to ``round09`` and no unscored action is admitted.

    This is a detached routing transform.  It never samples another policy or
    changes the final-session reward, trajectory mass, action order, or state
    transition semantics.
    """
    if not (
        len(marginal_scores)
        == len(operations_by_pair)
        == len(pair_rollout_indices)
        == len(round09.action_advantages)
    ):
        raise ValueError(
            "trunk/branch score, operation, rollout, and Round-09 counts differ"
        )
    group = [float(value) for value in rollout_group_advantages]
    if not group or any(not math.isfinite(value) for value in group):
        raise ValueError("rollout group advantages must be finite and nonempty")
    if (
        not math.isfinite(float(trunk_fraction))
        or not 0.0 < float(trunk_fraction) < 1.0
    ):
        raise ValueError("trunk_fraction must be finite and strictly between 0 and 1")
    if (
        not math.isfinite(float(normalization_epsilon))
        or normalization_epsilon <= 0.0
    ):
        raise ValueError("normalization_epsilon must be finite and positive")
    if (
        not math.isfinite(float(conservation_tolerance))
        or conservation_tolerance < 0.0
    ):
        raise ValueError("conservation_tolerance must be finite and nonnegative")

    candidate = [list(values) for values in round09.action_advantages]
    segments_by_rollout: list[list[list[
        tuple[int, int, Optional[float], str, Optional[float]]
    ]]] = [[] for _ in group]
    current_by_rollout: list[list[
        tuple[int, int, Optional[float], str, Optional[float]]
    ]] = [[] for _ in group]
    for pair_index, (
        pair_scores,
        pair_operations,
        pair_round09,
        rollout_index_raw,
    ) in enumerate(zip(
        marginal_scores,
        operations_by_pair,
        round09.action_advantages,
        pair_rollout_indices,
    )):
        rollout_index = int(rollout_index_raw)
        if rollout_index < 0 or rollout_index >= len(group):
            raise ValueError("pair rollout index is outside the GRPO group")
        if not (
            len(pair_scores) == len(pair_operations) == len(pair_round09)
        ):
            raise ValueError("trunk/branch pair action counts differ")
        for action_index, (score_raw, operation_raw, weight_raw) in enumerate(zip(
            pair_scores, pair_operations, pair_round09
        )):
            if score_raw is not None and not math.isfinite(float(score_raw)):
                raise ValueError("trunk/branch marginal scores must be finite or None")
            if weight_raw is not None and not math.isfinite(float(weight_raw)):
                raise ValueError("Round-09 action weights must be finite or None")
            if (score_raw is None) != (weight_raw is None):
                raise RuntimeError(
                    "Round-09 result and marginal scores have different masks"
                )
            operation = str(operation_raw).upper()
            current_by_rollout[rollout_index].append((
                pair_index,
                action_index,
                score_raw,
                operation,
                weight_raw,
            ))
            if operation in {"UPDATE", "DELETE"}:
                segments_by_rollout[rollout_index].append(
                    current_by_rollout[rollout_index]
                )
                current_by_rollout[rollout_index] = []
    for rollout_index, current in enumerate(current_by_rollout):
        if current:
            segments_by_rollout[rollout_index].append(current)

    evaluated = 0
    scored_trunks = 0
    sign_matched = 0
    eligible = 0
    effective = 0
    effective_rollouts: set[int] = set()
    trunk_values: list[float] = []
    branch_values: list[float] = []
    trunk_abs_mass = 0.0
    branch_abs_mass = 0.0
    trunk_difference_max = 0.0
    branch_difference_max = 0.0
    hard_zero_residuals: list[float] = []
    segment_residuals: list[float] = []

    for rollout_index, segments in enumerate(segments_by_rollout):
        for segment in segments:
            numeric = [item for item in segment if item[4] is not None]
            if not numeric:
                continue
            trunks = [
                item for item in segment if item[3] in {"UPDATE", "DELETE"}
            ]
            if len(trunks) != 1:
                continue
            evaluated += 1
            trunk = trunks[0]
            if trunk[2] is None or trunk[4] is None:
                continue
            scored_trunks += 1
            segment_mass = math.fsum(float(item[4]) for item in numeric)
            trunk_marginal = float(trunk[2])
            if (
                abs(segment_mass) <= normalization_epsilon
                or abs(trunk_marginal) <= normalization_epsilon
                or segment_mass * trunk_marginal <= 0.0
            ):
                continue
            sign_matched += 1
            branches = [
                item
                for item in numeric
                if (item[0], item[1]) != (trunk[0], trunk[1])
                and abs(float(item[4])) > normalization_epsilon
                and float(item[4]) * segment_mass > 0.0
            ]
            branch_round09_mass = math.fsum(float(item[4]) for item in branches)
            if not branches or abs(branch_round09_mass) <= normalization_epsilon:
                continue
            eligible += 1

            trunk_target = float(trunk_fraction) * segment_mass
            branch_target = (1.0 - float(trunk_fraction)) * segment_mass
            for pair_index, action_index, _, _, value in numeric:
                candidate[pair_index][action_index] = 0.0
            candidate[trunk[0]][trunk[1]] = trunk_target
            scale = branch_target / branch_round09_mass
            for pair_index, action_index, _, _, value in branches:
                candidate[pair_index][action_index] = float(value) * scale
            branch_keys = {(item[0], item[1]) for item in branches}
            hard_zero_residuals.extend(
                abs(float(candidate[item[0]][item[1]]))
                for item in numeric
                if (item[0], item[1]) != (trunk[0], trunk[1])
                and (item[0], item[1]) not in branch_keys
            )

            candidate_branch_mass = math.fsum(
                float(candidate[item[0]][item[1]]) for item in branches
            )
            residual = abs(trunk_target + candidate_branch_mass - segment_mass)
            if residual > conservation_tolerance:
                raise RuntimeError(
                    "trunk/branch credit violated segment-mass conservation: "
                    f"rollout={rollout_index} residual={residual}"
                )
            segment_residuals.append(residual)
            trunk_delta = abs(trunk_target - float(trunk[4]))
            branch_delta = max(
                (
                    abs(
                        float(candidate[item[0]][item[1]]) - float(item[4])
                    )
                    for item in numeric
                    if (item[0], item[1]) != (trunk[0], trunk[1])
                ),
                default=0.0,
            )
            trunk_difference_max = max(trunk_difference_max, trunk_delta)
            branch_difference_max = max(branch_difference_max, branch_delta)
            trunk_values.append(trunk_target)
            branch_values.append(candidate_branch_mass)
            trunk_abs_mass += abs(trunk_target)
            branch_abs_mass += abs(candidate_branch_mass)
            if (
                trunk_delta > normalization_epsilon
                and branch_delta > normalization_epsilon
            ):
                effective += 1
                effective_rollouts.add(rollout_index)

    masks_exact = all(
        (candidate_value is None) == (baseline_value is None)
        for candidate_pair, baseline_pair in zip(
            candidate, round09.action_advantages
        )
        for candidate_value, baseline_value in zip(candidate_pair, baseline_pair)
    )
    if not masks_exact:
        raise RuntimeError("trunk/branch credit changed the Round-09 action mask")

    values_by_rollout: list[list[float]] = [[] for _ in group]
    routed_abs_mass = 0.0
    nonzero_state_modifying = 0
    for pair_values, pair_operations, rollout_index_raw in zip(
        candidate, operations_by_pair, pair_rollout_indices
    ):
        rollout_index = int(rollout_index_raw)
        for value, operation_raw in zip(pair_values, pair_operations):
            if value is None:
                continue
            numeric_value = float(value)
            values_by_rollout[rollout_index].append(numeric_value)
            routed_abs_mass += abs(numeric_value)
            if (
                str(operation_raw).upper() in {"UPDATE", "DELETE"}
                and abs(numeric_value) > normalization_epsilon
            ):
                nonzero_state_modifying += 1
    trajectory_residuals: list[float] = []
    for rollout_index, values in enumerate(values_by_rollout):
        if not values:
            continue
        residual = abs(math.fsum(values) - group[rollout_index])
        if residual > conservation_tolerance:
            raise RuntimeError(
                "trunk/branch credit violated trajectory-mass conservation: "
                f"rollout={rollout_index} residual={residual}"
            )
        trajectory_residuals.append(residual)

    return replace(
        round09,
        action_advantages=tuple(tuple(values) for values in candidate),
        routed_abs_advantage_mass=routed_abs_mass,
        conservation_residual_max=max(trajectory_residuals, default=0.0),
        segment_conservation_residual_max=max(
            segment_residuals,
            default=round09.segment_conservation_residual_max,
        ),
        nonzero_state_modifying_action_count=nonzero_state_modifying,
        state_transition_trunk_branch_active=True,
        state_transition_trunk_fraction=float(trunk_fraction),
        state_transition_evaluated_segment_count=evaluated,
        state_transition_scored_trunk_count=scored_trunks,
        state_transition_sign_matched_segment_count=sign_matched,
        state_transition_eligible_segment_count=eligible,
        state_transition_effective_segment_count=effective,
        state_transition_effective_trajectory_count=len(effective_rollouts),
        state_transition_trunk_advantage_mean=(
            statistics.fmean(trunk_values) if trunk_values else 0.0
        ),
        state_transition_branch_advantage_mean=(
            statistics.fmean(branch_values) if branch_values else 0.0
        ),
        state_transition_trunk_abs_mass=trunk_abs_mass,
        state_transition_branch_abs_mass=branch_abs_mass,
        state_transition_trunk_difference_max=trunk_difference_max,
        state_transition_branch_difference_max=branch_difference_max,
        state_transition_round09_masks_exact=masks_exact,
        state_transition_hard_zero_residual_max=max(
            hard_zero_residuals, default=0.0
        ),
        state_transition_segment_conservation_residual_max=max(
            segment_residuals, default=0.0
        ),
    )


def project_action_mass_to_tokens(
    *,
    offsets_by_completion: Sequence[Sequence[Sequence[int]]],
    field_spans_by_completion: Sequence[Sequence[ActionFieldSpans]],
    action_advantages: Sequence[Sequence[Optional[float]]],
) -> ActionTokenProjection:
    """Route equal total credit mass to every scored strict action object."""
    if not (
        len(offsets_by_completion)
        == len(field_spans_by_completion)
        == len(action_advantages)
    ):
        raise ValueError("completion counts differ")
    outputs: list[tuple[float, ...]] = []
    residuals: list[float] = []
    scored_actions = 0
    scored_tokens = 0
    for offsets, spans, advantages in zip(
        offsets_by_completion, field_spans_by_completion, action_advantages
    ):
        if len(spans) != len(advantages):
            raise ValueError("field span and action advantage counts differ")
        output = [0.0] * len(offsets)
        occupied: set[int] = set()
        for action_index, (field, advantage) in enumerate(zip(spans, advantages)):
            if advantage is None:
                continue
            start, end = field.action_span
            indices: list[int] = []
            for token_index, pair in enumerate(offsets):
                if len(pair) != 2:
                    raise ValueError("each token offset must contain start and end")
                token_start, token_end = int(pair[0]), int(pair[1])
                if token_start < 0 or token_end < token_start:
                    raise ValueError("token offsets must be ordered and nonnegative")
                if token_end > token_start and token_start >= start and token_end <= end:
                    indices.append(token_index)
            if not indices:
                raise RuntimeError(f"action {action_index} received no completion tokens")
            if occupied.intersection(indices):
                raise RuntimeError("strict action token spans overlap")
            occupied.update(indices)
            mass = float(advantage)
            per_token = mass / len(indices)
            for token_index in indices:
                output[token_index] = per_token
            reconstructed = sum(output[token_index] for token_index in indices)
            residuals.append(abs(reconstructed - mass))
            scored_actions += 1
            scored_tokens += len(indices)
        outputs.append(tuple(output))
    return ActionTokenProjection(
        token_advantages=tuple(outputs),
        scored_actions=scored_actions,
        scored_tokens=scored_tokens,
        token_mass_residual_max=max(residuals, default=0.0),
    )
