#!/usr/bin/env python3
"""Bounded downstream difference rewards over executor interventions.

This is an offline orchestration helper.  It intentionally accepts a scorer
object instead of importing/loading an answer model, so selection, scaling,
and failure behavior can be tested without GPUs.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Protocol, Sequence

from action_counterfactuals import (
    ActionBankInterventionSet,
    CanonicalExecutorTrace,
    omit_action_component_trace,
    omit_ordered_action_prefix_trace,
)
from hierarchical_credit import CoalitionActionAttribution, qa_clue_ids


class GroupScorer(Protocol):
    def score_group(
        self,
        records: Sequence[dict[str, Any]],
        qa_group: Sequence[dict[str, Any]],
        speaker_a: str,
        speaker_b: str,
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class ActionDifferenceReward:
    action_index: int
    operation: str
    eligible_qa_indices: tuple[int, ...]
    selection_priority: float
    full_subset_mean_f1: float
    counterfactual_subset_mean_f1: float
    per_qa_deltas: tuple[float, ...]
    episode_mean_difference: float
    bounded_difference: float
    eligibility_sources: tuple[str, ...]
    target_provenance_ids: tuple[str, ...]
    all_eligible_qa_count: int


@dataclass(frozen=True)
class ActionDifferenceRewardBatch:
    total_qas: int
    selection_strategy: str
    eligible_actions: tuple[int, ...]
    budget_selected_actions: tuple[int, ...]
    selected_actions: tuple[int, ...]
    skipped_by_budget: tuple[int, ...]
    scorer_calls: int
    answer_qa_calls: int
    max_answer_qa_calls: int | None
    eligible_qas_skipped_by_budget: int
    eligible_operation_distribution: dict[str, int]
    budget_selected_operation_distribution: dict[str, int]
    scored_operation_distribution: dict[str, int]
    nonzero_marginal_operation_distribution: dict[str, int]
    operation_priority_gate_passed: bool
    results: tuple[ActionDifferenceReward, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CoalitionScoreCacheEntry:
    cache_key_sha256: str
    trace_identity_sha256: str
    action_indices: tuple[int, ...]
    qa_channel: str
    qa_indices: tuple[int, ...]
    joint_episode_mean_difference: float
    per_qa_deltas: tuple[float, ...]
    omission_key_sha256: str
    counterfactual_bank_sha256: str
    intervention_changed_bank: bool


@dataclass(frozen=True)
class CoalitionInteractionComponent:
    action_indices: tuple[int, ...]
    qa_indices: tuple[int, ...]
    cache_key_sha256: str
    trace_identity_sha256: str
    singleton_score_sum: float
    joint_episode_mean_difference: float | None
    interaction_residual: float
    per_action_adjustment: float
    adjusted_scores: tuple[float, ...]
    score_conservation_residual: float
    effective: bool
    scorer_call: bool
    answer_qa_calls: int
    cache_hit: bool
    fallback_reason: str | None
    omission_key_sha256: str | None
    counterfactual_bank_sha256: str | None
    intervention_changed_bank: bool | None


@dataclass(frozen=True)
class CoalitionInteractionBatch:
    adjusted_scores_by_action: dict[int, float]
    candidate_component_count: int
    scored_component_count: int
    fallback_component_count: int
    effective_component_count: int
    scorer_calls: int
    answer_qa_calls: int
    max_components: int
    max_answer_qa_calls: int
    cache_hits: int
    stop_gradient_metadata: bool
    components: tuple[CoalitionInteractionComponent, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OrderedPrefixScoreCacheEntry:
    """One scorer result bound to a complete ordered-prefix identity."""

    cache_key_sha256: str
    trace_identity_sha256: str
    ordered_component: tuple[int, ...]
    ordered_prefix: tuple[int, ...]
    qa_channel: str
    qa_indices: tuple[int, ...]
    scorer_identity: str
    scorer_version: str
    episode_mean_difference: float
    per_qa_deltas: tuple[float, ...]
    omission_key_sha256: str
    counterfactual_bank_sha256: str
    counterfactual_semantic_sha256: str
    intervention_changed_bank: bool


@dataclass(frozen=True)
class OrderedPrefixPathComponent:
    """A complete fixed-support deletion path or an exact-R9 fallback."""

    action_indices: tuple[int, ...]
    qa_indices: tuple[int, ...]
    qa_indices_sha256: str
    trace_identity_sha256: str
    scorer_identity: str
    scorer_version: str
    ordered_prefixes: tuple[tuple[int, ...], ...]
    prefix_cache_keys: tuple[str, ...]
    d_values: tuple[float, ...]
    per_prefix_qa_deltas: tuple[tuple[float, ...], ...]
    singleton_scores: tuple[float, ...]
    path_scores: tuple[float, ...]
    telescoping_residual: float
    effective: bool
    scorer_calls: int
    answer_qa_calls: int
    cache_hits: int
    fallback_reason: str | None
    omission_keys_sha256: tuple[str, ...]
    counterfactual_bank_sha256: tuple[str, ...]
    counterfactual_semantic_sha256: tuple[str, ...]
    full_replay_match_kinds: tuple[str, ...]


@dataclass(frozen=True)
class OrderedPrefixPathBatch:
    """Detached candidate singleton scores plus complete path diagnostics."""

    path_scores_by_action: dict[int, float]
    candidate_component_count: int
    scored_component_count: int
    fallback_component_count: int
    effective_component_count: int
    scorer_calls: int
    answer_qa_calls: int
    max_scorer_calls: int
    max_answer_qa_calls: int
    cache_hits: int
    stop_gradient_metadata: bool
    components: tuple[OrderedPrefixPathComponent, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def difference_decision_scores(
    batch: ActionDifferenceRewardBatch,
    *,
    action_count: int,
) -> tuple[float | None, ...]:
    """Map sparse bounded differences to V3 decision masks without fake zeros.

    This pure adapter is intentionally not wired into the trainer.  It defines
    the post-diagnostic candidate contract: selected actions receive their
    bounded fixed-action score on operation/target fields; every unablated
    action remains ``None`` and therefore cannot alter group normalization.
    """
    if isinstance(action_count, bool) or not isinstance(action_count, int) \
            or action_count < 0:
        raise ValueError("action_count must be a nonnegative integer")
    by_action = {row.action_index: row for row in batch.results}
    if len(by_action) != len(batch.results) or set(by_action) != set(batch.selected_actions):
        raise ValueError("difference results and selected action IDs differ")
    if any(index < 0 or index >= action_count for index in by_action):
        raise ValueError("selected difference action is out of range")
    output: list[float | None] = [None] * action_count
    for action_index, row in by_action.items():
        value = float(row.bounded_difference)
        if not math.isfinite(value):
            raise ValueError("bounded difference must be finite")
        output[action_index] = value
    return tuple(output)


def difference_diagnostic_rows(
    *,
    episode_identity: str,
    rollout_index: int,
    attributions: Sequence[CoalitionActionAttribution],
    batch: ActionDifferenceRewardBatch,
    qa_channel: str = "current",
) -> list[dict[str, Any]]:
    """Flatten selected counterfactuals into an auditable paired-score schema."""
    identity = str(episode_identity).strip()
    if not identity:
        raise ValueError("episode_identity must be nonempty")
    if isinstance(rollout_index, bool) or not isinstance(rollout_index, int) \
            or rollout_index < 0:
        raise ValueError("rollout_index must be a nonnegative integer")
    qa_channel = str(qa_channel).strip()
    if qa_channel not in {"current", "retention"}:
        raise ValueError("qa_channel must be current or retention")
    by_action = {row.action_index: row for row in batch.results}
    if set(by_action) != set(batch.selected_actions):
        raise ValueError("difference results and selected action IDs differ")
    if any(index < 0 or index >= len(attributions) for index in by_action):
        raise ValueError("difference result action index is out of range")
    rows: list[dict[str, Any]] = []
    for action_index in batch.selected_actions:
        difference = by_action[action_index]
        attribution = attributions[action_index]
        if attribution.action_index != action_index:
            raise ValueError("attribution action index is not aligned")
        if attribution.operation != difference.operation:
            raise ValueError("coalition and difference operations differ")
        if len(difference.per_qa_deltas) != len(difference.eligible_qa_indices):
            raise ValueError("per-QA deltas and eligible QA indices differ")
        if (
            len(set(difference.eligible_qa_indices))
            != len(difference.eligible_qa_indices)
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                for index in difference.eligible_qa_indices
            )
        ):
            raise ValueError("eligible QA indices must be unique nonnegative integers")
        if any(not math.isfinite(float(value)) for value in difference.per_qa_deltas):
            raise ValueError("per-QA deltas must be finite")
        rows.append({
            "schema_version": 1,
            "kind": "action_difference_diagnostic_pair_v1",
            "episode_identity": identity,
            "rollout_index": rollout_index,
            "action_index": action_index,
            "qa_channel": qa_channel,
            "operation": difference.operation,
            # A masked coalition action receives no local policy signal.  Use a
            # transparent zero baseline for diagnostic comparison and preserve
            # the mask explicitly instead of pretending it was a measured zero.
            "coalition_score": (
                float(attribution.local_score)
                if attribution.local_score is not None else 0.0
            ),
            "coalition_score_available": attribution.local_score is not None,
            "difference_score": float(difference.bounded_difference),
            "unclipped_difference_score": float(
                difference.episode_mean_difference
            ),
            "selection_priority": float(difference.selection_priority),
            "eligible_qa_indices": list(difference.eligible_qa_indices),
            # These are detached scorer outputs used only as routing metadata.
            # Their order is exactly the eligible_qa_indices order above.
            "per_qa_deltas": list(difference.per_qa_deltas),
            "per_qa_deltas_stop_gradient": True,
            "all_eligible_qa_count": difference.all_eligible_qa_count,
            "scored_eligible_qa_count": len(difference.eligible_qa_indices),
            "eligibility_sources": list(difference.eligibility_sources),
            "target_provenance_ids": list(difference.target_provenance_ids),
        })
    return rows


def attach_coalition_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    coalition: CoalitionInteractionBatch,
) -> list[dict[str, Any]]:
    """Attach detached adjusted scores with strict action-key alignment."""
    by_component: dict[int, CoalitionInteractionComponent] = {}
    for component in coalition.components:
        for action_index in component.action_indices:
            if action_index in by_component:
                raise ValueError("coalition components overlap")
            by_component[action_index] = component
    row_actions = [int(row.get("action_index", -1)) for row in rows]
    if len(set(row_actions)) != len(row_actions):
        raise ValueError("coalition diagnostic action rows are duplicated")
    if set(row_actions) != set(coalition.adjusted_scores_by_action):
        raise ValueError("coalition diagnostics and singleton actions differ")
    output: list[dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        action_index = int(row["action_index"])
        singleton_score = float(row["difference_score"])
        adjusted_score = float(
            coalition.adjusted_scores_by_action[action_index]
        )
        if not math.isfinite(singleton_score) or not math.isfinite(adjusted_score):
            raise ValueError("coalition diagnostic scores must be finite")
        component = by_component.get(action_index)
        row.update({
            "singleton_difference_score": singleton_score,
            "coalition_adjusted_score": adjusted_score,
            "coalition_adjusted_score_delta": adjusted_score - singleton_score,
            "coalition_stop_gradient_metadata": True,
            "coalition_component_action_indices": (
                list(component.action_indices) if component else None
            ),
            "coalition_component_qa_indices": (
                list(component.qa_indices) if component else None
            ),
            "coalition_cache_key_sha256": (
                component.cache_key_sha256 if component else None
            ),
            "coalition_interaction_residual": (
                component.interaction_residual if component else 0.0
            ),
            "coalition_per_action_adjustment": (
                component.per_action_adjustment if component else 0.0
            ),
            "coalition_component_effective": (
                component.effective if component else False
            ),
            "coalition_component_fallback_reason": (
                component.fallback_reason if component else None
            ),
            "coalition_score_conservation_residual": (
                component.score_conservation_residual if component else 0.0
            ),
            "coalition_omission_key_sha256": (
                component.omission_key_sha256 if component else None
            ),
            "coalition_counterfactual_bank_sha256": (
                component.counterfactual_bank_sha256 if component else None
            ),
        })
        output.append(row)
    return output


def _qa_map(rows: Sequence[Mapping[str, Any]], *, label: str) -> dict[int, Mapping[str, Any]]:
    output: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        index = int(row.get("qa_index", -1))
        if index < 0 or index in output:
            raise ValueError(f"{label} has missing or duplicate qa_index")
        output[index] = row
    return output


def provenance_connected_action_components(
    *,
    action_indices: Sequence[int],
    attributions: Sequence[CoalitionActionAttribution],
    interventions: ActionBankInterventionSet,
) -> tuple[tuple[int, ...], ...]:
    """Return deterministic transitive components from label-free metadata."""
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in action_indices
    ):
        raise ValueError("coalition action indices must be integers")
    indices = tuple(sorted(action_indices))
    if len(set(indices)) != len(indices):
        raise ValueError("coalition action indices must be unique")
    if any(index < 0 or index >= len(attributions) for index in indices):
        raise ValueError("coalition action index is out of range")
    if len(interventions.interventions) != len(attributions):
        raise ValueError("interventions and attributions differ in action count")
    for index in indices:
        if (
            attributions[index].action_index != index
            or interventions.interventions[index].action_index != index
        ):
            raise ValueError("coalition action metadata is not index aligned")
    parent = {index: index for index in indices}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        parent[max(left_root, right_root)] = min(left_root, right_root)

    for position, left in enumerate(indices):
        left_provenance = {
            str(value) for value in attributions[left].provenance_ids
            if str(value).strip()
        }
        left_targets = set(
            interventions.interventions[left].target_memory_indices
        )
        for right in indices[position + 1:]:
            right_provenance = {
                str(value) for value in attributions[right].provenance_ids
                if str(value).strip()
            }
            right_targets = set(
                interventions.interventions[right].target_memory_indices
            )
            if (
                left_provenance.intersection(right_provenance)
                or left_targets.intersection(right_targets)
            ):
                union(left, right)

    grouped: dict[int, list[int]] = {}
    for index in indices:
        grouped.setdefault(find(index), []).append(index)
    return tuple(
        tuple(values)
        for _, values in sorted(grouped.items(), key=lambda item: item[1][0])
    )


def _coalition_cache_key(
    *,
    trace_identity_sha256: str,
    action_indices: Sequence[int],
    qa_channel: str,
    qa_indices: Sequence[int],
) -> str:
    payload = {
        "trace_identity_sha256": str(trace_identity_sha256),
        "action_indices": sorted(int(value) for value in action_indices),
        "qa_channel": str(qa_channel),
        "qa_indices": sorted(int(value) for value in qa_indices),
    }
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def score_provenance_coalition_interactions(
    *,
    scorer: GroupScorer,
    trace: CanonicalExecutorTrace,
    interventions: ActionBankInterventionSet,
    attributions: Sequence[CoalitionActionAttribution],
    singleton_batch: ActionDifferenceRewardBatch,
    qa_group: Sequence[dict[str, Any]],
    full_per_qa: Sequence[Mapping[str, Any]],
    speaker_a: str,
    speaker_b: str,
    qa_channel: str,
    max_components: int = 2,
    max_answer_qa_calls: int = 16,
    effectiveness_epsilon: float = 1e-6,
    cache: dict[str, CoalitionScoreCacheEntry] | None = None,
) -> CoalitionInteractionBatch:
    """Adjust fully scored singleton effects using bounded joint omissions."""
    if max_components != 2:
        raise ValueError("coalition scorer-call cap is fixed at two components")
    if max_answer_qa_calls < 0 or max_answer_qa_calls > 16:
        raise ValueError("coalition answer-QA budget must be in [0, 16]")
    if (
        not math.isfinite(float(effectiveness_epsilon))
        or effectiveness_epsilon <= 0.0
    ):
        raise ValueError("coalition effectiveness epsilon must be positive")
    if qa_channel not in {"current", "retention"}:
        raise ValueError("qa_channel must be current or retention")
    if not qa_group:
        raise ValueError("qa_group must not be empty")
    if len(singleton_batch.results) > 4:
        raise ValueError("coalition mode supports at most four singleton actions")
    by_action = {row.action_index: row for row in singleton_batch.results}
    if len(by_action) != len(singleton_batch.results):
        raise ValueError("singleton difference actions are duplicated")
    if set(by_action) != set(singleton_batch.selected_actions):
        raise ValueError("singleton difference results and selected actions differ")
    if any(
        not math.isclose(
            float(row.bounded_difference),
            float(row.episode_mean_difference),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for row in singleton_batch.results
    ):
        raise ValueError(
            "coalition singleton effects must be unclipped full-episode means"
        )
    full_scores = _qa_map(full_per_qa, label="full_per_qa")
    qas = _qa_map(qa_group, label="qa_group")
    if set(full_scores) != set(qas):
        raise ValueError("full per-QA scores and QA group differ")

    fully_scored = tuple(
        row.action_index
        for row in singleton_batch.results
        if len(row.eligible_qa_indices) == row.all_eligible_qa_count
    )
    all_components = provenance_connected_action_components(
        action_indices=fully_scored,
        attributions=attributions,
        interventions=interventions,
    )
    components = tuple(component for component in all_components if len(component) > 1)
    if len(components) > max_components:
        raise RuntimeError("more than two disjoint multi-action components")

    adjusted = {
        action_index: float(row.bounded_difference)
        for action_index, row in by_action.items()
    }
    if any(not math.isfinite(value) for value in adjusted.values()):
        raise ValueError("singleton difference scores must be finite")
    cache_store = cache if cache is not None else {}
    trace_identity = trace.identity_sha256()
    component_rows: list[CoalitionInteractionComponent] = []
    scorer_calls = 0
    answer_qa_calls = 0
    cache_hits = 0
    for component in components:
        qa_indices = tuple(sorted({
            qa_index
            for action_index in component
            for qa_index in by_action[action_index].eligible_qa_indices
        }))
        if not qa_indices or any(index not in qas for index in qa_indices):
            raise ValueError("coalition QA union is empty or misaligned")
        cache_key = _coalition_cache_key(
            trace_identity_sha256=trace_identity,
            action_indices=component,
            qa_channel=qa_channel,
            qa_indices=qa_indices,
        )
        singleton_values = tuple(adjusted[index] for index in component)
        singleton_sum = math.fsum(singleton_values)
        entry = cache_store.get(cache_key)
        remaining = max_answer_qa_calls - answer_qa_calls
        if entry is None and len(qa_indices) > remaining:
            component_rows.append(CoalitionInteractionComponent(
                action_indices=component,
                qa_indices=qa_indices,
                cache_key_sha256=cache_key,
                trace_identity_sha256=trace_identity,
                singleton_score_sum=singleton_sum,
                joint_episode_mean_difference=None,
                interaction_residual=0.0,
                per_action_adjustment=0.0,
                adjusted_scores=singleton_values,
                score_conservation_residual=0.0,
                effective=False,
                scorer_call=False,
                answer_qa_calls=0,
                cache_hit=False,
                fallback_reason="coalition_qa_budget_cannot_fit_full_component",
                omission_key_sha256=None,
                counterfactual_bank_sha256=None,
                intervention_changed_bank=None,
            ))
            continue

        cache_hit = entry is not None
        if entry is None:
            omission = omit_action_component_trace(trace, component)
            scored = scorer.score_group(
                records=list(omission.counterfactual_records),
                qa_group=[dict(qas[index]) for index in qa_indices],
                speaker_a=speaker_a,
                speaker_b=speaker_b,
            )
            counterfactual = _qa_map(
                list(scored.get("per_qa") or []),
                label="coalition counterfactual per_qa",
            )
            if set(counterfactual) != set(qa_indices):
                raise ValueError(
                    "coalition scorer did not return every eligible QA"
                )
            deltas = tuple(
                float(full_scores[index].get("f1", 0.0))
                - float(counterfactual[index].get("f1", 0.0))
                for index in qa_indices
            )
            if any(not math.isfinite(value) for value in deltas):
                raise ValueError("coalition full/counterfactual F1 must be finite")
            joint = math.fsum(deltas) / len(qa_group)
            if not math.isfinite(joint):
                raise ValueError("coalition joint omission effect must be finite")
            entry = CoalitionScoreCacheEntry(
                cache_key_sha256=cache_key,
                trace_identity_sha256=trace_identity,
                action_indices=component,
                qa_channel=qa_channel,
                qa_indices=qa_indices,
                joint_episode_mean_difference=joint,
                per_qa_deltas=deltas,
                omission_key_sha256=omission.omission_key_sha256,
                counterfactual_bank_sha256=(
                    omission.counterfactual_bank_sha256
                ),
                intervention_changed_bank=(
                    omission.intervention_changed_bank
                ),
            )
            cache_store[cache_key] = entry
            scorer_calls += 1
            answer_qa_calls += len(qa_indices)
        else:
            if (
                entry.cache_key_sha256 != cache_key
                or entry.trace_identity_sha256 != trace_identity
                or entry.action_indices != component
                or entry.qa_channel != qa_channel
                or entry.qa_indices != qa_indices
            ):
                raise RuntimeError("coalition score cache alignment mismatch")
            if (
                len(entry.per_qa_deltas) != len(qa_indices)
                or not math.isfinite(float(
                    entry.joint_episode_mean_difference
                ))
                or any(
                    not math.isfinite(float(value))
                    for value in entry.per_qa_deltas
                )
                or not entry.omission_key_sha256
                or not entry.counterfactual_bank_sha256
            ):
                raise RuntimeError("coalition score cache is malformed")
            cache_hits += 1

        joint = float(entry.joint_episode_mean_difference)
        interaction = joint - singleton_sum
        adjustment = interaction / len(component)
        adjusted_values = tuple(value + adjustment for value in singleton_values)
        if any(not math.isfinite(value) for value in adjusted_values):
            raise ValueError("coalition adjusted singleton score must be finite")
        residual = abs(math.fsum(adjusted_values) - joint)
        if residual > 1e-12:
            raise RuntimeError(
                "coalition adjusted scores violated component conservation"
            )
        for action_index, value in zip(component, adjusted_values):
            adjusted[action_index] = value
        component_rows.append(CoalitionInteractionComponent(
            action_indices=component,
            qa_indices=qa_indices,
            cache_key_sha256=cache_key,
            trace_identity_sha256=trace_identity,
            singleton_score_sum=singleton_sum,
            joint_episode_mean_difference=joint,
            interaction_residual=interaction,
            per_action_adjustment=adjustment,
            adjusted_scores=adjusted_values,
            score_conservation_residual=residual,
            effective=(abs(adjustment) > effectiveness_epsilon),
            scorer_call=not cache_hit,
            answer_qa_calls=(0 if cache_hit else len(qa_indices)),
            cache_hit=cache_hit,
            fallback_reason=None,
            omission_key_sha256=entry.omission_key_sha256,
            counterfactual_bank_sha256=entry.counterfactual_bank_sha256,
            intervention_changed_bank=entry.intervention_changed_bank,
        ))

    return CoalitionInteractionBatch(
        adjusted_scores_by_action=adjusted,
        candidate_component_count=len(components),
        scored_component_count=sum(
            row.fallback_reason is None for row in component_rows
        ),
        fallback_component_count=sum(
            row.fallback_reason is not None for row in component_rows
        ),
        effective_component_count=sum(row.effective for row in component_rows),
        scorer_calls=scorer_calls,
        answer_qa_calls=answer_qa_calls,
        max_components=max_components,
        max_answer_qa_calls=max_answer_qa_calls,
        cache_hits=cache_hits,
        stop_gradient_metadata=True,
        components=tuple(component_rows),
    )


def _ordered_prefix_cache_key(
    *,
    trace_identity_sha256: str,
    ordered_component: Sequence[int],
    ordered_prefix: Sequence[int],
    qa_channel: str,
    qa_indices: Sequence[int],
    scorer_identity: str,
    scorer_version: str,
) -> str:
    """Hash every semantic input to one fixed-support prefix score."""
    payload = {
        "trace_identity_sha256": str(trace_identity_sha256),
        "ordered_component": [int(value) for value in ordered_component],
        "ordered_prefix": [int(value) for value in ordered_prefix],
        "qa_channel": str(qa_channel),
        "qa_indices": [int(value) for value in qa_indices],
        "scorer_identity": str(scorer_identity),
        "scorer_version": str(scorer_version),
    }
    return hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _ordered_prefix_qa_hash(qa_indices: Sequence[int]) -> str:
    return hashlib.sha256(
        json.dumps(
            [int(value) for value in qa_indices], separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _validate_ordered_prefix_cache_entry(
    entry: OrderedPrefixScoreCacheEntry,
    *,
    cache_key: str,
    trace_identity: str,
    component: tuple[int, ...],
    prefix: tuple[int, ...],
    qa_channel: str,
    qa_indices: tuple[int, ...],
    scorer_identity: str,
    scorer_version: str,
    total_qas: int,
) -> None:
    if not isinstance(entry, OrderedPrefixScoreCacheEntry):
        raise RuntimeError("ordered-prefix score cache payload has wrong type")
    if (
        entry.cache_key_sha256 != cache_key
        or entry.trace_identity_sha256 != trace_identity
        or entry.ordered_component != component
        or entry.ordered_prefix != prefix
        or entry.qa_channel != qa_channel
        or entry.qa_indices != qa_indices
        or entry.scorer_identity != scorer_identity
        or entry.scorer_version != scorer_version
    ):
        raise RuntimeError("ordered-prefix score cache identity collision")
    if (
        len(entry.per_qa_deltas) != len(qa_indices)
        or not math.isfinite(float(entry.episode_mean_difference))
        or any(not math.isfinite(float(value)) for value in entry.per_qa_deltas)
        or not entry.omission_key_sha256
        or not entry.counterfactual_bank_sha256
        or not entry.counterfactual_semantic_sha256
    ):
        raise RuntimeError("ordered-prefix score cache payload is malformed")
    expected_effect = math.fsum(
        float(value) for value in entry.per_qa_deltas
    ) / total_qas
    if not math.isclose(
        float(entry.episode_mean_difference),
        expected_effect,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "ordered-prefix cache effect mismatches its fixed-support QA deltas"
        )


def score_ordered_prefix_deletion_paths(
    *,
    scorer: GroupScorer,
    trace: CanonicalExecutorTrace,
    interventions: ActionBankInterventionSet,
    attributions: Sequence[CoalitionActionAttribution],
    singleton_batch: ActionDifferenceRewardBatch,
    qa_group: Sequence[dict[str, Any]],
    full_per_qa: Sequence[Mapping[str, Any]],
    speaker_a: str,
    speaker_b: str,
    qa_channel: str,
    scorer_identity: str,
    scorer_version: str,
    max_scorer_calls: int = 4,
    max_answer_qa_calls: int = 64,
    effectiveness_epsilon: float = 1e-6,
    cache: dict[str, OrderedPrefixScoreCacheEntry] | None = None,
) -> OrderedPrefixPathBatch:
    """Score complete canonical deletion paths and atomically replace scores.

    Every component is budgeted as a whole.  All prefix replays are completed
    and repeated for deterministic equality before the first scorer call, and
    no component score is changed until all of its fixed-support scores have
    passed cache, alignment, finiteness, and telescoping checks.
    """
    if isinstance(max_scorer_calls, bool) or not isinstance(max_scorer_calls, int):
        raise TypeError("ordered-prefix scorer-call budget must be an integer")
    if max_scorer_calls < 0 or max_scorer_calls > 4:
        raise ValueError("ordered-prefix scorer-call budget must be in [0, 4]")
    if (
        isinstance(max_answer_qa_calls, bool)
        or not isinstance(max_answer_qa_calls, int)
    ):
        raise TypeError("ordered-prefix answer-QA budget must be an integer")
    if max_answer_qa_calls < 0 or max_answer_qa_calls > 64:
        raise ValueError("ordered-prefix answer-QA budget must be in [0, 64]")
    if (
        not math.isfinite(float(effectiveness_epsilon))
        or effectiveness_epsilon <= 0.0
    ):
        raise ValueError("ordered-prefix effectiveness epsilon must be positive")
    if qa_channel not in {"current", "retention"}:
        raise ValueError("qa_channel must be current or retention")
    scorer_identity = str(scorer_identity).strip()
    scorer_version = str(scorer_version).strip()
    if not scorer_identity or not scorer_version:
        raise ValueError("ordered-prefix scorer identity/version must be nonempty")
    if not qa_group or singleton_batch.total_qas != len(qa_group):
        raise ValueError("ordered-prefix episode QA denominator is misaligned")
    if len(singleton_batch.results) > 4:
        raise ValueError("ordered-prefix mode supports at most four singleton actions")
    if len(interventions.interventions) != len(attributions):
        raise ValueError("interventions and attributions differ in action count")

    by_action = {row.action_index: row for row in singleton_batch.results}
    if len(by_action) != len(singleton_batch.results):
        raise ValueError("singleton difference actions are duplicated")
    if set(by_action) != set(singleton_batch.selected_actions):
        raise ValueError("singleton difference results and selected actions differ")
    if any(
        not math.isclose(
            float(row.bounded_difference),
            float(row.episode_mean_difference),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for row in singleton_batch.results
    ):
        raise ValueError(
            "ordered-prefix singleton effects must be unclipped full-episode means"
        )
    qas = _qa_map(qa_group, label="qa_group")
    full_scores = _qa_map(full_per_qa, label="full_per_qa")
    if set(qas) != set(full_scores):
        raise ValueError("full per-QA scores and QA group differ")

    fully_scored = tuple(
        row.action_index
        for row in singleton_batch.results
        if (
            row.all_eligible_qa_count > 0
            and len(row.eligible_qa_indices) == row.all_eligible_qa_count
        )
    )
    all_components = provenance_connected_action_components(
        action_indices=fully_scored,
        attributions=attributions,
        interventions=interventions,
    )
    components = tuple(row for row in all_components if len(row) > 1)
    if sum(len(component) for component in components) > 4:
        raise RuntimeError("ordered-prefix components exceed four selected actions")

    candidate = {
        action_index: float(row.bounded_difference)
        for action_index, row in by_action.items()
    }
    if any(not math.isfinite(value) for value in candidate.values()):
        raise ValueError("singleton difference scores must be finite")
    cache_store = cache if cache is not None else {}
    trace_identity = trace.identity_sha256()
    rows: list[OrderedPrefixPathComponent] = []
    scorer_calls = 0
    answer_qa_calls = 0
    cache_hits = 0

    for component in components:
        # provenance_connected_action_components preserves executor/action-index
        # order.  Treat any unexpected permutation as structural corruption.
        if component != tuple(sorted(component)):
            raise RuntimeError("ordered-prefix component lost executor order")
        qa_indices = tuple(sorted({
            qa_index
            for action_index in component
            for qa_index in by_action[action_index].eligible_qa_indices
        }))
        if (
            not qa_indices
            or len(qa_indices) > 16
            or any(index not in qas for index in qa_indices)
        ):
            raise ValueError("ordered-prefix fixed QA support is empty or misaligned")
        qa_hash = _ordered_prefix_qa_hash(qa_indices)
        prefixes = tuple(
            component[:position] for position in range(1, len(component) + 1)
        )
        cache_keys = tuple(
            _ordered_prefix_cache_key(
                trace_identity_sha256=trace_identity,
                ordered_component=component,
                ordered_prefix=prefix,
                qa_channel=qa_channel,
                qa_indices=qa_indices,
                scorer_identity=scorer_identity,
                scorer_version=scorer_version,
            )
            for prefix in prefixes
        )
        cached_entries: list[OrderedPrefixScoreCacheEntry | None] = []
        for prefix, key in zip(prefixes, cache_keys):
            entry = cache_store.get(key)
            if entry is not None:
                _validate_ordered_prefix_cache_entry(
                    entry,
                    cache_key=key,
                    trace_identity=trace_identity,
                    component=component,
                    prefix=prefix,
                    qa_channel=qa_channel,
                    qa_indices=qa_indices,
                    scorer_identity=scorer_identity,
                    scorer_version=scorer_version,
                    total_qas=singleton_batch.total_qas,
                )
            cached_entries.append(entry)
        missing_count = sum(entry is None for entry in cached_entries)
        missing_qa_calls = missing_count * len(qa_indices)
        singleton_scores = tuple(candidate[index] for index in component)
        if scorer_calls + missing_count > max_scorer_calls:
            rows.append(OrderedPrefixPathComponent(
                action_indices=component,
                qa_indices=qa_indices,
                qa_indices_sha256=qa_hash,
                trace_identity_sha256=trace_identity,
                scorer_identity=scorer_identity,
                scorer_version=scorer_version,
                ordered_prefixes=prefixes,
                prefix_cache_keys=cache_keys,
                d_values=(),
                per_prefix_qa_deltas=(),
                singleton_scores=singleton_scores,
                path_scores=singleton_scores,
                telescoping_residual=0.0,
                effective=False,
                scorer_calls=0,
                answer_qa_calls=0,
                cache_hits=0,
                fallback_reason="ordered_prefix_scorer_budget_cannot_fit_full_component",
                omission_keys_sha256=(),
                counterfactual_bank_sha256=(),
                counterfactual_semantic_sha256=(),
                full_replay_match_kinds=(),
            ))
            continue
        if answer_qa_calls + missing_qa_calls > max_answer_qa_calls:
            rows.append(OrderedPrefixPathComponent(
                action_indices=component,
                qa_indices=qa_indices,
                qa_indices_sha256=qa_hash,
                trace_identity_sha256=trace_identity,
                scorer_identity=scorer_identity,
                scorer_version=scorer_version,
                ordered_prefixes=prefixes,
                prefix_cache_keys=cache_keys,
                d_values=(),
                per_prefix_qa_deltas=(),
                singleton_scores=singleton_scores,
                path_scores=singleton_scores,
                telescoping_residual=0.0,
                effective=False,
                scorer_calls=0,
                answer_qa_calls=0,
                cache_hits=0,
                fallback_reason="ordered_prefix_qa_budget_cannot_fit_full_component",
                omission_keys_sha256=(),
                counterfactual_bank_sha256=(),
                counterfactual_semantic_sha256=(),
                full_replay_match_kinds=(),
            ))
            continue

        # Complete replay preflight occurs before the first scorer call. Repeat
        # every prefix from the exact pre-state to detect nondeterministic output.
        replays = []
        for prefix in prefixes:
            first = omit_ordered_action_prefix_trace(trace, prefix)
            second = omit_ordered_action_prefix_trace(trace, prefix)
            if first.to_dict() != second.to_dict():
                raise RuntimeError("ordered-prefix replay is nondeterministic")
            if first.action_indices != prefix:
                raise RuntimeError("ordered-prefix replay omitted the wrong prefix")
            replays.append(first)

        entries: list[OrderedPrefixScoreCacheEntry] = []
        pending_cache_entries: list[tuple[str, OrderedPrefixScoreCacheEntry]] = []
        component_scorer_calls = 0
        component_answer_calls = 0
        component_cache_hits = 0
        for prefix, key, replay, cached in zip(
            prefixes, cache_keys, replays, cached_entries
        ):
            entry = cached
            if entry is None:
                scored = scorer.score_group(
                    records=list(replay.counterfactual_records),
                    qa_group=[dict(qas[index]) for index in qa_indices],
                    speaker_a=speaker_a,
                    speaker_b=speaker_b,
                )
                counterfactual = _qa_map(
                    list(scored.get("per_qa") or []),
                    label="ordered-prefix counterfactual per_qa",
                )
                if set(counterfactual) != set(qa_indices):
                    raise ValueError(
                        "ordered-prefix scorer did not return fixed QA support"
                    )
                full_f1: list[float] = []
                counterfactual_f1: list[float] = []
                for index in qa_indices:
                    if (
                        "f1" not in full_scores[index]
                        or "f1" not in counterfactual[index]
                    ):
                        raise ValueError(
                            "ordered-prefix scorer row is missing fixed-support f1"
                        )
                    try:
                        full_value = float(full_scores[index]["f1"])
                        counterfactual_value = float(
                            counterfactual[index]["f1"]
                        )
                    except (TypeError, ValueError) as error:
                        raise ValueError(
                            "ordered-prefix fixed-support f1 must be numeric"
                        ) from error
                    full_f1.append(full_value)
                    counterfactual_f1.append(counterfactual_value)
                deltas = tuple(
                    full_value - counterfactual_value
                    for full_value, counterfactual_value in zip(
                        full_f1, counterfactual_f1
                    )
                )
                if any(not math.isfinite(value) for value in deltas):
                    raise ValueError(
                        "ordered-prefix full/counterfactual F1 must be finite"
                    )
                effect = math.fsum(deltas) / singleton_batch.total_qas
                if not math.isfinite(effect):
                    raise ValueError("ordered-prefix deletion effect must be finite")
                entry = OrderedPrefixScoreCacheEntry(
                    cache_key_sha256=key,
                    trace_identity_sha256=trace_identity,
                    ordered_component=component,
                    ordered_prefix=prefix,
                    qa_channel=qa_channel,
                    qa_indices=qa_indices,
                    scorer_identity=scorer_identity,
                    scorer_version=scorer_version,
                    episode_mean_difference=effect,
                    per_qa_deltas=deltas,
                    omission_key_sha256=replay.omission_key_sha256,
                    counterfactual_bank_sha256=(
                        replay.counterfactual_bank_sha256
                    ),
                    counterfactual_semantic_sha256=(
                        replay.counterfactual_semantic_sha256
                    ),
                    intervention_changed_bank=replay.intervention_changed_bank,
                )
                # Stage cache writes locally. A later malformed prefix must not
                # expose a partially committed component path to the caller.
                pending_cache_entries.append((key, entry))
                component_scorer_calls += 1
                component_answer_calls += len(qa_indices)
            else:
                if (
                    entry.omission_key_sha256 != replay.omission_key_sha256
                    or entry.counterfactual_bank_sha256
                    != replay.counterfactual_bank_sha256
                    or entry.counterfactual_semantic_sha256
                    != replay.counterfactual_semantic_sha256
                    or entry.intervention_changed_bank
                    != replay.intervention_changed_bank
                ):
                    raise RuntimeError(
                        "ordered-prefix cache payload mismatches canonical replay"
                    )
                component_cache_hits += 1
            entries.append(entry)

        d_values = tuple(float(entry.episode_mean_difference) for entry in entries)
        path_scores: list[float] = []
        previous = 0.0
        for value in d_values:
            increment = value - previous
            if not math.isfinite(increment):
                raise ValueError("ordered-prefix path increment must be finite")
            path_scores.append(increment)
            previous = value
        residual = abs(math.fsum(path_scores) - d_values[-1])
        if residual > 1e-12:
            raise RuntimeError("ordered-prefix path violated telescoping conservation")
        # Validate every destination before committing any entry, then publish
        # the complete component cache atomically with respect to exceptions in
        # this routine.
        if any(
            key in cache_store and cache_store[key] != entry
            for key, entry in pending_cache_entries
        ):
            raise RuntimeError("ordered-prefix score cache collision")
        for key, entry in pending_cache_entries:
            cache_store[key] = entry
        for action_index, value in zip(component, path_scores):
            candidate[action_index] = float(value)
        scorer_calls += component_scorer_calls
        answer_qa_calls += component_answer_calls
        cache_hits += component_cache_hits
        rows.append(OrderedPrefixPathComponent(
            action_indices=component,
            qa_indices=qa_indices,
            qa_indices_sha256=qa_hash,
            trace_identity_sha256=trace_identity,
            scorer_identity=scorer_identity,
            scorer_version=scorer_version,
            ordered_prefixes=prefixes,
            prefix_cache_keys=cache_keys,
            d_values=d_values,
            per_prefix_qa_deltas=tuple(
                tuple(float(value) for value in entry.per_qa_deltas)
                for entry in entries
            ),
            singleton_scores=singleton_scores,
            path_scores=tuple(path_scores),
            telescoping_residual=residual,
            effective=any(
                abs(path - singleton) > effectiveness_epsilon
                for path, singleton in zip(path_scores, singleton_scores)
            ),
            scorer_calls=component_scorer_calls,
            answer_qa_calls=component_answer_calls,
            cache_hits=component_cache_hits,
            fallback_reason=None,
            omission_keys_sha256=tuple(
                entry.omission_key_sha256 for entry in entries
            ),
            counterfactual_bank_sha256=tuple(
                entry.counterfactual_bank_sha256 for entry in entries
            ),
            counterfactual_semantic_sha256=tuple(
                entry.counterfactual_semantic_sha256 for entry in entries
            ),
            full_replay_match_kinds=tuple(
                replay.full_replay_match_kind for replay in replays
            ),
        ))

    if scorer_calls > max_scorer_calls or answer_qa_calls > max_answer_qa_calls:
        raise RuntimeError("ordered-prefix scorer budget was exceeded")
    return OrderedPrefixPathBatch(
        path_scores_by_action=candidate,
        candidate_component_count=len(components),
        scored_component_count=sum(row.fallback_reason is None for row in rows),
        fallback_component_count=sum(row.fallback_reason is not None for row in rows),
        effective_component_count=sum(row.effective for row in rows),
        scorer_calls=scorer_calls,
        answer_qa_calls=answer_qa_calls,
        max_scorer_calls=max_scorer_calls,
        max_answer_qa_calls=max_answer_qa_calls,
        cache_hits=cache_hits,
        stop_gradient_metadata=True,
        components=tuple(rows),
    )


def attach_ordered_prefix_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    path: OrderedPrefixPathBatch,
) -> list[dict[str, Any]]:
    """Attach complete detached path metadata with strict action alignment."""
    by_component: dict[int, OrderedPrefixPathComponent] = {}
    position_by_action: dict[int, int] = {}
    for component in path.components:
        for position, action_index in enumerate(component.action_indices):
            if action_index in by_component:
                raise ValueError("ordered-prefix components overlap")
            by_component[action_index] = component
            position_by_action[action_index] = position
    row_actions = [int(row.get("action_index", -1)) for row in rows]
    if len(set(row_actions)) != len(row_actions):
        raise ValueError("ordered-prefix diagnostic action rows are duplicated")
    if set(row_actions) != set(path.path_scores_by_action):
        raise ValueError("ordered-prefix diagnostics and singleton actions differ")
    output: list[dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        action_index = int(row["action_index"])
        singleton = float(row["difference_score"])
        candidate = float(path.path_scores_by_action[action_index])
        if not math.isfinite(singleton) or not math.isfinite(candidate):
            raise ValueError("ordered-prefix diagnostic scores must be finite")
        component = by_component.get(action_index)
        position = position_by_action.get(action_index)
        path_increment = (
            component.path_scores[position]
            if component is not None
            and component.fallback_reason is None
            and position is not None
            else None
        )
        row.update({
            "ordered_prefix_singleton_score": singleton,
            "ordered_prefix_path_score": candidate,
            "ordered_prefix_path_score_delta": candidate - singleton,
            "ordered_prefix_stop_gradient_metadata": True,
            "ordered_prefix_component_action_indices": (
                list(component.action_indices) if component else None
            ),
            "ordered_prefix_fixed_qa_indices": (
                list(component.qa_indices) if component else None
            ),
            "ordered_prefix_fixed_qa_indices_sha256": (
                component.qa_indices_sha256 if component else None
            ),
            "ordered_prefixes": (
                [list(prefix) for prefix in component.ordered_prefixes]
                if component else None
            ),
            "ordered_prefix_d_values": (
                list(component.d_values) if component else None
            ),
            "ordered_prefix_fixed_support_per_prefix_qa_deltas": (
                [list(values) for values in component.per_prefix_qa_deltas]
                if component else None
            ),
            "ordered_prefix_path_increment": path_increment,
            "ordered_prefix_telescoping_residual": (
                component.telescoping_residual if component else 0.0
            ),
            "ordered_prefix_component_effective": (
                component.effective if component else False
            ),
            "ordered_prefix_component_fallback_reason": (
                component.fallback_reason if component else None
            ),
            "ordered_prefix_cache_keys_sha256": (
                list(component.prefix_cache_keys) if component else None
            ),
            "ordered_prefix_trace_identity_sha256": (
                component.trace_identity_sha256 if component else None
            ),
            "ordered_prefix_scorer_identity": (
                component.scorer_identity if component else None
            ),
            "ordered_prefix_scorer_version": (
                component.scorer_version if component else None
            ),
        })
        output.append(row)
    return output


def score_bounded_action_differences(
    *,
    scorer: GroupScorer,
    interventions: ActionBankInterventionSet,
    attributions: Sequence[CoalitionActionAttribution],
    qa_group: Sequence[dict[str, Any]],
    full_per_qa: Sequence[Mapping[str, Any]],
    speaker_a: str,
    speaker_b: str,
    max_ablations: int = 4,
    max_answer_qa_calls: int | None = None,
    absolute_clip: float = 1.0,
    selection_strategy: str = "evidence_priority_v1",
) -> ActionDifferenceRewardBatch:
    """Score selected leave-one-action-out banks on provenance-eligible QAs.

    Selection is deterministic and label-free: actions must change bank state,
    be non-duplicate, and have full-bank retrieval-linked clue evidence.  The
    priority is total evidence share, not observed reward, so a harmful action
    with low full F1 can still be selected.  Only eligible QAs are re-answered;
    their deltas are divided by the complete QA count, matching their
    contribution to the episode mean while treating unscored QAs as unchanged.
    """
    if max_ablations < 1:
        raise ValueError("max_ablations must be positive")
    if max_answer_qa_calls is not None and max_answer_qa_calls < 1:
        raise ValueError("max_answer_qa_calls must be positive when provided")
    if not math.isfinite(float(absolute_clip)) or absolute_clip <= 0:
        raise ValueError("absolute_clip must be finite and positive")
    if selection_strategy not in {
        "evidence_priority_v1",
        "state_modifying_first_v1",
        "state_modifying_only_v1",
    }:
        raise ValueError(f"unsupported selection_strategy={selection_strategy!r}")
    if len(interventions.interventions) != len(attributions):
        raise ValueError("interventions and attributions differ in action count")
    if not qa_group:
        raise ValueError("qa_group must not be empty")

    qas = _qa_map(qa_group, label="qa_group")
    full_scores = _qa_map(full_per_qa, label="full_per_qa")
    candidates: list[
        tuple[float, int, tuple[int, ...], tuple[str, ...], tuple[str, ...]]
    ] = []
    for action_index, (intervention, attribution) in enumerate(
        zip(interventions.interventions, attributions)
    ):
        if intervention.action_index != action_index or attribution.action_index != action_index:
            raise ValueError("action indices are not aligned")
        if (not intervention.intervention_changed_bank
                or attribution.is_duplicate or attribution.operation == "NOOP"):
            continue
        evidence_share_by_qa: dict[int, float] = {}
        action_qa_indices: set[int] = set()
        if attribution.used_by_retrieval:
            for contribution in attribution.contributions:
                if not contribution.contributed_clue_ids:
                    continue
                qa_index = int(contribution.qa_index)
                action_qa_indices.add(qa_index)
                evidence_share_by_qa[qa_index] = max(
                    evidence_share_by_qa.get(qa_index, 0.0),
                    float(contribution.evidence_share),
                )

        # DELETE has no payload provenance and UPDATE may replace old evidence.
        # The displayed target records are part of the pre-decision snapshot, so
        # their explicit clue provenance is a label-free eligibility source.
        target_provenance = set(intervention.target_provenance_ids)
        target_qa_indices: set[int] = set()
        if target_provenance:
            for qa_index, qa in qas.items():
                clues = set(qa_clue_ids(qa))
                overlap = clues.intersection(target_provenance)
                if not overlap or not clues:
                    continue
                target_qa_indices.add(qa_index)
                evidence_share_by_qa[qa_index] = max(
                    evidence_share_by_qa.get(qa_index, 0.0),
                    len(overlap) / len(clues),
                )

        qa_indices = tuple(sorted(action_qa_indices.union(target_qa_indices)))
        if not qa_indices:
            continue
        missing = [index for index in qa_indices if index not in qas or index not in full_scores]
        if missing:
            raise ValueError(f"eligible QA indices are absent: {missing}")
        sources = tuple(
            source for source, indices in (
                ("action_retrieval_provenance", action_qa_indices),
                ("target_record_provenance", target_qa_indices),
            ) if indices
        )
        priority = sum(evidence_share_by_qa[index] for index in qa_indices)
        candidates.append((
            priority,
            action_index,
            qa_indices,
            sources,
            tuple(sorted(target_provenance)),
        ))

    evidence_ordered = sorted(candidates, key=lambda item: (-item[0], item[1]))
    if selection_strategy in {
        "state_modifying_first_v1", "state_modifying_only_v1"
    }:
        # Preserve Round-04's evidence-priority order within each stratum.  The
        # evolution changes only which eligible actions receive the fixed
        # four-ablation budget; UPDATE and DELETE have no arbitrary ordering.
        state_modifying = [
            item for item in evidence_ordered
            if attributions[item[1]].operation in {"UPDATE", "DELETE"}
        ]
        ordinary = [
            item for item in evidence_ordered
            if attributions[item[1]].operation not in {"UPDATE", "DELETE"}
        ]
        ordered = (
            state_modifying
            if selection_strategy == "state_modifying_only_v1"
            else state_modifying + ordinary
        )
    else:
        state_modifying = []
        ordered = evidence_ordered

    action_candidates = ordered[:max_ablations]
    skipped = list(ordered[max_ablations:])
    budget_selected_ids = tuple(item[1] for item in action_candidates)
    if selection_strategy in {
        "state_modifying_first_v1", "state_modifying_only_v1"
    }:
        selected_state_modifying = sum(
            attributions[index].operation in {"UPDATE", "DELETE"}
            for index in budget_selected_ids
        )
        expected_state_modifying = min(len(state_modifying), max_ablations)
        operation_priority_gate_passed = (
            selected_state_modifying == expected_state_modifying
        )
        if not operation_priority_gate_passed:
            raise AssertionError(
                "state-modifying action skipped at the ablation-budget boundary"
            )
    else:
        operation_priority_gate_passed = True
    results: list[ActionDifferenceReward] = []
    answer_qa_calls = 0
    eligible_qas_skipped_by_budget = 0
    selected = []
    for priority, action_index, qa_indices, sources, target_ids in action_candidates:
        remaining = (
            len(qa_indices)
            if max_answer_qa_calls is None
            else max(0, max_answer_qa_calls - answer_qa_calls)
        )
        scored_qa_indices = tuple(qa_indices[:remaining])
        eligible_qas_skipped_by_budget += len(qa_indices) - len(scored_qa_indices)
        if not scored_qa_indices:
            skipped.append((priority, action_index, qa_indices, sources, target_ids))
            continue
        selected.append(
            (priority, action_index, scored_qa_indices, sources, target_ids)
        )
        qa_subset = [dict(qas[index]) for index in scored_qa_indices]
        scored = scorer.score_group(
            records=list(interventions.interventions[action_index].counterfactual_records),
            qa_group=qa_subset,
            speaker_a=speaker_a,
            speaker_b=speaker_b,
        )
        counterfactual = _qa_map(
            list(scored.get("per_qa") or []), label="counterfactual per_qa"
        )
        answer_qa_calls += len(scored_qa_indices)
        if set(counterfactual) != set(scored_qa_indices):
            raise ValueError("counterfactual scorer did not return every eligible QA")
        full_values = [
            float(full_scores[index].get("f1", 0.0))
            for index in scored_qa_indices
        ]
        counterfactual_values = [
            float(counterfactual[index].get("f1", 0.0))
            for index in scored_qa_indices
        ]
        if any(
            not math.isfinite(value)
            for value in full_values + counterfactual_values
        ):
            raise ValueError("full/counterfactual F1 must be finite")
        per_qa_deltas = tuple(
            full - without
            for full, without in zip(full_values, counterfactual_values)
        )
        episode_difference = sum(per_qa_deltas) / len(qa_group)
        bound = float(absolute_clip)
        results.append(ActionDifferenceReward(
            action_index=action_index,
            operation=attributions[action_index].operation,
            eligible_qa_indices=scored_qa_indices,
            selection_priority=priority,
            full_subset_mean_f1=statistics.fmean(full_values),
            counterfactual_subset_mean_f1=statistics.fmean(counterfactual_values),
            per_qa_deltas=per_qa_deltas,
            episode_mean_difference=episode_difference,
            bounded_difference=max(-bound, min(bound, episode_difference)),
            eligibility_sources=sources,
            target_provenance_ids=target_ids,
            all_eligible_qa_count=len(qa_indices),
        ))

    if max_answer_qa_calls is not None and answer_qa_calls > max_answer_qa_calls:
        raise RuntimeError("answer-QA call budget was exceeded")

    def operation_counts(indices: Sequence[int]) -> dict[str, int]:
        return dict(sorted(Counter(
            attributions[index].operation for index in indices
        ).items()))

    nonzero_indices = tuple(
        row.action_index for row in results
        if abs(float(row.bounded_difference)) > 0.0
    )

    return ActionDifferenceRewardBatch(
        total_qas=len(qa_group),
        selection_strategy=selection_strategy,
        eligible_actions=tuple(item[1] for item in ordered),
        budget_selected_actions=budget_selected_ids,
        selected_actions=tuple(item[1] for item in selected),
        skipped_by_budget=tuple(item[1] for item in skipped),
        scorer_calls=len(results),
        answer_qa_calls=answer_qa_calls,
        max_answer_qa_calls=max_answer_qa_calls,
        eligible_qas_skipped_by_budget=eligible_qas_skipped_by_budget,
        eligible_operation_distribution=operation_counts(
            tuple(item[1] for item in ordered)
        ),
        budget_selected_operation_distribution=operation_counts(
            budget_selected_ids
        ),
        scored_operation_distribution=operation_counts(
            tuple(item[1] for item in selected)
        ),
        nonzero_marginal_operation_distribution=operation_counts(
            nonzero_indices
        ),
        operation_priority_gate_passed=operation_priority_gate_passed,
        results=tuple(results),
    )
