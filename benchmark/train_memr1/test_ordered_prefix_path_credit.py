from __future__ import annotations

import json
import math
import random
from dataclasses import replace

import pytest

from action_counterfactuals import (
    capture_canonical_executor_trace,
    leave_one_action_out_trace,
    omit_ordered_action_prefix_trace,
)
from action_difference_rewards import (
    ActionDifferenceReward,
    ActionDifferenceRewardBatch,
    OrderedPrefixScoreCacheEntry,
    attach_ordered_prefix_diagnostics,
    difference_diagnostic_rows,
    score_ordered_prefix_deletion_paths,
)
from hierarchical_credit import CoalitionActionAttribution, QAActionContribution
from memory_ops import apply_manager_action, parse_manager_batch
from train_manager_grpo_episodes import linked_ordered_prefix_activation_evidence


def _strict_memory(text: str, source_id: str) -> dict:
    return {
        "text": text,
        "metadata": {
            "memory_type": "fact",
            "topic": "ordered-prefix-test",
            "main_subject": "user",
            "participants": ["user"],
            "event_time": {"value": "not_stated", "type": "not_stated"},
            "date": "2026-01-01",
            "timestamp": "2026-01-01",
            "session_id": "ordered-prefix-test",
            "source_dialogue_ids": [source_id],
            "source_image_ids": [],
            "retrieval_keywords": ["ordered-prefix-test"],
            "temporal_status": "current",
            "previous_state": "",
        },
        "images": [],
    }


def _trace(action_count: int = 3):
    completion = json.dumps({
        "actions": [
            {
                "operation": "ADD",
                "target_memory_indices": [],
                "memory": _strict_memory(f"added-{index}", f"D:{index}"),
            }
            for index in range(action_count)
        ]
    }, separators=(",", ":"))
    batch = parse_manager_batch(completion)
    post_records, action_log = apply_manager_action(
        [], {"text": "new observation"}, batch, related_old_memories=[]
    )
    trace = capture_canonical_executor_trace(
        completion=completion,
        parsed_batch=batch,
        pre_records=[],
        related_old_memories=[],
        new_observation={"text": "new observation"},
        post_records=post_records,
        action_log=action_log,
    )
    assert trace.credit_eligible, trace.credit_ineligibility_reason
    return trace


def _attributions(
    eligible_qas: tuple[tuple[int, ...], ...],
) -> tuple[CoalitionActionAttribution, ...]:
    output = []
    for action_index, qa_indices in enumerate(eligible_qas):
        output.append(CoalitionActionAttribution(
            action_index=action_index,
            operation="ADD",
            # One shared nonempty provenance ID creates one transitive component.
            provenance_ids=("D:shared",),
            contributions=tuple(
                QAActionContribution(
                    qa_index=qa_index,
                    clue_ids=("D:shared",),
                    contributed_clue_ids=("D:shared",),
                    evidence_share=1.0,
                    reward_contribution=None,
                )
                for qa_index in qa_indices
            ),
            local_score=0.0,
            used_by_retrieval=True,
            is_duplicate=False,
        ))
    return tuple(output)


def _singleton_batch(
    eligible_qas: tuple[tuple[int, ...], ...] = ((0,), (1,), (0, 1)),
    singleton_scores: tuple[float, ...] = (0.05, 0.10, -0.025),
    total_qas: int = 4,
) -> ActionDifferenceRewardBatch:
    results = []
    for action_index, (qa_indices, score) in enumerate(
        zip(eligible_qas, singleton_scores)
    ):
        per_qa_delta = score * total_qas / len(qa_indices)
        results.append(ActionDifferenceReward(
            action_index=action_index,
            operation="ADD",
            eligible_qa_indices=qa_indices,
            selection_priority=float(len(eligible_qas) - action_index),
            full_subset_mean_f1=1.0,
            counterfactual_subset_mean_f1=1.0 - per_qa_delta,
            per_qa_deltas=tuple(per_qa_delta for _ in qa_indices),
            episode_mean_difference=score,
            bounded_difference=score,
            eligibility_sources=("action_retrieval_provenance",),
            target_provenance_ids=(),
            all_eligible_qa_count=len(qa_indices),
        ))
    selected = tuple(range(len(results)))
    return ActionDifferenceRewardBatch(
        total_qas=total_qas,
        selection_strategy="evidence_priority_v1",
        eligible_actions=selected,
        budget_selected_actions=selected,
        selected_actions=selected,
        skipped_by_budget=(),
        scorer_calls=len(results),
        answer_qa_calls=sum(len(row.eligible_qa_indices) for row in results),
        max_answer_qa_calls=16,
        eligible_qas_skipped_by_budget=0,
        eligible_operation_distribution={"ADD": len(results)},
        budget_selected_operation_distribution={"ADD": len(results)},
        scored_operation_distribution={"ADD": len(results)},
        nonzero_marginal_operation_distribution={"ADD": len(results)},
        operation_priority_gate_passed=True,
        results=tuple(results),
    )


def _case():
    trace = _trace()
    singleton = _singleton_batch()
    eligible_qas = tuple(row.eligible_qa_indices for row in singleton.results)
    qa_group = [{"qa_index": index} for index in range(singleton.total_qas)]
    full_per_qa = [
        {"qa_index": index, "f1": 1.0}
        for index in range(singleton.total_qas)
    ]
    return {
        "trace": trace,
        "interventions": leave_one_action_out_trace(trace),
        "attributions": _attributions(eligible_qas),
        "singleton_batch": singleton,
        "qa_group": qa_group,
        "full_per_qa": full_per_qa,
        "speaker_a": "A",
        "speaker_b": "B",
        "qa_channel": "current",
        "scorer_identity": "ordered-prefix-test-scorer",
        "scorer_version": "v1",
    }


class _EffectScorer:
    """Return fixed-support per-QA values encoding a requested episode effect."""

    def __init__(
        self,
        d_values: tuple[float, ...],
        *,
        episode_qa_count: int = 4,
        malformed_call: int | None = None,
        nonfinite_call: int | None = None,
    ) -> None:
        prefix_banks = (
            ("added-1", "added-2"),
            ("added-2",),
            (),
        )
        self.effects = dict(zip(prefix_banks, d_values))
        self.episode_qa_count = episode_qa_count
        self.malformed_call = malformed_call
        self.nonfinite_call = nonfinite_call
        self.calls: list[tuple[tuple[str, ...], tuple[int, ...]]] = []

    def score_group(self, records, qa_group, speaker_a, speaker_b):
        assert speaker_a == "A" and speaker_b == "B"
        bank = tuple(str(row["text"]) for row in records)
        qa_indices = tuple(int(row["qa_index"]) for row in qa_group)
        call_index = len(self.calls)
        self.calls.append((bank, qa_indices))
        if call_index == self.malformed_call:
            qa_indices = qa_indices[:-1]
        effect = self.effects[bank]
        per_qa_delta = effect * self.episode_qa_count / len(qa_group)
        f1 = 1.0 - per_qa_delta
        if call_index == self.nonfinite_call:
            f1 = float("nan")
        return {
            "per_qa": [
                {"qa_index": qa_index, "f1": f1}
                for qa_index in qa_indices
            ]
        }


def _score(d_values=(0.15, 0.35, 0.40), **overrides):
    kwargs = _case()
    scorer = overrides.pop("scorer", _EffectScorer(tuple(d_values)))
    kwargs.update(overrides)
    return score_ordered_prefix_deletion_paths(scorer=scorer, **kwargs), scorer, kwargs


def test_fixed_support_nested_prefixes_telescoping_and_exact_replay() -> None:
    path, scorer, kwargs = _score()
    assert path.scored_component_count == path.effective_component_count == 1
    assert path.fallback_component_count == 0
    assert path.scorer_calls == 3
    assert path.answer_qa_calls == 6
    assert path.stop_gradient_metadata is True

    component = path.components[0]
    assert component.action_indices == (0, 1, 2)
    assert component.ordered_prefixes == ((0,), (0, 1), (0, 1, 2))
    assert component.qa_indices == (0, 1)
    assert all(qa_indices == (0, 1) for _, qa_indices in scorer.calls)
    assert component.d_values == pytest.approx((0.15, 0.35, 0.40))
    assert len(component.per_prefix_qa_deltas) == len(component.ordered_prefixes)
    assert all(
        len(values) == len(component.qa_indices)
        and all(math.isfinite(value) for value in values)
        for values in component.per_prefix_qa_deltas
    )
    assert tuple(
        math.fsum(values) / kwargs["singleton_batch"].total_qas
        for values in component.per_prefix_qa_deltas
    ) == pytest.approx(component.d_values)
    assert component.path_scores == pytest.approx((0.15, 0.20, 0.05))
    assert math.fsum(component.path_scores) == pytest.approx(component.d_values[-1])
    assert component.telescoping_residual <= 1e-12
    assert path.path_scores_by_action == pytest.approx({0: 0.15, 1: 0.20, 2: 0.05})

    trace = kwargs["trace"]
    expected_banks = (
        ("added-1", "added-2"),
        ("added-2",),
        (),
    )
    for prefix, expected_bank in zip(component.ordered_prefixes, expected_banks):
        first = omit_ordered_action_prefix_trace(trace, prefix)
        second = omit_ordered_action_prefix_trace(trace, prefix)
        assert first == second
        assert first.action_indices == prefix
        assert first.full_replay_match_kind == "exact"
        assert first.full_bank_sha256 == trace.online_post_bank_sha256
        assert tuple(row["text"] for row in first.counterfactual_records) == expected_bank
    with pytest.raises(ValueError, match="at least 1"):
        omit_ordered_action_prefix_trace(trace, ())
    with pytest.raises(ValueError, match="executor order"):
        omit_ordered_action_prefix_trace(trace, (1, 0))


def test_randomized_prefix_effects_telescope_without_clipping() -> None:
    rng = random.Random(1209)
    saw_negative_increment = False
    for _ in range(20):
        expected_d = tuple(rng.uniform(0.0, 0.45) for _ in range(3))
        path, _, _ = _score(expected_d)
        component = path.components[0]
        expected_p = (
            expected_d[0],
            expected_d[1] - expected_d[0],
            expected_d[2] - expected_d[1],
        )
        assert component.d_values == pytest.approx(expected_d, abs=1e-12)
        assert component.path_scores == pytest.approx(expected_p, abs=1e-12)
        assert math.fsum(component.path_scores) == pytest.approx(
            expected_d[-1], abs=1e-12
        )
        assert component.telescoping_residual <= 1e-12
        saw_negative_increment = saw_negative_increment or any(
            value < 0.0 for value in component.path_scores
        )
    assert saw_negative_increment, "randomized coverage must exercise unclipped negatives"


def test_cache_binds_complete_identity_and_scorer_version_and_rejects_collision() -> None:
    cache: dict[str, OrderedPrefixScoreCacheEntry] = {}
    first, first_scorer, _ = _score(cache=cache)
    assert len(first_scorer.calls) == len(cache) == 3
    first_keys = first.components[0].prefix_cache_keys

    second, second_scorer, _ = _score(cache=cache)
    assert second.scorer_calls == 0
    assert second.cache_hits == 3
    assert second_scorer.calls == []
    assert second.components[0].prefix_cache_keys == first_keys

    changed, changed_scorer, _ = _score(cache=cache, scorer_version="v2")
    assert changed.scorer_calls == 3
    assert len(changed_scorer.calls) == 3
    assert len(cache) == 6
    assert set(changed.components[0].prefix_cache_keys).isdisjoint(first_keys)
    assert changed.components[0].scorer_version == "v2"

    collision_key = first_keys[0]
    cache[collision_key] = replace(cache[collision_key], scorer_version="corrupt")
    collision_scorer = _EffectScorer((0.15, 0.35, 0.40))
    with pytest.raises(RuntimeError, match="identity collision"):
        score_ordered_prefix_deletion_paths(
            scorer=collision_scorer, cache=cache, **_case()
        )
    assert collision_scorer.calls == []


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        (
            {"max_scorer_calls": 2, "max_answer_qa_calls": 64},
            "ordered_prefix_scorer_budget_cannot_fit_full_component",
        ),
        (
            {"max_scorer_calls": 4, "max_answer_qa_calls": 5},
            "ordered_prefix_qa_budget_cannot_fit_full_component",
        ),
    ],
)
def test_budget_fallback_is_whole_component_and_never_partially_applied(
    limits, reason
) -> None:
    path, scorer, kwargs = _score(**limits)
    singleton_scores = {
        row.action_index: row.bounded_difference
        for row in kwargs["singleton_batch"].results
    }
    assert scorer.calls == []
    assert path.scorer_calls == path.answer_qa_calls == 0
    assert path.scored_component_count == path.effective_component_count == 0
    assert path.fallback_component_count == 1
    assert path.path_scores_by_action == singleton_scores
    component = path.components[0]
    assert component.fallback_reason == reason
    assert component.d_values == ()
    assert component.path_scores == component.singleton_scores
    assert component.scorer_calls == component.answer_qa_calls == 0


def test_structural_failure_aborts_without_partial_application_or_cache_commit() -> None:
    kwargs = _case()
    snapshot = kwargs["singleton_batch"].to_dict()
    cache: dict[str, OrderedPrefixScoreCacheEntry] = {}
    scorer = _EffectScorer((0.15, 0.35, 0.40), malformed_call=1)
    with pytest.raises(ValueError, match="fixed QA support"):
        score_ordered_prefix_deletion_paths(
            scorer=scorer, cache=cache, **kwargs
        )
    assert kwargs["singleton_batch"].to_dict() == snapshot
    assert cache == {}, "a failed path must not expose a partially committed cache"

    tampered = replace(kwargs["trace"], post_records_json='[{"text":"tampered"}]')
    replay_scorer = _EffectScorer((0.15, 0.35, 0.40))
    with pytest.raises(RuntimeError, match="post-state hash is corrupt"):
        score_ordered_prefix_deletion_paths(
            scorer=replay_scorer,
            cache={},
            **{**kwargs, "trace": tampered},
        )
    assert replay_scorer.calls == []


def test_nonfinite_score_is_structural_and_diagnostics_are_finite_detached() -> None:
    kwargs = _case()
    cache: dict[str, OrderedPrefixScoreCacheEntry] = {}
    bad_scorer = _EffectScorer((0.15, 0.35, 0.40), nonfinite_call=0)
    with pytest.raises(ValueError, match="must be finite"):
        score_ordered_prefix_deletion_paths(
            scorer=bad_scorer, cache=cache, **kwargs
        )
    assert cache == {}

    path, _, good_kwargs = _score()
    singleton_rows = difference_diagnostic_rows(
        episode_identity="dataset:sample:episode",
        rollout_index=0,
        attributions=good_kwargs["attributions"],
        batch=good_kwargs["singleton_batch"],
    )
    diagnostics = attach_ordered_prefix_diagnostics(singleton_rows, path)
    assert len(diagnostics) == 3
    for row in diagnostics:
        assert row["ordered_prefix_stop_gradient_metadata"] is True
        assert row["ordered_prefix_fixed_qa_indices"] == [0, 1]
        assert row["ordered_prefixes"] == [[0], [0, 1], [0, 1, 2]]
        assert row["ordered_prefix_scorer_identity"] == (
            "ordered-prefix-test-scorer"
        )
        assert row["ordered_prefix_scorer_version"] == "v1"
        per_prefix_deltas = row[
            "ordered_prefix_fixed_support_per_prefix_qa_deltas"
        ]
        assert len(per_prefix_deltas) == len(row["ordered_prefixes"])
        assert all(
            len(values) == len(row["ordered_prefix_fixed_qa_indices"])
            and all(isinstance(value, float) and math.isfinite(value) for value in values)
            for values in per_prefix_deltas
        )
        for key in (
            "ordered_prefix_singleton_score",
            "ordered_prefix_path_score",
            "ordered_prefix_path_score_delta",
            "ordered_prefix_path_increment",
            "ordered_prefix_telescoping_residual",
        ):
            value = row[key]
            assert isinstance(value, float)
            assert math.isfinite(value)
            assert not hasattr(value, "requires_grad")
        assert all(math.isfinite(value) for value in row["ordered_prefix_d_values"])
    json.dumps(path.to_dict(), allow_nan=False)
    json.dumps(diagnostics, allow_nan=False)


def _activation_evidence(
    *,
    candidate_scores=((0.2, 0.8, None),),
    baseline_scores=((0.0, 1.0, None),),
    operations=(("ADD", "ADD", "ADD"),),
    candidate_weights=((0.4, 0.6, None),),
    baseline_weights=((0.3, 0.7, None),),
    components=(((0, 1),),),
    rollout_indices=(0,),
    epsilon=1e-6,
):
    return linked_ordered_prefix_activation_evidence(
        candidate_scores=candidate_scores,
        baseline_scores=baseline_scores,
        operations_by_pair=operations,
        candidate_weights=candidate_weights,
        baseline_weights=baseline_weights,
        ordered_components_by_pair=components,
        pair_rollout_indices=rollout_indices,
        epsilon=epsilon,
    )


def test_linked_activation_go_requires_complete_contrast_and_route_same_segment() -> None:
    evidence = _activation_evidence()
    assert evidence["complete_same_segment_component_count"] == 1
    assert evidence["complete_same_segment_trajectory_count"] == 1
    assert evidence["linked_effective_component_count"] == 1
    assert evidence["linked_effective_trajectory_count"] == 1
    assert evidence["centered_score_contrast_delta_max"] > 1e-6
    assert evidence["routed_weight_delta_max"] > 1e-6
    assert evidence["same_rollout_same_segment"] is True
    assert evidence["evidence"] == [{
        "pair_index": 0,
        "rollout_index": 0,
        "logical_segment_index": 0,
        "ordered_component": [0, 1],
        "centered_score_contrast_delta_max": pytest.approx(0.2),
        "routed_weight_delta_max": pytest.approx(0.1),
        "linked_effective": True,
    }]


def test_linked_activation_rejects_component_crossing_update_delete_boundary() -> None:
    evidence = _activation_evidence(
        candidate_scores=((None, 0.2, 0.8),),
        baseline_scores=((None, 0.0, 1.0),),
        operations=(("ADD", "UPDATE", "ADD"),),
        candidate_weights=((None, 0.4, 0.6),),
        baseline_weights=((None, 0.3, 0.7),),
        components=(((1, 2),),),
    )
    assert evidence["complete_same_segment_component_count"] == 0
    assert evidence["linked_effective_component_count"] == 0
    assert evidence["linked_effective_trajectory_count"] == 0
    assert evidence["evidence"] == []


@pytest.mark.parametrize(
    ("candidate_scores", "baseline_scores", "candidate_weights", "baseline_weights"),
    [
        # Contrast without a routed-weight change must not activate.
        (
            ((0.2, 0.8),),
            ((0.0, 1.0),),
            ((0.3, 0.7),),
            ((0.3, 0.7),),
        ),
        # A routed-weight change without centered score contrast must not activate.
        (
            ((0.0, 1.0),),
            ((0.0, 1.0),),
            ((0.4, 0.6),),
            ((0.3, 0.7),),
        ),
    ],
)
def test_linked_activation_rejects_contrast_only_and_route_only(
    candidate_scores, baseline_scores, candidate_weights, baseline_weights
) -> None:
    evidence = _activation_evidence(
        candidate_scores=candidate_scores,
        baseline_scores=baseline_scores,
        operations=(("ADD", "ADD"),),
        candidate_weights=candidate_weights,
        baseline_weights=baseline_weights,
        components=(((0, 1),),),
    )
    assert evidence["complete_same_segment_component_count"] == 1
    assert evidence["linked_effective_component_count"] == 0
    assert evidence["linked_effective_trajectory_count"] == 0
    assert evidence["evidence"][0]["linked_effective"] is False


def test_linked_activation_does_not_join_evidence_across_pairs() -> None:
    evidence = _activation_evidence(
        candidate_scores=((0.2, 0.8), (0.0, 1.0)),
        baseline_scores=((0.0, 1.0), (0.0, 1.0)),
        operations=(("ADD", "ADD"), ("ADD", "ADD")),
        candidate_weights=((0.3, 0.7), (0.4, 0.6)),
        baseline_weights=((0.3, 0.7), (0.3, 0.7)),
        components=(((0, 1),), ((0, 1),)),
        # Even sharing a rollout cannot combine contrast from pair 0 with route
        # evidence from pair 1; linkage is within one pair/logical segment.
        rollout_indices=(0, 0),
    )
    assert evidence["centered_score_contrast_delta_max"] > 1e-6
    assert evidence["routed_weight_delta_max"] > 1e-6
    assert evidence["linked_effective_component_count"] == 0
    assert evidence["linked_effective_trajectory_count"] == 0
    assert all(not row["linked_effective"] for row in evidence["evidence"])


def test_linked_activation_threshold_is_strictly_greater_than_epsilon() -> None:
    epsilon = 1e-6
    evidence = _activation_evidence(
        candidate_scores=((epsilon, -epsilon),),
        baseline_scores=((0.0, 0.0),),
        operations=(("ADD", "ADD"),),
        candidate_weights=((epsilon, -epsilon),),
        baseline_weights=((0.0, 0.0),),
        components=(((0, 1),),),
        epsilon=epsilon,
    )
    assert evidence["centered_score_contrast_delta_max"] == epsilon
    assert evidence["routed_weight_delta_max"] == epsilon
    assert evidence["linked_effective_component_count"] == 0
    assert evidence["evidence"][0]["linked_effective"] is False


@pytest.mark.parametrize(
    ("candidate_scores", "baseline_scores", "candidate_weights", "baseline_weights"),
    [
        (((0.2, None),), ((0.0, 1.0),), ((0.4, 0.6),), ((0.3, 0.7),)),
        (((0.2, 0.8),), ((0.0, 1.0),), ((0.4, None),), ((0.3, 0.7),)),
    ],
)
def test_linked_activation_structural_none_mask_mismatch_aborts(
    candidate_scores, baseline_scores, candidate_weights, baseline_weights
) -> None:
    with pytest.raises(RuntimeError, match="structural masks differ"):
        _activation_evidence(
            candidate_scores=candidate_scores,
            baseline_scores=baseline_scores,
            operations=(("ADD", "ADD"),),
            candidate_weights=candidate_weights,
            baseline_weights=baseline_weights,
            components=(((0, 1),),),
        )
