from __future__ import annotations

import json
from dataclasses import replace

import pytest

from action_counterfactuals import (
    ActionBankIntervention,
    ActionBankInterventionSet,
    capture_canonical_executor_trace,
    leave_one_action_out_trace,
)
from action_difference_rewards import (
    _coalition_cache_key,
    ActionDifferenceReward,
    ActionDifferenceRewardBatch,
    attach_coalition_diagnostics,
    difference_decision_scores,
    difference_diagnostic_rows,
    provenance_connected_action_components,
    score_bounded_action_differences,
    score_provenance_coalition_interactions,
)
from hierarchical_credit import (
    CoalitionActionAttribution,
    QAActionContribution,
)
from memory_ops import apply_manager_action, parse_manager_batch


def _intervention(
    index: int, operation: str, marker: str, changed: bool = True,
    target_provenance=(),
):
    return ActionBankIntervention(
        action_index=index,
        operation=operation,
        target_memory_indices=(),
        full_bank_sha256="full",
        counterfactual_bank_sha256=marker,
        full_record_count=2,
        counterfactual_record_count=1,
        intervention_changed_bank=changed,
        counterfactual_records=({"marker": marker},),
        counterfactual_execution={},
        target_provenance_ids=tuple(target_provenance),
    )


def _attribution(index: int, qa_index: int, priority: float, operation: str = "ADD"):
    contribution = QAActionContribution(
        qa_index=qa_index,
        clue_ids=(f"D:{qa_index}",),
        contributed_clue_ids=(f"D:{qa_index}",),
        evidence_share=priority,
        reward_contribution=None,
    )
    return CoalitionActionAttribution(
        action_index=index,
        operation=operation,
        provenance_ids=(f"D:{qa_index}",),
        contributions=(contribution,),
        local_score=0.0,
        used_by_retrieval=True,
        is_duplicate=False,
    )


def _multi_attribution(index: int, qa_indices, priority: float, operation="ADD"):
    contributions = tuple(
        QAActionContribution(
            qa_index=qa_index,
            clue_ids=(f"D:{qa_index}",),
            contributed_clue_ids=(f"D:{qa_index}",),
            evidence_share=priority,
            reward_contribution=None,
        )
        for qa_index in qa_indices
    )
    return CoalitionActionAttribution(
        action_index=index,
        operation=operation,
        provenance_ids=tuple(f"D:{qa_index}" for qa_index in qa_indices),
        contributions=contributions,
        local_score=0.0,
        used_by_retrieval=True,
        is_duplicate=False,
    )
class _FakeScorer:
    def __init__(self, values):
        self.values = values
        self.calls = []

    def score_group(self, records, qa_group, speaker_a, speaker_b):
        marker = records[0]["marker"]
        self.calls.append((marker, [row["qa_index"] for row in qa_group]))
        return {
            "per_qa": [
                {"qa_index": row["qa_index"], "f1": self.values[marker][row["qa_index"]]}
                for row in qa_group
            ]
        }


def _bundle(*items):
    return ActionBankInterventionSet(
        full_records=(),
        full_execution={},
        full_bank_sha256="full",
        interventions=tuple(items),
    )


def test_priority_cap_and_episode_mean_scaling() -> None:
    scorer = _FakeScorer({"without0": {0: 0.2}, "without1": {1: 0.1}})
    result = score_bounded_action_differences(
        scorer=scorer,
        interventions=_bundle(
            _intervention(0, "ADD", "without0"),
            _intervention(1, "UPDATE", "without1"),
        ),
        attributions=[_attribution(0, 0, 1.0), _attribution(1, 1, 0.5, "UPDATE")],
        qa_group=[{"qa_index": 0}, {"qa_index": 1}],
        full_per_qa=[{"qa_index": 0, "f1": 1.0}, {"qa_index": 1, "f1": 0.5}],
        speaker_a="A",
        speaker_b="B",
        max_ablations=1,
    )
    assert result.eligible_actions == (0, 1)
    assert result.selected_actions == (0,)
    assert result.skipped_by_budget == (1,)
    rows = difference_diagnostic_rows(
        episode_identity="domain:sample:episode0",
        rollout_index=3,
        attributions=[_attribution(0, 0, 1.0), _attribution(1, 1, 0.5, "UPDATE")],
        batch=result,
    )
    assert len(rows) == 1
    assert rows[0]["action_index"] == 0
    assert rows[0]["coalition_score"] == 0.0
    assert rows[0]["difference_score"] == 0.4
    assert rows[0]["per_qa_deltas"] == [0.8]
    assert rows[0]["per_qa_deltas_stop_gradient"] is True
    assert result.results[0].per_qa_deltas == (0.8,)
    assert result.scorer_calls == 1
    assert scorer.calls == [("without0", [0])]
    assert result.results[0].episode_mean_difference == 0.4


def test_state_modifying_first_contract_preserves_intra_stratum_priority() -> None:
    scorer = _FakeScorer({
        f"without{index}": {index: 0.0} for index in range(4)
    })
    result = score_bounded_action_differences(
        scorer=scorer,
        interventions=_bundle(
            _intervention(0, "UPDATE", "without0"),
            _intervention(1, "ADD", "without1"),
            _intervention(2, "DELETE", "without2"),
            _intervention(3, "ADD", "without3"),
        ),
        attributions=[
            _attribution(0, 0, 0.2, "UPDATE"),
            _attribution(1, 1, 1.0, "ADD"),
            _attribution(2, 2, 0.8, "DELETE"),
            _attribution(3, 3, 0.6, "ADD"),
        ],
        qa_group=[{"qa_index": index} for index in range(4)],
        full_per_qa=[{"qa_index": index, "f1": 1.0} for index in range(4)],
        speaker_a="A", speaker_b="B",
        max_ablations=2,
        selection_strategy="state_modifying_first_v1",
    )
    # DELETE outranks UPDATE here only because its existing evidence priority
    # is higher; operation type never breaks ties inside the shared stratum.
    assert result.eligible_actions == (2, 0, 1, 3)
    assert result.budget_selected_actions == (2, 0)
    assert result.selected_actions == (2, 0)
    assert result.budget_selected_operation_distribution == {
        "DELETE": 1, "UPDATE": 1,
    }
    assert result.scored_operation_distribution == {"DELETE": 1, "UPDATE": 1}
    assert result.nonzero_marginal_operation_distribution == {
        "DELETE": 1, "UPDATE": 1,
    }
    assert result.operation_priority_gate_passed is True
    assert result.scorer_calls == 2


def test_state_modifying_only_never_falls_back_to_add() -> None:
    scorer = _FakeScorer({
        "without0": {0: 0.0},
        "without1": {1: 0.0},
        "without2": {2: 0.0},
    })
    result = score_bounded_action_differences(
        scorer=scorer,
        interventions=_bundle(
            _intervention(0, "ADD", "without0"),
            _intervention(1, "UPDATE", "without1"),
            _intervention(2, "ADD", "without2"),
        ),
        attributions=[
            _attribution(0, 0, 2.0, "ADD"),
            _attribution(1, 1, 0.2, "UPDATE"),
            _attribution(2, 2, 1.0, "ADD"),
        ],
        qa_group=[{"qa_index": index} for index in range(3)],
        full_per_qa=[
            {"qa_index": index, "f1": 1.0} for index in range(3)
        ],
        speaker_a="A",
        speaker_b="B",
        max_ablations=1,
        selection_strategy="state_modifying_only_v1",
    )
    assert result.eligible_actions == (1,)
    assert result.budget_selected_actions == (1,)
    assert result.selected_actions == (1,)
    assert result.scored_operation_distribution == {"UPDATE": 1}
    assert scorer.calls == [("without1", [1])]


def test_operation_priority_budget_four_fills_add_and_add_only_is_identical() -> None:
    scorer = _FakeScorer({
        f"without{index}": {index: 0.0} for index in range(5)
    })
    common = dict(
        scorer=scorer,
        interventions=_bundle(*[
            _intervention(index, "ADD", f"without{index}")
            for index in range(5)
        ]),
        attributions=[
            _attribution(index, index, float(5 - index), "ADD")
            for index in range(5)
        ],
        qa_group=[{"qa_index": index} for index in range(5)],
        full_per_qa=[{"qa_index": index, "f1": 1.0} for index in range(5)],
        speaker_a="A", speaker_b="B", max_ablations=4,
    )
    historical = score_bounded_action_differences(**common)
    evolved = score_bounded_action_differences(
        **common, selection_strategy="state_modifying_first_v1"
    )
    assert evolved.eligible_actions == historical.eligible_actions == (0, 1, 2, 3, 4)
    assert evolved.budget_selected_actions == (0, 1, 2, 3)
    assert evolved.selected_actions == historical.selected_actions == (0, 1, 2, 3)
    assert evolved.scorer_calls == historical.scorer_calls == 4

    mixed = score_bounded_action_differences(
        scorer=_FakeScorer({
            "without0": {0: 0.0}, "without1": {1: 0.0},
            "without2": {2: 0.0}, "without3": {3: 0.0},
        }),
        interventions=_bundle(
            _intervention(0, "UPDATE", "without0"),
            _intervention(1, "ADD", "without1"),
            _intervention(2, "UPDATE", "without2"),
            _intervention(3, "ADD", "without3"),
        ),
        attributions=[
            _attribution(0, 0, 0.2, "UPDATE"),
            _attribution(1, 1, 1.0, "ADD"),
            _attribution(2, 2, 0.1, "UPDATE"),
            _attribution(3, 3, 0.9, "ADD"),
        ],
        qa_group=[{"qa_index": index} for index in range(4)],
        full_per_qa=[{"qa_index": index, "f1": 1.0} for index in range(4)],
        speaker_a="A", speaker_b="B", max_ablations=4,
        selection_strategy="state_modifying_first_v1",
    )
    assert mixed.budget_selected_actions == (0, 2, 1, 3)
    assert mixed.selected_actions == (0, 2, 1, 3)


def test_negative_effect_is_retained_and_noop_is_not_scored() -> None:
    scorer = _FakeScorer({"without0": {0: 0.9}})
    result = score_bounded_action_differences(
        scorer=scorer,
        interventions=_bundle(
            _intervention(0, "ADD", "without0"),
            _intervention(1, "NOOP", "noop", changed=False),
        ),
        attributions=[_attribution(0, 0, 1.0), _attribution(1, 1, 1.0, "NOOP")],
        qa_group=[{"qa_index": 0}, {"qa_index": 1}],
        full_per_qa=[{"qa_index": 0, "f1": 0.1}, {"qa_index": 1, "f1": 0.3}],
        speaker_a="A",
        speaker_b="B",
    )
    assert result.selected_actions == (0,)
    assert result.results[0].episode_mean_difference == -0.4
    assert result.results[0].bounded_difference == -0.4


def test_missing_retrieval_evidence_produces_no_calls() -> None:
    attribution = _attribution(0, 0, 1.0)
    attribution = CoalitionActionAttribution(
        **{**attribution.__dict__, "used_by_retrieval": False}
    )
    scorer = _FakeScorer({})
    result = score_bounded_action_differences(
        scorer=scorer,
        interventions=_bundle(_intervention(0, "ADD", "without0")),
        attributions=[attribution],
        qa_group=[{"qa_index": 0}],
        full_per_qa=[{"qa_index": 0, "f1": 0.4}],
        speaker_a="A",
        speaker_b="B",
    )
    assert result.eligible_actions == ()
    assert result.scorer_calls == 0


def test_delete_uses_target_record_provenance_without_payload_credit() -> None:
    scorer = _FakeScorer({"without0": {0: 0.9}})
    attribution = _attribution(0, 0, 1.0, "DELETE")
    attribution = CoalitionActionAttribution(
        action_index=0,
        operation="DELETE",
        provenance_ids=(),
        contributions=(),
        local_score=None,
        used_by_retrieval=False,
        is_duplicate=False,
    )
    result = score_bounded_action_differences(
        scorer=scorer,
        interventions=_bundle(_intervention(
            0, "DELETE", "without0", target_provenance=("D:0",)
        )),
        attributions=[attribution],
        qa_group=[{"qa_index": 0, "clue": ["D:0"]}],
        full_per_qa=[{"qa_index": 0, "f1": 0.1}],
        speaker_a="A",
        speaker_b="B",
    )
    assert result.selected_actions == (0,)
    assert result.results[0].bounded_difference == -0.8
    assert result.results[0].eligibility_sources == ("target_record_provenance",)
    rows = difference_diagnostic_rows(
        episode_identity="domain:sample:episode0",
        rollout_index=0,
        attributions=[attribution],
        batch=result,
    )
    assert rows[0]["coalition_score"] == 0.0
    assert rows[0]["coalition_score_available"] is False
    assert rows[0]["target_provenance_ids"] == ["D:0"]
    assert difference_decision_scores(result, action_count=2) == (-0.8, None)


def test_answer_qa_budget_truncates_deterministically_and_keeps_full_q_denominator() -> None:
    scorer = _FakeScorer({
        "without0": {0: 0.5, 1: 0.5, 2: 0.5},
        "without1": {3: 0.5},
    })
    qas = [{"qa_index": index} for index in range(6)]
    full = [{"qa_index": index, "f1": 1.0} for index in range(6)]
    result = score_bounded_action_differences(
        scorer=scorer,
        interventions=_bundle(
            _intervention(0, "ADD", "without0"),
            _intervention(1, "UPDATE", "without1"),
        ),
        attributions=[
            _multi_attribution(0, (0, 1, 2), 1.0),
            _multi_attribution(1, (3, 4), 0.5, "UPDATE"),
        ],
        qa_group=qas,
        full_per_qa=full,
        speaker_a="A", speaker_b="B",
        max_ablations=4,
        max_answer_qa_calls=4,
    )
    assert result.max_answer_qa_calls == 4
    assert result.answer_qa_calls == 4
    assert result.scorer_calls == 2
    assert result.eligible_qas_skipped_by_budget == 1
    assert result.selected_actions == (0, 1)
    assert result.results[0].eligible_qa_indices == (0, 1, 2)
    assert result.results[1].eligible_qa_indices == (3,)
    assert result.results[0].per_qa_deltas == (0.5, 0.5, 0.5)
    assert result.results[1].per_qa_deltas == (0.5,)
    # Each delta is 0.5, but the denominator is all six episode QAs, not the
    # three/one scored subsets.
    assert result.results[0].episode_mean_difference == 0.25
    assert result.results[1].episode_mean_difference == 0.5 / 6.0
    assert scorer.calls == [
        ("without0", [0, 1, 2]),
        ("without1", [3]),
    ]


def _strict_memory(text: str, source_id: str) -> dict:
    return {
        "text": text,
        "metadata": {
            "memory_type": "fact",
            "topic": "topic",
            "main_subject": "user",
            "participants": ["user"],
            "event_time": {"value": "not_stated", "type": "not_stated"},
            "date": "2026-01-01",
            "timestamp": "2026-01-01",
            "session_id": "S1",
            "source_dialogue_ids": [source_id],
            "source_image_ids": [],
            "retrieval_keywords": ["topic"],
            "temporal_status": "current",
            "previous_state": "",
        },
        "images": [],
    }


def _four_action_trace():
    completion = json.dumps({"actions": [
        {
            "operation": "ADD",
            "target_memory_indices": [],
            "memory": _strict_memory(f"action-{index}", f"D:{index}"),
        }
        for index in range(4)
    ]}, separators=(",", ":"))
    batch = parse_manager_batch(completion)
    post, execution = apply_manager_action(
        [], {"text": "observation"}, batch, related_old_memories=[]
    )
    return capture_canonical_executor_trace(
        completion=completion,
        parsed_batch=batch,
        pre_records=[],
        related_old_memories=[],
        new_observation={"text": "observation"},
        post_records=post,
        action_log=execution,
    )


def _singleton_batch(values=(0.1, 0.2, 0.05, 0.15)):
    results = tuple(
        ActionDifferenceReward(
            action_index=index,
            operation="ADD",
            eligible_qa_indices=(index,),
            selection_priority=1.0,
            full_subset_mean_f1=1.0,
            counterfactual_subset_mean_f1=1.0 - value * 4.0,
            per_qa_deltas=(value * 4.0,),
            episode_mean_difference=value,
            bounded_difference=value,
            eligibility_sources=("action_retrieval_provenance",),
            target_provenance_ids=(),
            all_eligible_qa_count=1,
        )
        for index, value in enumerate(values)
    )
    return ActionDifferenceRewardBatch(
        total_qas=4,
        selection_strategy="evidence_priority_v1",
        eligible_actions=(0, 1, 2, 3),
        budget_selected_actions=(0, 1, 2, 3),
        selected_actions=(0, 1, 2, 3),
        skipped_by_budget=(),
        scorer_calls=4,
        answer_qa_calls=4,
        max_answer_qa_calls=16,
        eligible_qas_skipped_by_budget=0,
        eligible_operation_distribution={"ADD": 4},
        budget_selected_operation_distribution={"ADD": 4},
        scored_operation_distribution={"ADD": 4},
        nonzero_marginal_operation_distribution={"ADD": 4},
        operation_priority_gate_passed=True,
        results=results,
    )


def _component_attributions():
    return [
        replace(_attribution(index, index, 1.0), provenance_ids=(
            "component-a" if index < 2 else "component-b",
        ))
        for index in range(4)
    ]


class _JointOmissionScorer:
    def __init__(self, *, nonfinite: bool = False):
        self.calls = []
        self.nonfinite = nonfinite

    def score_group(self, records, qa_group, speaker_a, speaker_b):
        present = {row.get("text") for row in records}
        omitted = tuple(
            index for index in range(4) if f"action-{index}" not in present
        )
        self.calls.append((omitted, tuple(row["qa_index"] for row in qa_group)))
        if self.nonfinite:
            values = {row["qa_index"]: float("nan") for row in qa_group}
        elif omitted == (0, 1):
            values = {0: 0.0, 1: 0.0}
        elif omitted == (2, 3):
            values = {2: 0.5, 3: 0.5}
        else:
            values = {row["qa_index"]: 0.0 for row in qa_group}
        return {"per_qa": [
            {"qa_index": row["qa_index"], "f1": values[row["qa_index"]]}
            for row in qa_group
        ]}


def _coalition_inputs():
    trace = _four_action_trace()
    return {
        "trace": trace,
        "interventions": leave_one_action_out_trace(trace),
        "attributions": _component_attributions(),
        "singleton_batch": _singleton_batch(),
        "qa_group": [{"qa_index": index} for index in range(4)],
        "full_per_qa": [
            {"qa_index": index, "f1": 1.0} for index in range(4)
        ],
        "speaker_a": "A",
        "speaker_b": "B",
        "qa_channel": "current",
    }


def test_provenance_components_are_deterministic_transitive_and_target_aware() -> None:
    inputs = _coalition_inputs()
    attributions = list(inputs["attributions"])
    attributions[0] = replace(attributions[0], provenance_ids=("p",))
    attributions[1] = replace(attributions[1], provenance_ids=("p", "q"))
    attributions[2] = replace(attributions[2], provenance_ids=("q",))
    attributions[3] = replace(attributions[3], provenance_ids=())
    assert provenance_connected_action_components(
        action_indices=[3, 2, 0, 1],
        attributions=attributions,
        interventions=inputs["interventions"],
    ) == ((0, 1, 2), (3,))

    interventions = inputs["interventions"]
    target_rows = list(interventions.interventions)
    target_rows[0] = replace(target_rows[0], target_memory_indices=(7,))
    target_rows[3] = replace(target_rows[3], target_memory_indices=(7,))
    target_bundle = replace(interventions, interventions=tuple(target_rows))
    unique = [
        replace(row, provenance_ids=(f"unique-{index}",))
        for index, row in enumerate(attributions)
    ]
    assert provenance_connected_action_components(
        action_indices=[0, 1, 2, 3],
        attributions=unique,
        interventions=target_bundle,
    ) == ((0, 3), (1,), (2,))


def test_coalition_cache_key_binds_trace_actions_channel_and_exact_qas() -> None:
    common = {
        "trace_identity_sha256": "a" * 64,
        "qa_channel": "current",
    }
    canonical = _coalition_cache_key(
        **common, action_indices=[0, 1], qa_indices=[2, 3]
    )
    assert canonical == _coalition_cache_key(
        **common, action_indices=[1, 0], qa_indices=[3, 2]
    )
    assert canonical != _coalition_cache_key(
        **common, action_indices=[0, 2], qa_indices=[2, 3]
    )
    assert canonical != _coalition_cache_key(
        **common, action_indices=[0, 1], qa_indices=[2, 4]
    )
    assert canonical != _coalition_cache_key(
        **{**common, "qa_channel": "retention"},
        action_indices=[0, 1],
        qa_indices=[2, 3],
    )
    assert canonical != _coalition_cache_key(
        **{**common, "trace_identity_sha256": "b" * 64},
        action_indices=[0, 1],
        qa_indices=[2, 3],
    )


def test_joint_nonadditivity_adjustment_conserves_and_caches_without_clipping() -> None:
    inputs = _coalition_inputs()
    scorer = _JointOmissionScorer()
    cache = {}
    result = score_provenance_coalition_interactions(
        scorer=scorer, cache=cache, **inputs
    )
    assert result.candidate_component_count == result.scored_component_count == 2
    assert result.fallback_component_count == 0
    assert result.scorer_calls == 2
    assert result.answer_qa_calls == 4
    assert result.adjusted_scores_by_action == pytest.approx({
        0: 0.2, 1: 0.3, 2: 0.075, 3: 0.175,
    })
    assert [row.interaction_residual for row in result.components] == pytest.approx(
        (0.2, 0.05)
    )
    assert all(row.score_conservation_residual <= 1e-12 for row in result.components)
    assert all(row.effective for row in result.components)
    assert len(cache) == 2

    cached = score_provenance_coalition_interactions(
        scorer=scorer, cache=cache, **inputs
    )
    assert cached.adjusted_scores_by_action == result.adjusted_scores_by_action
    assert cached.scorer_calls == cached.answer_qa_calls == 0
    assert cached.cache_hits == 2
    assert len(scorer.calls) == 2

    retention = score_provenance_coalition_interactions(
        scorer=scorer,
        cache=cache,
        **{**inputs, "qa_channel": "retention"},
    )
    assert retention.scorer_calls == 2
    assert {row.cache_key_sha256 for row in retention.components}.isdisjoint(
        {row.cache_key_sha256 for row in result.components}
    )

    all_connected = [
        replace(row, provenance_ids=("one-component",))
        for row in inputs["attributions"]
    ]
    unclipped = score_provenance_coalition_interactions(
        scorer=_JointOmissionScorer(),
        **{
            **inputs,
            "attributions": all_connected,
            "singleton_batch": _singleton_batch((1.0, -1.0, 1.0, -1.0)),
        },
    )
    assert unclipped.adjusted_scores_by_action[0] == pytest.approx(1.25)
    assert unclipped.adjusted_scores_by_action[1] == pytest.approx(-0.75)


def test_coalition_budget_falls_back_whole_component_and_alignment_fails_closed() -> None:
    inputs = _coalition_inputs()
    scorer = _JointOmissionScorer()
    result = score_provenance_coalition_interactions(
        scorer=scorer, max_answer_qa_calls=2, **inputs
    )
    assert result.scorer_calls == 1
    assert result.answer_qa_calls == 2
    assert result.scored_component_count == result.fallback_component_count == 1
    assert result.adjusted_scores_by_action[2] == pytest.approx(0.05)
    assert result.adjusted_scores_by_action[3] == pytest.approx(0.15)
    assert result.components[1].fallback_reason == (
        "coalition_qa_budget_cannot_fit_full_component"
    )

    rows = [
        {"action_index": index, "difference_score": value}
        for index, value in enumerate((0.1, 0.2, 0.05, 0.15))
    ]
    attached = attach_coalition_diagnostics(rows, result)
    assert all(row["coalition_stop_gradient_metadata"] for row in attached)
    assert attached[2]["coalition_adjusted_score"] == pytest.approx(0.05)
    with pytest.raises(ValueError, match="singleton actions differ"):
        attach_coalition_diagnostics(rows[:-1], result)

    cache = {}
    score_provenance_coalition_interactions(
        scorer=_JointOmissionScorer(), cache=cache, **inputs
    )
    key, entry = next(iter(cache.items()))
    cache[key] = replace(entry, qa_indices=(99,))
    with pytest.raises(RuntimeError, match="cache alignment"):
        score_provenance_coalition_interactions(
            scorer=_JointOmissionScorer(), cache=cache, **inputs
        )
    with pytest.raises(ValueError, match="finite"):
        score_provenance_coalition_interactions(
            scorer=_JointOmissionScorer(nonfinite=True), **inputs
        )
