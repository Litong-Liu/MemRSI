from __future__ import annotations

import json
from dataclasses import replace

import pytest

from action_counterfactuals import (
    bounded_difference_rewards,
    capture_canonical_executor_trace,
    compare_semantic_banks,
    leave_one_action_out_banks,
    leave_one_action_out_trace,
    omit_action_component_trace,
)
from memory_ops import apply_manager_action, parse_manager_batch


def test_delete_intervention_retains_target_record_provenance() -> None:
    old = {
        "text": "old preference",
        "metadata": {
            "memory_type": "preference",
            "main_subject": "user",
            "source_dialogue_ids": ["D1:4"],
            "source_image_ids": ["D1:IMG_2"],
        },
        "images": [],
    }
    completion = json.dumps({"actions": [{
        "operation": "DELETE",
        "target_memory_indices": [0],
        "memory": None,
    }]})
    result = leave_one_action_out_banks(
        [old], {}, completion, related_old_memories=[old]
    )
    intervention = result.interventions[0]
    assert intervention.intervention_changed_bank
    assert intervention.target_provenance_ids == ("D1:4", "D1:IMG_2")
    assert len(result.full_records) == 0
    assert list(intervention.counterfactual_records) == [old]


def test_malformed_or_permissive_only_completion_fails_closed() -> None:
    completion = json.dumps({
        "actions": [{
            "operation": "UPDATE",
            "target_memory_indices": [0],
            "memory": {"text": "missing strict metadata", "metadata": {}, "images": []},
        }]
    })
    with pytest.raises(ValueError, match="complete strict batch"):
        leave_one_action_out_banks(
            [{"text": "old", "metadata": {}, "images": []}],
            {},
            completion,
            related_old_memories=[{"text": "old", "metadata": {}, "images": []}],
        )


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("memory_type", ["fact"]),
        ("temporal_status", ["current"]),
        ("event_time.type", ["not_stated"]),
    ],
)
def test_unhashable_strict_enum_values_fail_closed_without_crashing(
    field: str, bad_value: list[str]
) -> None:
    memory = _strict_memory("invalid enum", "D1:0")
    if field == "event_time.type":
        memory["metadata"]["event_time"]["type"] = bad_value
    else:
        memory["metadata"][field] = bad_value
    completion = json.dumps({"actions": [{
        "operation": "ADD",
        "target_memory_indices": [],
        "memory": memory,
    }]})
    with pytest.raises(ValueError, match="complete strict batch"):
        leave_one_action_out_banks([], {}, completion, related_old_memories=[])


def test_bounded_difference_rewards_are_signed_and_clipped() -> None:
    assert bounded_difference_rewards(0.8, [0.2, 0.9, -1.0]) == pytest.approx(
        (0.6, -0.1, 1.0)
    )
    assert bounded_difference_rewards(0.8, [0.2], absolute_clip=None) == pytest.approx((0.6,))
    with pytest.raises(ValueError, match="finite"):
        bounded_difference_rewards(float("nan"), [0.2])
    with pytest.raises(ValueError, match="positive"):
        bounded_difference_rewards(0.1, [0.2], absolute_clip=0.0)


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


def _capture_trace(
    completion: str,
    records: list[dict],
    related: list[dict],
    observation: dict | list[dict],
    **trace_kwargs,
):
    batch = parse_manager_batch(completion)
    post, log = apply_manager_action(
        records, observation, batch, related_old_memories=related
    )
    return capture_canonical_executor_trace(
        completion=completion,
        parsed_batch=batch,
        pre_records=records,
        related_old_memories=related,
        new_observation=observation,
        post_records=post,
        action_log=log,
        **trace_kwargs,
    )


def test_trace_native_replay_reconstructs_online_batch_and_spans() -> None:
    records = [
        _strict_memory("old-a", "D1:0"),
        _strict_memory("old-b", "D1:1"),
        _strict_memory("old-c", "D1:2"),
    ]
    related = [{**record, "_record_index": index} for index, record in enumerate(records)]
    completion = json.dumps({"actions": [
        {
            "operation": "DELETE",
            "target_memory_indices": [0],
            "memory": None,
        },
        {
            "operation": "DELETE",
            "target_memory_indices": [1],
            "memory": None,
        },
        {
            "operation": "ADD",
            "target_memory_indices": [],
            "memory": _strict_memory("added", "D1:2"),
        },
    ]}, separators=(",", ":"))
    trace = _capture_trace(completion, records, related, {"text": "new"})
    assert trace.credit_eligible, trace.credit_ineligibility_reason
    assert len(trace.actions) == len(trace.action_field_spans) == 3
    decoded = trace.pre_records()
    decoded[0]["text"] = "caller mutation"
    assert trace.pre_records()[0]["text"] == "old-a"
    for action, span in zip(trace.actions, trace.action_field_spans):
        assert json.loads(completion[slice(*span.action_span)]) == action.raw_payload()

    result = leave_one_action_out_trace(trace)
    assert result.full_replay_match_kind == "exact"
    assert list(result.full_records) == trace.post_records()
    assert [row.operation for row in result.interventions] == [
        "DELETE", "DELETE", "ADD"
    ]
    assert all(row.intervention_changed_bank for row in result.interventions)
    # Both targets resolve against the original bank, so the full batch keeps
    # old-c. A sequential re-resolution after deleting old-a would delete the
    # shifted old-c instead.
    assert [row["text"] for row in result.full_records] == ["old-c", "added"]
    assert [
        row["text"] for row in result.interventions[0].counterfactual_records
    ] == ["old-a", "old-c", "added"]


def test_multi_action_omission_is_deterministic_valid_and_not_online() -> None:
    completion = json.dumps({"actions": [
        {
            "operation": "ADD",
            "target_memory_indices": [],
            "memory": _strict_memory(f"added-{index}", f"D1:{index}"),
        }
        for index in range(3)
    ]}, separators=(",", ":"))
    trace = _capture_trace(completion, [], [], {"text": "new"})
    first = omit_action_component_trace(trace, [1, 0])
    second = omit_action_component_trace(trace, [0, 1])
    assert first == second
    assert first.action_indices == (0, 1)
    assert first.full_replay_match_kind == "exact"
    assert first.full_bank_sha256 == trace.online_post_bank_sha256
    assert first.intervention_changed_bank
    assert [row["text"] for row in first.counterfactual_records] == ["added-2"]
    assert len(first.counterfactual_execution["actions"]) == 1
    assert len(first.trace_identity_sha256) == len(first.omission_key_sha256) == 64

    for malformed in ([0], [0, 0], [0, 9]):
        with pytest.raises(ValueError):
            omit_action_component_trace(trace, malformed)
    tampered = replace(trace, post_records_json='[{"text":"tampered"}]')
    with pytest.raises(RuntimeError, match="post-state hash is corrupt"):
        omit_action_component_trace(tampered, [0, 1])


def test_semantic_bank_allowlist_is_root_counter_id_only() -> None:
    expected = [{"text": "same", "metadata": {"counter_id": 7}}]
    root_only = [{
        "text": "same", "metadata": {"counter_id": 7}, "counter_id": 12,
    }]
    assert compare_semantic_banks(expected, root_only)["kind"] == (
        "allowlisted_top_level_counter_id_only"
    )
    nested_changed = [{"text": "same", "metadata": {"counter_id": 8}}]
    assert not compare_semantic_banks(expected, nested_changed)["equal"]
    assert not compare_semantic_banks(expected, expected + expected)["equal"]
    assert compare_semantic_banks(expected, list(reversed(expected)))["equal"]

    ordered = [{"text": "a"}, {"text": "b"}]
    reordered = list(reversed(ordered))
    comparison = compare_semantic_banks(ordered, reordered)
    assert not comparison["equal"]
    assert comparison["kind"] == "record_order"


@pytest.mark.parametrize("completion", [
    '[{"operation":"NOOP","target_memory_indices":[],"memory":null}]',
    '{"actions":[{"operation":"NOOP","target_memory_indices":[],"memory":null}',
    '{"actions":[{"operation":"noop","target_memory_indices":[],"memory":null}]}',
    '{"actions":[{"operation":"NOOP","target_memory_indices":[],"memory":null},{"operation":"NOOP","target_memory_indices":[],"memory":null}]}',
])
def test_trace_admission_fails_closed_for_noncanonical_text(completion: str) -> None:
    trace = _capture_trace(completion, [], [], {"text": "new"})
    assert not trace.credit_eligible
    assert trace.action_field_spans == ()
    with pytest.raises(ValueError, match="not credit eligible"):
        leave_one_action_out_trace(trace)


def test_trace_tamper_fails_closed_before_counterfactual_scoring() -> None:
    completion = json.dumps({"actions": [{
        "operation": "ADD",
        "target_memory_indices": [],
        "memory": _strict_memory("added", "D1:1"),
    }]}, separators=(",", ":"))
    trace = _capture_trace(completion, [], [], {"text": "new"})
    assert trace.credit_eligible
    tampered = replace(trace, post_records_json='[{"text":"tampered"}]')
    with pytest.raises(RuntimeError, match="post-state hash is corrupt"):
        leave_one_action_out_trace(tampered)

    bad_action = replace(trace.actions[0], execution_json='{"valid":false}')
    bad_receipt = replace(trace, actions=(bad_action,))
    with pytest.raises(RuntimeError, match="receipt 0 differs"):
        leave_one_action_out_trace(bad_receipt)


def test_trace_admission_rejects_guard_stop_and_invalid_execution() -> None:
    completion = json.dumps({"actions": [{
        "operation": "ADD",
        "target_memory_indices": [],
        "memory": _strict_memory("added", "D1:1"),
    }]}, separators=(",", ":"))
    guarded = _capture_trace(
        completion, [], [], {"text": "new"}, stopped_by_guard=True
    )
    assert not guarded.credit_eligible
    assert "stopped_by_guard" in guarded.credit_ineligibility_reason

    batch = parse_manager_batch(completion)
    post, action_log = apply_manager_action(
        [], {"text": "new"}, batch, related_old_memories=[]
    )
    action_log["valid_action"] = False
    invalid = capture_canonical_executor_trace(
        completion=completion,
        parsed_batch=batch,
        pre_records=[],
        related_old_memories=[],
        new_observation={"text": "new"},
        post_records=post,
        action_log=action_log,
    )
    assert not invalid.credit_eligible
    assert "online_execution_invalid" in invalid.credit_ineligibility_reason


def test_trace_admission_rejects_execution_count_and_ledger_span_drift() -> None:
    completion = json.dumps({"actions": [{
        "operation": "ADD",
        "target_memory_indices": [],
        "memory": _strict_memory("completion-payload", "D1:1"),
    }]}, separators=(",", ":"))
    batch = parse_manager_batch(completion)
    post, action_log = apply_manager_action(
        [], {"text": "new"}, batch, related_old_memories=[]
    )
    missing_receipt = dict(action_log)
    missing_receipt["actions"] = []
    count_mismatch = capture_canonical_executor_trace(
        completion=completion,
        parsed_batch=batch,
        pre_records=[],
        related_old_memories=[],
        new_observation={"text": "new"},
        post_records=post,
        action_log=missing_receipt,
    )
    assert not count_mismatch.credit_eligible
    assert "online_execution_action_count_mismatch" in (
        count_mismatch.credit_ineligibility_reason
    )

    different_completion = json.dumps({"actions": [{
        "operation": "ADD",
        "target_memory_indices": [],
        "memory": _strict_memory("executor-payload", "D1:1"),
    }]}, separators=(",", ":"))
    different_batch = parse_manager_batch(different_completion)
    different_post, different_log = apply_manager_action(
        [], {"text": "new"}, different_batch, related_old_memories=[]
    )
    ledger_span_drift = capture_canonical_executor_trace(
        completion=completion,
        parsed_batch=different_batch,
        pre_records=[],
        related_old_memories=[],
        new_observation={"text": "new"},
        post_records=different_post,
        action_log=different_log,
    )
    assert not ledger_span_drift.credit_eligible
    assert "strict_online_action_semantics_mismatch" in (
        ledger_span_drift.credit_ineligibility_reason
    )
    assert "span_0_ledger_payload_mismatch" in (
        ledger_span_drift.credit_ineligibility_reason
    )
