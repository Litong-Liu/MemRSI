#!/usr/bin/env python3
"""Exact executor interventions for bounded action difference rewards.

This module does not call an answer model.  The LOAO credit modes (E1 onward)
use it to seal the executor-native online trace, then replay that same canonical
batch from the same pre-decision snapshot while omitting exactly one action.
A later scorer evaluates those banks and computes
``R(full) - R(without action i)``.

The estimator is a fixed-action intervention, not a policy counterfactual:
other actions are held constant and the manager is not re-sampled.  That
distinction must remain explicit in training logs and paper claims.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Sequence

from memory_ops import (
    ManagerAction,
    ManagerActionBatch,
    apply_manager_action,
    json_safe,
    parse_manager_batch_strict,
)
from hierarchical_credit import ActionFieldSpans, action_field_spans


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def bank_sha256(records: Sequence[Mapping[str, Any]]) -> str:
    """Stable identity for an ordered executor bank."""
    return hashlib.sha256(_canonical_json(list(records)).encode()).hexdigest()


# LinearStorage.add owns this field and writes it into record dictionaries in
# place.  It is scorer-local bookkeeping, not executor state.  Keep the
# allowlist path-scoped to the record root: a nested/user-owned ``counter_id``
# remains semantic and must still fail equality.
SCORER_EPHEMERAL_TOP_LEVEL_RECORD_FIELDS = frozenset({"counter_id"})


def canonical_semantic_bank(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Project an ordered bank while removing only scorer-owned root fields."""
    output: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"bank record {index} must be a mapping")
        projected = {
            str(key): json_safe(value)
            for key, value in record.items()
            if str(key) not in SCORER_EPHEMERAL_TOP_LEVEL_RECORD_FIELDS
        }
        output.append(projected)
    return tuple(output)


def semantic_bank_sha256(records: Sequence[Mapping[str, Any]]) -> str:
    """Stable identity for the ordered, path-scoped semantic bank."""
    return hashlib.sha256(
        _canonical_json(canonical_semantic_bank(records)).encode()
    ).hexdigest()


def compare_semantic_banks(
    expected: Sequence[Mapping[str, Any]],
    actual: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Classify equality without weakening order, multiplicity, or values."""
    expected_exact = json_safe(list(expected))
    actual_exact = json_safe(list(actual))
    if expected_exact == actual_exact:
        return {
            "equal": True,
            "kind": "exact",
            "expected_sha256": bank_sha256(expected),
            "actual_sha256": bank_sha256(actual),
            "semantic_sha256": semantic_bank_sha256(expected),
        }
    expected_semantic = canonical_semantic_bank(expected)
    actual_semantic = canonical_semantic_bank(actual)
    if expected_semantic == actual_semantic:
        return {
            "equal": True,
            "kind": "allowlisted_top_level_counter_id_only",
            "expected_sha256": bank_sha256(expected),
            "actual_sha256": bank_sha256(actual),
            "semantic_sha256": semantic_bank_sha256(expected),
        }
    if len(expected_semantic) != len(actual_semantic):
        kind = "record_cardinality"
    else:
        expected_multiset = sorted(_canonical_json(row) for row in expected_semantic)
        actual_multiset = sorted(_canonical_json(row) for row in actual_semantic)
        kind = "record_order" if expected_multiset == actual_multiset else "semantic"
    return {
        "equal": False,
        "kind": kind,
        "expected_sha256": bank_sha256(expected),
        "actual_sha256": bank_sha256(actual),
        "expected_semantic_sha256": semantic_bank_sha256(expected),
        "actual_semantic_sha256": semantic_bank_sha256(actual),
    }


def _action_semantics(action: ManagerAction) -> tuple[str, tuple[int, ...], str]:
    return (
        str(action.operation),
        tuple(int(value) for value in action.target_memory_indices),
        _canonical_json(json_safe(action.memory)),
    )


@dataclass(frozen=True)
class CanonicalAppliedAction:
    """Immutable executor-native action plus its concrete execution receipt."""

    action_index: int
    operation: str
    target_memory_indices: tuple[int, ...]
    memory_json: str
    raw_json: str
    execution_json: str

    @classmethod
    def capture(
        cls,
        action_index: int,
        action: ManagerAction,
        execution: Mapping[str, Any],
    ) -> "CanonicalAppliedAction":
        return cls(
            action_index=int(action_index),
            operation=str(action.operation),
            target_memory_indices=tuple(
                int(value) for value in action.target_memory_indices
            ),
            memory_json=_canonical_json(json_safe(action.memory)),
            raw_json=_canonical_json(json_safe(action.raw)),
            execution_json=_canonical_json(json_safe(dict(execution))),
        )

    def to_manager_action(self) -> ManagerAction:
        return ManagerAction(
            operation=self.operation,
            target_memory_indices=list(self.target_memory_indices),
            memory=json.loads(self.memory_json),
            raw=json.loads(self.raw_json),
            valid=True,
            parse_error=None,
        )

    def raw_payload(self) -> dict[str, Any]:
        payload = json.loads(self.raw_json)
        if not isinstance(payload, dict):
            raise RuntimeError("canonical action payload is not an object")
        return payload

    def execution(self) -> dict[str, Any]:
        payload = json.loads(self.execution_json)
        if not isinstance(payload, dict):
            raise RuntimeError("canonical action execution is not an object")
        return payload


@dataclass(frozen=True)
class CanonicalExecutorTrace:
    """Immutable state needed for executor-faithful fixed-action replay."""

    schema_version: str
    actions: tuple[CanonicalAppliedAction, ...]
    pre_records_json: str
    related_old_memories_json: str
    new_observation_json: str
    post_records_json: str
    execution_json: str
    completion_sha256: str
    action_field_spans: tuple[ActionFieldSpans, ...]
    credit_eligible: bool
    credit_ineligibility_reason: Optional[str]
    online_post_bank_sha256: str
    online_post_semantic_sha256: str

    def _decode(self, payload: str) -> Any:
        return json.loads(payload)

    def pre_records(self) -> list[dict[str, Any]]:
        return self._decode(self.pre_records_json)

    def related_old_memories(self) -> list[dict[str, Any]]:
        return self._decode(self.related_old_memories_json)

    def new_observation(self) -> Any:
        return self._decode(self.new_observation_json)

    def post_records(self) -> list[dict[str, Any]]:
        return self._decode(self.post_records_json)

    def execution(self) -> dict[str, Any]:
        return self._decode(self.execution_json)

    def action_payloads(self) -> tuple[dict[str, Any], ...]:
        return tuple(action.raw_payload() for action in self.actions)

    def operations(self) -> tuple[str, ...]:
        return tuple(action.operation for action in self.actions)

    def manager_batch(
        self,
        *,
        omit_action_index: Optional[int] = None,
        omit_action_indices: Optional[Sequence[int]] = None,
    ) -> ManagerActionBatch:
        if omit_action_index is not None and omit_action_indices is not None:
            raise ValueError("single and multi-action omissions are mutually exclusive")
        omitted = (
            {int(omit_action_index)}
            if omit_action_index is not None
            else {int(value) for value in (omit_action_indices or ())}
        )
        retained = [
            action.to_manager_action()
            for action in self.actions
            if action.action_index not in omitted
        ]
        return ManagerActionBatch(
            actions=retained,
            valid=True,
            parse_error=None,
            raw={"actions": [action.raw for action in retained]},
            is_wrapped=True,
            truncated=False,
            duplicates_dropped=0,
        )

    def identity_sha256(self) -> str:
        """Bind caches to the complete immutable executor trace identity."""
        payload = {
            "schema_version": self.schema_version,
            "completion_sha256": self.completion_sha256,
            "actions": [asdict(action) for action in self.actions],
            "action_field_spans": [
                asdict(spans) for spans in self.action_field_spans
            ],
            "credit_eligible": self.credit_eligible,
            "credit_ineligibility_reason": self.credit_ineligibility_reason,
            "pre_records_json": self.pre_records_json,
            "related_old_memories_json": self.related_old_memories_json,
            "new_observation_json": self.new_observation_json,
            "post_records_json": self.post_records_json,
            "execution_json": self.execution_json,
            "online_post_bank_sha256": self.online_post_bank_sha256,
            "online_post_semantic_sha256": self.online_post_semantic_sha256,
        }
        return hashlib.sha256(_canonical_json(payload).encode()).hexdigest()


def capture_canonical_executor_trace(
    *,
    completion: str,
    parsed_batch: ManagerActionBatch,
    pre_records: Sequence[Mapping[str, Any]],
    related_old_memories: Sequence[Mapping[str, Any]],
    new_observation: Any,
    post_records: Sequence[Mapping[str, Any]],
    action_log: Mapping[str, Any],
    stopped_by_guard: bool = False,
) -> CanonicalExecutorTrace:
    """Seal the actual online batch and prove a strict action/span bijection.

    Raw completion parsing happens here only to admit token spans.  Replay later
    consumes the immutable canonical actions and never reparses model text.
    """
    execution_rows = action_log.get("actions")
    if not isinstance(execution_rows, list):
        execution_rows = []
    actions = tuple(
        CanonicalAppliedAction.capture(
            index,
            action,
            execution_rows[index] if index < len(execution_rows)
            and isinstance(execution_rows[index], Mapping) else {},
        )
        for index, action in enumerate(parsed_batch.actions)
    )

    errors: list[str] = []
    spans: tuple[ActionFieldSpans, ...] = ()
    if stopped_by_guard:
        errors.append("stopped_by_guard")
    if not parsed_batch.valid:
        errors.append(f"online_batch_invalid:{parsed_batch.parse_error}")
    if parsed_batch.truncated:
        errors.append("online_batch_truncated")
    if parsed_batch.duplicates_dropped:
        errors.append("online_batch_deduplicated")
    if not parsed_batch.is_wrapped:
        errors.append("online_batch_not_wrapped")
    if not parsed_batch.actions:
        errors.append("online_batch_has_no_actions")
    if not action_log.get("valid_action"):
        errors.append("online_execution_invalid")
    if len(execution_rows) != len(parsed_batch.actions):
        errors.append("online_execution_action_count_mismatch")

    strict_batch = parse_manager_batch_strict(
        completion, related_memory_count=len(related_old_memories)
    )
    if not strict_batch.valid or strict_batch.truncated:
        errors.append(f"strict_batch_invalid:{strict_batch.parse_error}")
    else:
        try:
            spans = tuple(action_field_spans(completion))
        except ValueError as error:
            errors.append(f"strict_span_invalid:{error}")
        if len(strict_batch.actions) != len(parsed_batch.actions):
            errors.append("strict_online_action_count_mismatch")
        elif any(
            _action_semantics(strict) != _action_semantics(online)
            for strict, online in zip(strict_batch.actions, parsed_batch.actions)
        ):
            errors.append("strict_online_action_semantics_mismatch")
        if spans and len(spans) != len(parsed_batch.actions):
            errors.append("strict_span_action_count_mismatch")
        for index, (action, span) in enumerate(zip(parsed_batch.actions, spans)):
            try:
                raw_action = json.loads(completion[span.action_span[0]:span.action_span[1]])
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                errors.append(f"span_{index}_json_invalid:{error}")
                continue
            if json_safe(raw_action) != json_safe(action.raw):
                errors.append(f"span_{index}_ledger_payload_mismatch")

    if errors:
        spans = ()
    post = [json_safe(dict(record)) for record in post_records]
    return CanonicalExecutorTrace(
        schema_version="canonical-executor-action-trace-v1",
        actions=actions,
        pre_records_json=_canonical_json(json_safe(list(pre_records))),
        related_old_memories_json=_canonical_json(
            json_safe(list(related_old_memories))
        ),
        new_observation_json=_canonical_json(json_safe(new_observation)),
        post_records_json=_canonical_json(post),
        execution_json=_canonical_json(json_safe(dict(action_log))),
        completion_sha256=hashlib.sha256(str(completion).encode()).hexdigest(),
        action_field_spans=spans,
        credit_eligible=not errors,
        credit_ineligibility_reason=(";".join(errors) if errors else None),
        online_post_bank_sha256=bank_sha256(post),
        online_post_semantic_sha256=semantic_bank_sha256(post),
    )


def _flatten_ids(value: Any) -> list[str]:
    if isinstance(value, (list, tuple, set)):
        output: list[str] = []
        for item in value:
            output.extend(_flatten_ids(item))
        return output
    if value in (None, ""):
        return []
    return [str(value)]


def record_provenance_ids(record: Mapping[str, Any]) -> tuple[str, ...]:
    """Return dialogue/image provenance retained by one existing bank record."""
    metadata = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    values: list[str] = []
    for key in ("source_dialogue_ids", "source_image_ids"):
        values.extend(_flatten_ids(metadata.get(key)))
    images = record.get("images")
    if not isinstance(images, list):
        image = record.get("image")
        images = [image] if isinstance(image, Mapping) else []
    for image in images:
        if not isinstance(image, Mapping):
            continue
        for key in ("img_id", "dialogue_id", "source_dialogue_id"):
            values.extend(_flatten_ids(image.get(key)))
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            output.append(text)
    return tuple(output)


@dataclass(frozen=True)
class ActionBankIntervention:
    action_index: int
    operation: str
    target_memory_indices: tuple[int, ...]
    full_bank_sha256: str
    counterfactual_bank_sha256: str
    full_record_count: int
    counterfactual_record_count: int
    intervention_changed_bank: bool
    counterfactual_records: tuple[dict[str, Any], ...]
    counterfactual_execution: dict[str, Any]
    # Provenance of the displayed records addressed by UPDATE/DELETE.  This is
    # required to score destructive actions, whose own payload is null.
    target_provenance_ids: tuple[str, ...] = ()

    def to_dict(self, *, include_records: bool = True) -> dict[str, Any]:
        payload = asdict(self)
        if not include_records:
            payload.pop("counterfactual_records")
        return payload


@dataclass(frozen=True)
class ActionBankInterventionSet:
    full_records: tuple[dict[str, Any], ...]
    full_execution: dict[str, Any]
    full_bank_sha256: str
    interventions: tuple[ActionBankIntervention, ...]
    full_replay_match_kind: str = "exact"

    def to_dict(self, *, include_records: bool = True) -> dict[str, Any]:
        payload = {
            "full_execution": self.full_execution,
            "full_bank_sha256": self.full_bank_sha256,
            "full_replay_match_kind": self.full_replay_match_kind,
            "interventions": [
                item.to_dict(include_records=include_records)
                for item in self.interventions
            ],
        }
        if include_records:
            payload["full_records"] = list(self.full_records)
        return payload


@dataclass(frozen=True)
class ActionCoalitionIntervention:
    """One deterministic canonical replay omitting a multi-action component."""

    action_indices: tuple[int, ...]
    trace_identity_sha256: str
    omission_key_sha256: str
    full_replay_match_kind: str
    full_bank_sha256: str
    counterfactual_bank_sha256: str
    counterfactual_semantic_sha256: str
    intervention_changed_bank: bool
    counterfactual_records: tuple[dict[str, Any], ...]
    counterfactual_execution: dict[str, Any]

    def to_dict(self, *, include_records: bool = True) -> dict[str, Any]:
        payload = asdict(self)
        if not include_records:
            payload.pop("counterfactual_records")
        return payload


def leave_one_action_out_banks(
    records: Sequence[Mapping[str, Any]],
    new_observation: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    completion: str,
    *,
    related_old_memories: Sequence[Mapping[str, Any]],
    max_text_chars: int = 4000,
) -> ActionBankInterventionSet:
    """Replay one strict batch with each action omitted in turn.

    All target indices are resolved against the same original bank and related
    memories by the repository executor.  This preserves UPDATE/DELETE/ADD
    collision semantics exactly.  Malformed, permissive-only, truncated, or
    unresolved batches fail closed and receive no difference-reward candidate.
    """
    if max_text_chars <= 0:
        raise ValueError("max_text_chars must be positive")
    related = [dict(value) for value in related_old_memories]
    batch = parse_manager_batch_strict(
        completion, related_memory_count=len(related)
    )
    if not batch.valid or batch.truncated:
        raise ValueError(
            "difference-reward intervention requires a complete strict batch: "
            f"{batch.parse_error}"
        )
    if not batch.actions:
        raise ValueError("difference-reward intervention requires at least one action")

    full_records, full_execution = apply_manager_action(
        records,
        new_observation,
        batch,
        related_old_memories=related,
        max_text_chars=max_text_chars,
    )
    if not full_execution.get("valid_action"):
        raise ValueError(
            "strict batch did not execute validly: "
            f"{full_execution.get('actions')}"
        )
    full_hash = bank_sha256(full_records)

    interventions: list[ActionBankIntervention] = []
    for action_index, removed in enumerate(batch.actions):
        retained = [
            action for index, action in enumerate(batch.actions)
            if index != action_index
        ]
        counterfactual_batch = ManagerActionBatch(
            actions=retained,
            valid=True,
            raw={"actions": [action.raw for action in retained]},
            is_wrapped=True,
        )
        counterfactual_records, counterfactual_execution = apply_manager_action(
            records,
            new_observation,
            counterfactual_batch,
            related_old_memories=related,
            max_text_chars=max_text_chars,
        )
        if not counterfactual_execution.get("valid_action"):
            raise RuntimeError(
                f"counterfactual batch {action_index} did not execute validly"
            )
        counterfactual_hash = bank_sha256(counterfactual_records)
        target_provenance: list[str] = []
        for target_index in removed.target_memory_indices:
            if target_index < 0 or target_index >= len(related):
                raise RuntimeError("strict action target escaped related-memory range")
            target_provenance.extend(record_provenance_ids(related[target_index]))
        interventions.append(ActionBankIntervention(
            action_index=action_index,
            operation=removed.operation,
            target_memory_indices=tuple(removed.target_memory_indices),
            full_bank_sha256=full_hash,
            counterfactual_bank_sha256=counterfactual_hash,
            full_record_count=len(full_records),
            counterfactual_record_count=len(counterfactual_records),
            intervention_changed_bank=counterfactual_hash != full_hash,
            counterfactual_records=tuple(counterfactual_records),
            counterfactual_execution=counterfactual_execution,
            target_provenance_ids=tuple(dict.fromkeys(target_provenance)),
        ))

    return ActionBankInterventionSet(
        full_records=tuple(full_records),
        full_execution=full_execution,
        full_bank_sha256=full_hash,
        interventions=tuple(interventions),
    )


def _require_trace_execution_match(
    trace: CanonicalExecutorTrace,
    replay_execution: Mapping[str, Any],
) -> None:
    """Verify that replay resolved every canonical action exactly as online."""
    replay_rows = replay_execution.get("actions")
    if not isinstance(replay_rows, list) or len(replay_rows) != len(trace.actions):
        raise RuntimeError("full trace replay action receipt count differs from online")
    for action, replay_row in zip(trace.actions, replay_rows):
        if json_safe(action.execution()) != json_safe(replay_row):
            raise RuntimeError(
                f"full trace replay action receipt {action.action_index} differs from online"
            )
    online = trace.execution()
    for key in (
        "valid_action",
        "old_count",
        "new_count",
        "delta",
        "applied",
        "applied_operations",
        "applied_operation",
    ):
        if json_safe(online.get(key)) != json_safe(replay_execution.get(key)):
            raise RuntimeError(f"full trace replay execution field {key} differs from online")


def leave_one_action_out_trace(
    trace: CanonicalExecutorTrace,
    *,
    max_text_chars: int = 4000,
) -> ActionBankInterventionSet:
    """Replay an immutable online executor ledger without reparsing completion.

    The full batch and every omission are each passed to the canonical batch
    executor exactly once from the same sealed pre-state.  Online equivalence
    permits only the scorer-owned top-level ``counter_id`` field; record order,
    multiplicity, nested fields, and every other value remain semantic.
    """
    if max_text_chars <= 0:
        raise ValueError("max_text_chars must be positive")
    if not trace.credit_eligible:
        raise ValueError(
            "canonical executor trace is not credit eligible: "
            f"{trace.credit_ineligibility_reason}"
        )
    if not trace.actions:
        raise ValueError("difference-reward intervention requires at least one action")

    pre_records = trace.pre_records()
    related = trace.related_old_memories()
    observation = trace.new_observation()
    online_post = trace.post_records()
    if bank_sha256(online_post) != trace.online_post_bank_sha256:
        raise RuntimeError("canonical executor trace post-state hash is corrupt")
    if semantic_bank_sha256(online_post) != trace.online_post_semantic_sha256:
        raise RuntimeError("canonical executor trace semantic post-state hash is corrupt")

    full_records, full_execution = apply_manager_action(
        pre_records,
        observation,
        trace.manager_batch(),
        related_old_memories=related,
        max_text_chars=max_text_chars,
    )
    if not full_execution.get("valid_action"):
        raise RuntimeError("canonical full trace did not execute validly")
    _require_trace_execution_match(trace, full_execution)
    comparison = compare_semantic_banks(online_post, full_records)
    if not comparison["equal"]:
        raise RuntimeError(
            "canonical trace replay differs from online semantic bank: "
            f"{comparison['kind']}"
        )
    full_hash = bank_sha256(full_records)
    full_semantic_hash = semantic_bank_sha256(full_records)

    interventions: list[ActionBankIntervention] = []
    for removed in trace.actions:
        counterfactual_records, counterfactual_execution = apply_manager_action(
            pre_records,
            observation,
            trace.manager_batch(omit_action_index=removed.action_index),
            related_old_memories=related,
            max_text_chars=max_text_chars,
        )
        if not counterfactual_execution.get("valid_action"):
            raise RuntimeError(
                f"counterfactual trace batch {removed.action_index} did not execute validly"
            )
        counterfactual_hash = bank_sha256(counterfactual_records)
        counterfactual_semantic_hash = semantic_bank_sha256(counterfactual_records)
        target_provenance: list[str] = []
        for target_index in removed.target_memory_indices:
            if target_index < 0 or target_index >= len(related):
                raise RuntimeError("canonical action target escaped related-memory range")
            target_provenance.extend(record_provenance_ids(related[target_index]))
        interventions.append(ActionBankIntervention(
            action_index=removed.action_index,
            operation=removed.operation,
            target_memory_indices=removed.target_memory_indices,
            full_bank_sha256=full_hash,
            counterfactual_bank_sha256=counterfactual_hash,
            full_record_count=len(full_records),
            counterfactual_record_count=len(counterfactual_records),
            intervention_changed_bank=(counterfactual_semantic_hash != full_semantic_hash),
            counterfactual_records=tuple(counterfactual_records),
            counterfactual_execution=counterfactual_execution,
            target_provenance_ids=tuple(dict.fromkeys(target_provenance)),
        ))

    return ActionBankInterventionSet(
        full_records=tuple(full_records),
        full_execution=full_execution,
        full_bank_sha256=full_hash,
        interventions=tuple(interventions),
        full_replay_match_kind=str(comparison["kind"]),
    )


def _omit_action_indices_trace(
    trace: CanonicalExecutorTrace,
    action_indices: Sequence[int],
    *,
    max_text_chars: int = 4000,
    minimum_omissions: int,
    require_executor_order: bool,
    omission_label: str,
) -> ActionCoalitionIntervention:
    """Replay canonical omitted actions from the exact sealed pre-state.

    The full replay must equal the sealed online bank. The multi-omission replay
    is instead required to be canonical and valid; it is a counterfactual and
    therefore is deliberately *not* required to equal the online bank.
    """
    if max_text_chars <= 0:
        raise ValueError("max_text_chars must be positive")
    if not trace.credit_eligible:
        raise ValueError(
            "canonical executor trace is not credit eligible: "
            f"{trace.credit_ineligibility_reason}"
        )
    raw_indices = list(action_indices)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in raw_indices):
        raise ValueError("coalition action indices must be integers")
    omitted = tuple(raw_indices) if require_executor_order else tuple(sorted(raw_indices))
    if len(omitted) < minimum_omissions or len(set(omitted)) != len(omitted):
        raise ValueError(
            f"{omission_label} requires at least {minimum_omissions} unique actions"
        )
    if require_executor_order and omitted != tuple(sorted(omitted)):
        raise ValueError("ordered-prefix omission must preserve executor order")
    available = {action.action_index for action in trace.actions}
    if not set(omitted).issubset(available):
        raise ValueError("coalition action index is absent from canonical trace")

    pre_records = trace.pre_records()
    related = trace.related_old_memories()
    observation = trace.new_observation()
    online_post = trace.post_records()
    if bank_sha256(online_post) != trace.online_post_bank_sha256:
        raise RuntimeError("canonical executor trace post-state hash is corrupt")
    if semantic_bank_sha256(online_post) != trace.online_post_semantic_sha256:
        raise RuntimeError("canonical executor trace semantic post-state hash is corrupt")

    full_records, full_execution = apply_manager_action(
        pre_records,
        observation,
        trace.manager_batch(),
        related_old_memories=related,
        max_text_chars=max_text_chars,
    )
    if not full_execution.get("valid_action"):
        raise RuntimeError("canonical full trace did not execute validly")
    _require_trace_execution_match(trace, full_execution)
    comparison = compare_semantic_banks(online_post, full_records)
    if not comparison["equal"]:
        raise RuntimeError(
            "canonical trace replay differs from online semantic bank: "
            f"{comparison['kind']}"
        )

    counterfactual_records, counterfactual_execution = apply_manager_action(
        pre_records,
        observation,
        trace.manager_batch(omit_action_indices=omitted),
        related_old_memories=related,
        max_text_chars=max_text_chars,
    )
    if not counterfactual_execution.get("valid_action"):
        raise RuntimeError(
            f"counterfactual coalition trace batch {omitted} did not execute validly"
        )
    receipt_rows = counterfactual_execution.get("actions")
    expected_receipts = len(trace.actions) - len(omitted)
    if not isinstance(receipt_rows, list) or len(receipt_rows) != expected_receipts:
        raise RuntimeError(
            "counterfactual coalition action receipt count differs from retained batch"
        )

    full_semantic_hash = semantic_bank_sha256(full_records)
    counterfactual_hash = bank_sha256(counterfactual_records)
    counterfactual_semantic_hash = semantic_bank_sha256(counterfactual_records)
    trace_identity = trace.identity_sha256()
    omission_key = hashlib.sha256(_canonical_json({
        "trace_identity_sha256": trace_identity,
        "action_indices": omitted,
    }).encode()).hexdigest()
    return ActionCoalitionIntervention(
        action_indices=omitted,
        trace_identity_sha256=trace_identity,
        omission_key_sha256=omission_key,
        full_replay_match_kind=str(comparison["kind"]),
        full_bank_sha256=bank_sha256(full_records),
        counterfactual_bank_sha256=counterfactual_hash,
        counterfactual_semantic_sha256=counterfactual_semantic_hash,
        intervention_changed_bank=(
            counterfactual_semantic_hash != full_semantic_hash
        ),
        counterfactual_records=tuple(counterfactual_records),
        counterfactual_execution=dict(counterfactual_execution),
    )


def omit_action_component_trace(
    trace: CanonicalExecutorTrace,
    action_indices: Sequence[int],
    *,
    max_text_chars: int = 4000,
) -> ActionCoalitionIntervention:
    """Replay one canonical multi-action omission from the exact pre-state."""
    return _omit_action_indices_trace(
        trace,
        action_indices,
        max_text_chars=max_text_chars,
        minimum_omissions=2,
        require_executor_order=False,
        omission_label="coalition omission",
    )


def omit_ordered_action_prefix_trace(
    trace: CanonicalExecutorTrace,
    ordered_prefix: Sequence[int],
    *,
    max_text_chars: int = 4000,
) -> ActionCoalitionIntervention:
    """Replay a nonempty executor-ordered deletion-path prefix."""
    return _omit_action_indices_trace(
        trace,
        ordered_prefix,
        max_text_chars=max_text_chars,
        minimum_omissions=1,
        require_executor_order=True,
        omission_label="ordered-prefix omission",
    )


def bounded_difference_rewards(
    full_reward: float,
    counterfactual_rewards: Sequence[float],
    *,
    absolute_clip: Optional[float] = 1.0,
) -> tuple[float, ...]:
    """Return bounded ``R(full) - R(without action)`` values."""
    full = float(full_reward)
    values = [float(value) for value in counterfactual_rewards]
    if not math.isfinite(full) or any(not math.isfinite(value) for value in values):
        raise ValueError("difference rewards must be finite")
    if absolute_clip is not None and absolute_clip <= 0:
        raise ValueError("absolute_clip must be positive or None")
    output = [full - value for value in values]
    if absolute_clip is not None:
        bound = float(absolute_clip)
        output = [max(-bound, min(bound, value)) for value in output]
    return tuple(output)
