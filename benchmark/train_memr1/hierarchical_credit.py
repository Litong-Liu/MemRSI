#!/usr/bin/env python3
"""Pure helpers for action/session/conversation-level GRPO credit.

The default trainer broadcasts one session advantage to every token in a
manager completion.  This module does not change that default.  It provides a
separately testable path that:

* attributes QA outcome to actions through source provenance and retrieved IDs;
* normalizes action and conversation returns separately from session return;
* locates action-object spans so different actions in one JSON batch can carry
  different token advantages.

Gold clue IDs are reward-only supervision, exactly like gold answers.  They are
never inserted into the manager prompt.
"""

from __future__ import annotations

import math
import json
import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable, Mapping, Optional, Sequence

@dataclass(frozen=True)
class ActionAttribution:
    action_index: int
    operation: str
    provenance_ids: tuple[str, ...]
    clue_qa_indices: tuple[int, ...]
    retrieved_qa_indices: tuple[int, ...]
    local_score: Optional[float]
    used_by_retrieval: bool
    is_duplicate: bool = False


@dataclass(frozen=True)
class RolloutCredit:
    syntax_advantage: float
    action_advantages: tuple[float, ...]
    local_scores: tuple[Optional[float], ...]
    conversation_advantage: float


CharSpan = tuple[int, int]


@dataclass(frozen=True)
class ActionFieldSpans:
    """Exact character spans for one canonical manager action.

    Field spans include the JSON key and value. Value spans contain only the
    value. V3 credit uses the value spans so generic schema tokens do not
    receive operation- or content-specific credit.
    """

    action_span: CharSpan
    operation_field_span: CharSpan
    operation_value_span: CharSpan
    target_memory_indices_field_span: CharSpan
    target_memory_indices_value_span: CharSpan
    target_index_spans: tuple[CharSpan, ...]
    memory_field_span: CharSpan
    memory_value_span: CharSpan
    has_memory_payload: bool

    @property
    def decision_spans(self) -> tuple[CharSpan, CharSpan]:
        """Operation and target-array values that make the policy decision."""
        return (self.operation_value_span, self.target_memory_indices_value_span)

    @property
    def content_spans(self) -> tuple[CharSpan, ...]:
        """Non-null memory payload, absent for DELETE and NOOP."""
        return (self.memory_value_span,) if self.has_memory_payload else ()


@dataclass(frozen=True)
class ActionDecisionDiagnostic:
    """Objective decision diagnostics for one strictly parsed action."""

    action_index: int
    operation: str
    target_memory_indices: tuple[int, ...]
    target_range_valid: bool
    is_duplicate: bool
    operation_correct: Optional[bool]
    required_update_target_hit: Optional[bool]
    decision_score: Optional[float]


@dataclass(frozen=True)
class DecisionBehaviorDiagnostics:
    """JSON-serializable natural or synthetic decision-behavior summary."""

    action_shape_valid: bool
    target_range_valid: bool
    has_duplicate_actions: Optional[bool]
    duplicate_action_count: int
    expected_primary_operation: Optional[str]
    operation_correct: Optional[bool]
    required_update_target_indices: Optional[tuple[int, ...]]
    covered_required_update_target_indices: tuple[int, ...]
    required_target_coverage: Optional[float]
    actions: tuple[ActionDecisionDiagnostic, ...]
    parse_error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a structure accepted directly by :func:`json.dumps`."""
        return asdict(self)


@dataclass(frozen=True)
class QAActionContribution:
    """One action's conservative evidence share for one answer QA."""

    qa_index: int
    clue_ids: tuple[str, ...]
    contributed_clue_ids: tuple[str, ...]
    evidence_share: float
    reward_contribution: Optional[float]
    qa_channel: str = "current"


@dataclass(frozen=True)
class CoalitionActionAttribution:
    """Multi-evidence attribution whose QA credit is conserved across actions."""

    action_index: int
    operation: str
    provenance_ids: tuple[str, ...]
    contributions: tuple[QAActionContribution, ...]
    local_score: Optional[float]
    used_by_retrieval: bool
    is_duplicate: bool = False


@dataclass(frozen=True)
class V3ChannelWeights:
    """Raw or active-renormalized weights for the four V3 channels."""

    session: float
    content: float
    conversation: float
    decision: float


@dataclass(frozen=True)
class V3RolloutCredit:
    """Field-level advantages and masks for one rollout's strict actions."""

    syntax_advantage: float
    decision_advantages: tuple[float, ...]
    content_advantages: tuple[float, ...]
    decision_masks: tuple[bool, ...]
    content_masks: tuple[bool, ...]
    conversation_advantage: float


@dataclass(frozen=True)
class V3CreditComposition:
    """Complete pure V3 composition result before token projection."""

    rollouts: tuple[V3RolloutCredit, ...]
    active_channels: tuple[str, ...]
    requested_weights: V3ChannelWeights
    effective_weights: V3ChannelWeights

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetentionCausalityDiagnostics:
    """Whether rollout-level retention spread has localized action evidence."""

    rollout_count: int
    conversation_reward_std: float
    conversation_channel_active: bool
    actions: int
    actions_with_retention_evidence: int
    retention_local_score_std: float
    warning: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class V3PreparedRollout:
    """Strict per-rollout ingredients before group-relative composition."""

    valid_for_credit: bool
    field_spans: tuple[ActionFieldSpans, ...]
    content_attributions: tuple[CoalitionActionAttribution, ...]
    content_scores: tuple[Optional[float], ...]
    decision_diagnostics: Optional[DecisionBehaviorDiagnostics]
    decision_scores: tuple[Optional[float], ...]
    current_scored_qas: int
    retention_scored_qas: int
    parse_error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _JsonMember:
    key: str
    field_span: CharSpan
    value: "_JsonNode"


@dataclass(frozen=True)
class _JsonNode:
    kind: str
    span: CharSpan
    value: Any
    members: tuple[_JsonMember, ...] = ()
    elements: tuple["_JsonNode", ...] = ()


class _StrictJsonSpanParser:
    """Small RFC-8259 parser that retains exact source character spans."""

    def __init__(self, text: str, start: int = 0):
        self.text = text
        self.position = start
        self.decoder = json.JSONDecoder()

    def _skip_space(self) -> None:
        while self.position < len(self.text) and self.text[self.position] in " \t\r\n":
            self.position += 1

    def _string(self) -> _JsonNode:
        start = self.position
        self.position += 1
        escaped = False
        while self.position < len(self.text):
            char = self.text[self.position]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                self.position += 1
                fragment = self.text[start:self.position]
                try:
                    value = json.loads(fragment)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSON string at character {start}") from error
                return _JsonNode("string", (start, self.position), value)
            self.position += 1
        raise ValueError(f"unterminated JSON string at character {start}")

    def _array(self) -> _JsonNode:
        start = self.position
        self.position += 1
        elements: list[_JsonNode] = []
        self._skip_space()
        if self.position < len(self.text) and self.text[self.position] == "]":
            self.position += 1
            return _JsonNode("array", (start, self.position), [], elements=())
        while True:
            elements.append(self.value())
            self._skip_space()
            if self.position >= len(self.text):
                raise ValueError(f"unterminated JSON array at character {start}")
            char = self.text[self.position]
            self.position += 1
            if char == "]":
                return _JsonNode(
                    "array", (start, self.position),
                    [element.value for element in elements],
                    elements=tuple(elements),
                )
            if char != ",":
                raise ValueError(f"expected ',' or ']' at character {self.position - 1}")
            self._skip_space()

    def _object(self) -> _JsonNode:
        start = self.position
        self.position += 1
        members: list[_JsonMember] = []
        seen: set[str] = set()
        self._skip_space()
        if self.position < len(self.text) and self.text[self.position] == "}":
            self.position += 1
            return _JsonNode("object", (start, self.position), {}, members=())
        while True:
            self._skip_space()
            if self.position >= len(self.text) or self.text[self.position] != '"':
                raise ValueError(f"expected JSON object key at character {self.position}")
            key_node = self._string()
            key = str(key_node.value)
            if key in seen:
                raise ValueError(f"duplicate JSON object key {key!r}")
            seen.add(key)
            self._skip_space()
            if self.position >= len(self.text) or self.text[self.position] != ":":
                raise ValueError(f"expected ':' after JSON key at character {self.position}")
            self.position += 1
            value_node = self.value()
            members.append(_JsonMember(key, (key_node.span[0], value_node.span[1]), value_node))
            self._skip_space()
            if self.position >= len(self.text):
                raise ValueError(f"unterminated JSON object at character {start}")
            char = self.text[self.position]
            self.position += 1
            if char == "}":
                return _JsonNode(
                    "object", (start, self.position),
                    {member.key: member.value.value for member in members},
                    members=tuple(members),
                )
            if char != ",":
                raise ValueError(f"expected ',' or '}}' at character {self.position - 1}")
            self._skip_space()

    def value(self) -> _JsonNode:
        self._skip_space()
        if self.position >= len(self.text):
            raise ValueError("expected JSON value at end of input")
        char = self.text[self.position]
        if char == '"':
            return self._string()
        if char == "[":
            return self._array()
        if char == "{":
            return self._object()
        if char not in "-0123456789tfn":
            raise ValueError(f"invalid JSON value at character {self.position}")
        start = self.position
        try:
            value, end = self.decoder.raw_decode(self.text, self.position)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON value at character {start}") from error
        if isinstance(value, (dict, list, str)):
            raise ValueError(f"unexpected JSON value at character {start}")
        self.position = end
        kind = "null" if value is None else "bool" if isinstance(value, bool) else "number"
        return _JsonNode(kind, (start, end), value)


def _object_members(node: _JsonNode) -> dict[str, _JsonMember]:
    if node.kind != "object":
        raise ValueError("expected a JSON object")
    return {member.key: member for member in node.members}


def _strict_actions_root(completion: str) -> _JsonNode:
    """Find exactly one complete JSON object with a canonical `actions` field."""
    candidates: list[_JsonNode] = []
    for start, char in enumerate(completion):
        if char != "{":
            continue
        try:
            node = _StrictJsonSpanParser(completion, start).value()
        except ValueError:
            continue
        if node.kind == "object" and "actions" in _object_members(node):
            candidates.append(node)
    if not candidates:
        raise ValueError("completion has no complete JSON object with an actions field")
    # Nested action/memory objects cannot have an `actions` field in the
    # canonical schema. Multiple roots would otherwise make attribution
    # ambiguous, so fail closed instead of selecting one heuristically.
    if len(candidates) != 1:
        raise ValueError("completion has multiple JSON objects with an actions field")
    return candidates[0]


def action_field_spans(completion: str) -> list[ActionFieldSpans]:
    """Return strict operation/target and memory-payload spans per action.

    Unlike :func:`action_object_spans`, this V3 helper never salvages partial
    JSON. It also rejects duplicate/missing/extra action fields and invalid
    operation-specific shapes so malformed policy output cannot receive local
    token credit.
    """
    root = _strict_actions_root(completion)
    actions_node = _object_members(root)["actions"].value
    if actions_node.kind != "array":
        raise ValueError("actions must be a JSON array")

    output: list[ActionFieldSpans] = []
    required = {"operation", "target_memory_indices", "memory"}
    for action_index, action_node in enumerate(actions_node.elements):
        members = _object_members(action_node)
        if set(members) != required:
            raise ValueError(
                f"actions[{action_index}] fields must be exactly {sorted(required)}"
            )
        operation_node = members["operation"].value
        targets_node = members["target_memory_indices"].value
        memory_node = members["memory"].value
        operation = operation_node.value if operation_node.kind == "string" else None
        if operation not in {"ADD", "UPDATE", "DELETE", "NOOP"}:
            raise ValueError(f"actions[{action_index}] has invalid operation")
        if targets_node.kind != "array" or any(
            element.kind != "number"
            or isinstance(element.value, bool)
            or not isinstance(element.value, int)
            or element.value < 0
            for element in targets_node.elements
        ):
            raise ValueError(
                f"actions[{action_index}].target_memory_indices must be nonnegative integers"
            )
        targets = targets_node.value
        if operation in {"ADD", "NOOP"} and targets:
            raise ValueError(f"actions[{action_index}] {operation} requires empty targets")
        if operation in {"UPDATE", "DELETE"} and len(targets) != 1:
            raise ValueError(
                f"actions[{action_index}] {operation} requires exactly one target"
            )
        has_memory = memory_node.kind == "object"
        if operation in {"ADD", "UPDATE"} and not has_memory:
            raise ValueError(f"actions[{action_index}] {operation} requires a memory object")
        if operation in {"DELETE", "NOOP"} and memory_node.kind != "null":
            raise ValueError(f"actions[{action_index}] {operation} requires null memory")

        output.append(ActionFieldSpans(
            action_span=action_node.span,
            operation_field_span=members["operation"].field_span,
            operation_value_span=operation_node.span,
            target_memory_indices_field_span=members["target_memory_indices"].field_span,
            target_memory_indices_value_span=targets_node.span,
            target_index_spans=tuple(element.span for element in targets_node.elements),
            memory_field_span=members["memory"].field_span,
            memory_value_span=memory_node.span,
            has_memory_payload=has_memory,
        ))
    return output


def mean_conserving_field_token_advantages(
    offsets: Sequence[Sequence[int]],
    field_spans: Sequence[ActionFieldSpans],
    syntax_advantage: float,
    decision_advantages: Sequence[float],
    content_advantages: Sequence[float],
) -> list[float]:
    """Pure V3 projection from strict character fields to token advantages.

    Decision and content residuals are centered independently over their
    assigned tokens. Therefore neither channel changes the completion-wide
    mean session/syntax advantage. Tokens crossing a field boundary stay on
    syntax credit, preventing credit leakage between JSON fields.
    """
    action_count = len(field_spans)
    if len(decision_advantages) != action_count or len(content_advantages) != action_count:
        raise ValueError("field spans and per-action advantages differ in length")
    baseline = float(syntax_advantage)
    output = [baseline] * len(offsets)
    channels = (
        ("decision", [spans.decision_spans for spans in field_spans], decision_advantages),
        ("content", [spans.content_spans for spans in field_spans], content_advantages),
    )
    occupied: set[int] = set()
    for channel_name, spans_by_action, advantages in channels:
        token_actions: list[Optional[int]] = [None] * len(offsets)
        for token_index, pair in enumerate(offsets):
            if len(pair) != 2:
                raise ValueError("each token offset must contain exactly start and end")
            start, end = int(pair[0]), int(pair[1])
            if start < 0 or end < start:
                raise ValueError("token offsets must be ordered and nonnegative")
            if end == start:
                continue
            matches = [
                action_index
                for action_index, action_spans in enumerate(spans_by_action)
                if any(start >= span_start and end <= span_end
                       for span_start, span_end in action_spans)
            ]
            if len(matches) > 1:
                raise ValueError(f"token is contained in multiple {channel_name} actions")
            if matches:
                token_actions[token_index] = matches[0]
        expected = [index for index, spans in enumerate(spans_by_action) if spans]
        counts = [token_actions.count(index) for index in range(action_count)]
        if any(counts[index] == 0 for index in expected):
            raise RuntimeError(f"a {channel_name} field received no completion tokens")
        channel_tokens = [index for index, action in enumerate(token_actions) if action is not None]
        if not channel_tokens:
            continue
        if occupied.intersection(channel_tokens):
            raise ValueError("decision and content token assignments overlap")
        occupied.update(channel_tokens)
        residual_mean = statistics.fmean(
            float(advantages[token_actions[index]]) - baseline  # type: ignore[index]
            for index in channel_tokens
        )
        for token_index in channel_tokens:
            action_index = token_actions[token_index]
            assert action_index is not None
            output[token_index] = (
                baseline + float(advantages[action_index]) - baseline - residual_mean
            )
    return output


def group_mean_conserving_field_token_advantages(
    offsets_by_completion: Sequence[Sequence[Sequence[int]]],
    field_spans_by_completion: Sequence[Sequence[ActionFieldSpans]],
    syntax_advantages: Sequence[float],
    decision_advantages: Sequence[Sequence[float]],
    content_advantages: Sequence[Sequence[float]],
    decision_masks: Sequence[Sequence[bool]],
    content_masks: Sequence[Sequence[bool]],
) -> list[list[float]]:
    """Project V3 fields while conserving residual means over a GRPO group.

    Centering action residuals independently inside each completion erases a
    local signal whenever that completion has only one scored action. This
    projector instead centers each channel across all scored field tokens in
    the rollout group. Explicit masks keep unscored actions at their rollout's
    syntax baseline and out of the centering population.
    """
    completion_count = len(offsets_by_completion)
    outer = (
        field_spans_by_completion, syntax_advantages, decision_advantages,
        content_advantages, decision_masks, content_masks,
    )
    if any(len(value) != completion_count for value in outer):
        raise ValueError("V3 group projection completion counts differ")
    output = [
        [float(syntax_advantages[index])] * len(offsets)
        for index, offsets in enumerate(offsets_by_completion)
    ]
    occupied: set[tuple[int, int]] = set()
    channels = (
        ("decision", decision_advantages, decision_masks, "decision_spans"),
        ("content", content_advantages, content_masks, "content_spans"),
    )
    for channel_name, channel_advantages, channel_masks, span_attribute in channels:
        assignments: list[tuple[int, int, int, float]] = []
        for completion_index, (offsets, field_spans, advantages, masks) in enumerate(zip(
            offsets_by_completion,
            field_spans_by_completion,
            channel_advantages,
            channel_masks,
        )):
            action_count = len(field_spans)
            if len(advantages) != action_count or len(masks) != action_count:
                raise ValueError(
                    f"completion {completion_index} {channel_name} action counts differ"
                )
            spans_by_action = [
                tuple(getattr(spans, span_attribute)) for spans in field_spans
            ]
            for action_index, enabled in enumerate(masks):
                if enabled and not spans_by_action[action_index]:
                    raise ValueError(
                        f"completion {completion_index} action {action_index} has "
                        f"masked-on {channel_name} credit but no field span"
                    )
            counts = [0] * action_count
            for token_index, pair in enumerate(offsets):
                if len(pair) != 2:
                    raise ValueError("each token offset must contain start and end")
                start, end = int(pair[0]), int(pair[1])
                if start < 0 or end < start:
                    raise ValueError("token offsets must be ordered and nonnegative")
                if end == start:
                    continue
                matches = [
                    action_index
                    for action_index, action_spans in enumerate(spans_by_action)
                    if masks[action_index] and any(
                        start >= span_start and end <= span_end
                        for span_start, span_end in action_spans
                    )
                ]
                if len(matches) > 1:
                    raise ValueError(
                        f"token is contained in multiple {channel_name} actions"
                    )
                if matches:
                    action_index = matches[0]
                    counts[action_index] += 1
                    residual = (
                        float(advantages[action_index])
                        - float(syntax_advantages[completion_index])
                    )
                    assignments.append(
                        (completion_index, token_index, action_index, residual)
                    )
            if any(enabled and counts[index] == 0 for index, enabled in enumerate(masks)):
                raise RuntimeError(
                    f"a masked-on {channel_name} field received no completion tokens"
                )
        if not assignments:
            continue
        residual_mean = statistics.fmean(item[3] for item in assignments)
        for completion_index, token_index, _, residual in assignments:
            identity = (completion_index, token_index)
            if identity in occupied:
                raise ValueError("decision and content token assignments overlap")
            occupied.add(identity)
            output[completion_index][token_index] = (
                float(syntax_advantages[completion_index])
                + residual - residual_mean
            )
    return output


def group_action_mass_conserving_field_token_advantages(
    offsets_by_completion: Sequence[Sequence[Sequence[int]]],
    field_spans_by_completion: Sequence[Sequence[ActionFieldSpans]],
    syntax_advantages: Sequence[float],
    decision_advantages: Sequence[Sequence[float]],
    content_advantages: Sequence[Sequence[float]],
    decision_masks: Sequence[Sequence[bool]],
    content_masks: Sequence[Sequence[bool]],
) -> list[list[float]]:
    """Project equal total residual mass per scored action, not per token.

    The existing group projector conserves the token-weighted mean, which makes
    a local action's effective total gradient depend on field length. Here each
    channel first centers residuals across scored actions (the population used
    by V3 normalization), then assigns
    ``residual * completion_tokens / scored_actions`` total mass to every
    action. Dividing by that action's own field-token count both removes
    payload-length bias and prevents short decision fields from being diluted
    relative to content merely because they contain fewer tokens. Thus the V3
    channel weights, rather than field coverage, control channel mass. Unscored
    actions remain exactly at their rollout syntax baseline.
    """
    completion_count = len(offsets_by_completion)
    outer = (
        field_spans_by_completion, syntax_advantages, decision_advantages,
        content_advantages, decision_masks, content_masks,
    )
    if any(len(value) != completion_count for value in outer):
        raise ValueError("V3 action-mass projection completion counts differ")
    output = [
        [float(syntax_advantages[index])] * len(offsets)
        for index, offsets in enumerate(offsets_by_completion)
    ]
    occupied: set[tuple[int, int]] = set()
    channels = (
        ("decision", decision_advantages, decision_masks, "decision_spans"),
        ("content", content_advantages, content_masks, "content_spans"),
    )
    for channel_name, channel_advantages, channel_masks, span_attribute in channels:
        assignments: list[tuple[int, int, tuple[int, int]]] = []
        action_residuals: dict[tuple[int, int], float] = {}
        token_counts: dict[tuple[int, int], int] = {}
        for completion_index, (offsets, field_spans, advantages, masks) in enumerate(zip(
            offsets_by_completion,
            field_spans_by_completion,
            channel_advantages,
            channel_masks,
        )):
            action_count = len(field_spans)
            if len(advantages) != action_count or len(masks) != action_count:
                raise ValueError(
                    f"completion {completion_index} {channel_name} action counts differ"
                )
            spans_by_action = [
                tuple(getattr(spans, span_attribute)) for spans in field_spans
            ]
            for action_index, enabled in enumerate(masks):
                if enabled and not spans_by_action[action_index]:
                    raise ValueError(
                        f"completion {completion_index} action {action_index} has "
                        f"masked-on {channel_name} credit but no field span"
                    )
                if enabled:
                    key = (completion_index, action_index)
                    action_residuals[key] = (
                        float(advantages[action_index])
                        - float(syntax_advantages[completion_index])
                    )
                    token_counts[key] = 0
            for token_index, pair in enumerate(offsets):
                if len(pair) != 2:
                    raise ValueError("each token offset must contain start and end")
                start, end = int(pair[0]), int(pair[1])
                if start < 0 or end < start:
                    raise ValueError("token offsets must be ordered and nonnegative")
                if end == start:
                    continue
                matches = [
                    action_index
                    for action_index, action_spans in enumerate(spans_by_action)
                    if masks[action_index] and any(
                        start >= span_start and end <= span_end
                        for span_start, span_end in action_spans
                    )
                ]
                if len(matches) > 1:
                    raise ValueError(
                        f"token is contained in multiple {channel_name} actions"
                    )
                if matches:
                    key = (completion_index, matches[0])
                    token_counts[key] += 1
                    assignments.append((completion_index, token_index, key))
        if not assignments:
            continue
        empty = [key for key, count in token_counts.items() if count == 0]
        if empty:
            raise RuntimeError(
                f"masked-on {channel_name} actions received no completion tokens: {empty}"
            )
        action_center = statistics.fmean(action_residuals.values())
        completion_tokens_per_action = (
            sum(len(offsets) for offsets in offsets_by_completion)
            / len(action_residuals)
        )
        for completion_index, token_index, key in assignments:
            identity = (completion_index, token_index)
            if identity in occupied:
                raise ValueError("decision and content token assignments overlap")
            occupied.add(identity)
            centered = action_residuals[key] - action_center
            output[completion_index][token_index] = (
                float(syntax_advantages[completion_index])
                + centered * completion_tokens_per_action / token_counts[key]
            )
    return output


def decision_behavior_diagnostics(
    completion: str,
    related_memory_count: int,
    *,
    expected_primary_operation: Optional[str] = None,
    required_update_target_indices: Optional[Sequence[int]] = None,
) -> DecisionBehaviorDiagnostics:
    """Diagnose V3 memory decisions without inventing natural-data labels.

    Score definition (always bounded to ``[-1, 1]``):

    * Natural contract (both expected arguments omitted): per-action scores,
      operation correctness, and required-target coverage are ``None``. Only
      strict outer/action-shape validity, target range, and semantic duplicates are
      reported.
    * Synthetic contract: each action gets an explicit operation component,
      ``+1`` for the contracted operation and ``-1`` otherwise. ``MIXED``
      explicitly labels both UPDATE and ADD as correct operations.
    * When required UPDATE targets are explicitly supplied, each UPDATE also
      gets a target component: ``+1`` for a required target and ``-1`` for any
      other target. The action score is the arithmetic mean of its available
      explicit components.
    * An out-of-range or duplicate synthetic action is deterministically
      overridden to ``-1``. A missing required target creates no imaginary
      action label; it lowers only the separately reported coverage.

    ``action_shape_valid`` covers only strict JSON, the top-level wrapper, and
    canonical action fields/types. It deliberately does not duplicate the
    complete memory.metadata/images manager schema. Trainer integration must
    still require the strict executor gate and :func:`valid_for_policy_credit`
    before applying local credit.

    Malformed/truncated output is never salvaged: it returns
    ``action_shape_valid=False`` with no actions or token-local scores.
    Invalid caller-provided contracts raise ``ValueError`` rather than
    silently changing reward semantics.
    """
    if isinstance(related_memory_count, bool) or not isinstance(related_memory_count, int):
        raise ValueError("related_memory_count must be a nonnegative integer")
    if related_memory_count < 0:
        raise ValueError("related_memory_count must be a nonnegative integer")

    expected: Optional[str]
    if expected_primary_operation is None:
        expected = None
    else:
        expected = str(expected_primary_operation).strip().upper()
        if expected not in {"ADD", "UPDATE", "DELETE", "NOOP", "MIXED"}:
            raise ValueError(f"invalid expected_primary_operation: {expected!r}")

    required: Optional[tuple[int, ...]]
    if required_update_target_indices is None:
        required = None
    else:
        raw_required = list(required_update_target_indices)
        if not raw_required or any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            for index in raw_required
        ):
            raise ValueError(
                "required_update_target_indices must contain nonnegative integers"
            )
        if len(set(raw_required)) != len(raw_required):
            raise ValueError("required_update_target_indices must be unique")
        required = tuple(sorted(raw_required))
        if expected not in {"UPDATE", "MIXED"}:
            raise ValueError(
                "required UPDATE targets require expected operation UPDATE or MIXED"
            )
        if any(index >= related_memory_count for index in required):
            raise ValueError("required UPDATE target is outside related memory range")

    synthetic_contract = expected is not None or required is not None
    try:
        spans = action_field_spans(completion)
        root = _strict_actions_root(completion)
        root_members = _object_members(root)
        if set(root_members) != {"actions"}:
            raise ValueError("top-level JSON object must contain exactly actions")
        actions_node = root_members["actions"].value
        actions = actions_node.value
        if not isinstance(actions, list) or len(actions) != len(spans):
            raise ValueError("strict action payloads and spans differ in length")
    except ValueError as error:
        return DecisionBehaviorDiagnostics(
            action_shape_valid=False,
            target_range_valid=False,
            has_duplicate_actions=None,
            duplicate_action_count=0,
            expected_primary_operation=expected,
            operation_correct=False if expected is not None else None,
            required_update_target_indices=required,
            covered_required_update_target_indices=(),
            required_target_coverage=0.0 if required is not None else None,
            actions=(),
            parse_error=str(error),
        )

    operations = [str(action["operation"]) for action in actions]
    if expected is None:
        operation_correct: Optional[bool] = None
    elif expected == "NOOP":
        operation_correct = operations == ["NOOP"]
    elif expected == "MIXED":
        operation_correct = {"UPDATE", "ADD"}.issubset(operations)
    else:
        operation_correct = expected in operations

    update_targets = {
        int(action["target_memory_indices"][0])
        for action in actions
        if action["operation"] == "UPDATE"
    }
    if required is None:
        covered: tuple[int, ...] = ()
        coverage: Optional[float] = None
    else:
        covered = tuple(sorted(set(required).intersection(update_targets)))
        coverage = len(covered) / len(required)

    diagnostics: list[ActionDecisionDiagnostic] = []
    signatures: set[str] = set()
    for action_index, action in enumerate(actions):
        operation = str(action["operation"])
        targets = tuple(int(index) for index in action["target_memory_indices"])
        range_valid = all(index < related_memory_count for index in targets)
        signature = json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        duplicate = signature in signatures
        signatures.add(signature)

        if expected is None:
            per_action_operation_correct: Optional[bool] = None
        elif expected == "MIXED":
            per_action_operation_correct = operation in {"UPDATE", "ADD"}
        else:
            per_action_operation_correct = operation == expected

        target_hit: Optional[bool] = None
        if required is not None and operation == "UPDATE":
            target_hit = targets[0] in required

        score: Optional[float] = None
        if synthetic_contract:
            components: list[float] = []
            if per_action_operation_correct is not None:
                components.append(1.0 if per_action_operation_correct else -1.0)
            if target_hit is not None:
                components.append(1.0 if target_hit else -1.0)
            score = statistics.fmean(components) if components else None
            if duplicate or not range_valid:
                score = -1.0
            if score is not None:
                score = max(-1.0, min(1.0, float(score)))

        diagnostics.append(ActionDecisionDiagnostic(
            action_index=action_index,
            operation=operation,
            target_memory_indices=targets,
            target_range_valid=range_valid,
            is_duplicate=duplicate,
            operation_correct=per_action_operation_correct,
            required_update_target_hit=target_hit,
            decision_score=score,
        ))

    return DecisionBehaviorDiagnostics(
        action_shape_valid=True,
        target_range_valid=all(row.target_range_valid for row in diagnostics),
        has_duplicate_actions=any(row.is_duplicate for row in diagnostics),
        duplicate_action_count=sum(row.is_duplicate for row in diagnostics),
        expected_primary_operation=expected,
        operation_correct=operation_correct,
        required_update_target_indices=required,
        covered_required_update_target_indices=covered,
        required_target_coverage=coverage,
        actions=tuple(diagnostics),
    )


def valid_for_policy_credit(
    action_log: Mapping[str, Any],
    behavior: Optional[Mapping[str, Any]] = None,
    *,
    stopped_by_guard: bool = False,
) -> bool:
    """A salvaged partial batch is executable but not a valid policy action.

    The inference parser deliberately salvages balanced action objects from a
    truncated outer ``actions`` array. That protects the memory bank, but the
    sampled policy output is still malformed and must receive the validity
    penalty rather than action-span credit (whose JSON spans are unbalanced).
    """
    diagnostics = behavior or {}
    return bool(action_log.get("valid_action", False)) and not bool(
        action_log.get("truncated", False) or diagnostics.get("truncated", False)
    ) and not bool(stopped_by_guard or diagnostics.get("stopped_by_guard", False))


def gate_action_attributions(
    attributions: Sequence[ActionAttribution], *, valid: bool
) -> tuple[ActionAttribution, ...]:
    """Remove invalid-turn scores without changing action alignment.

    Invalid actions must not enter group-level normalization: even if their
    token projection is later replaced by a validity penalty, their score
    would otherwise shift the mean and variance used for valid rollouts.
    """
    if valid:
        return tuple(attributions)
    return tuple(replace(row, local_score=None) for row in attributions)


def _flatten_ids(value: Any) -> list[str]:
    if isinstance(value, (list, tuple, set)):
        output: list[str] = []
        for item in value:
            output.extend(_flatten_ids(item))
        return output
    if value in (None, ""):
        return []
    return [str(value)]


def _unique(values: Iterable[Any]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if text and text not in seen:
            seen.add(text)
            output.append(text)
    return output


def _actions_from_completion(completion: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", completion):
        try:
            payload, _ = decoder.raw_decode(completion[match.start() :])
        except json.JSONDecodeError:
            continue
        actions = payload.get("actions") if isinstance(payload, dict) else None
        if not isinstance(actions, list):
            continue
        if all(isinstance(action, dict) and str(action.get("operation", "")).upper() in {
            "ADD", "UPDATE", "DELETE", "NOOP"
        } for action in actions):
            return actions
    return []


def _normalize_images(memory: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    images = memory.get("images")
    if isinstance(images, list):
        return [image for image in images if isinstance(image, Mapping)]
    image = memory.get("image")
    return [image] if isinstance(image, Mapping) else []


def action_provenance_ids(action: Mapping[str, Any]) -> tuple[str, ...]:
    """Return all dialogue/image IDs explicitly retained by an action."""
    memory = action.get("memory") if isinstance(action.get("memory"), dict) else {}
    metadata = memory.get("metadata") if isinstance(memory.get("metadata"), dict) else {}
    values: list[Any] = []
    for key in ("source_dialogue_ids", "source_image_ids"):
        values.extend(_flatten_ids(metadata.get(key)))
    for image in _normalize_images(memory):
        values.extend(_flatten_ids(image.get("img_id")))
        values.extend(_flatten_ids(image.get("dialogue_id")))
        values.extend(_flatten_ids(image.get("source_dialogue_id")))
    return tuple(_unique(values))


def qa_clue_ids(qa: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(_unique(_flatten_ids(qa.get("clue"))))


def _per_qa_map(per_qa: Optional[Sequence[Mapping[str, Any]]]) -> dict[int, Mapping[str, Any]]:
    return {int(row.get("qa_index", -1)): row for row in (per_qa or [])}


def attribute_actions(
    completion: str,
    qa_group: Sequence[Mapping[str, Any]],
    per_qa: Optional[Sequence[Mapping[str, Any]]] = None,
    mask_unscored: bool = False,
) -> list[ActionAttribution]:
    """Attribute scored QAs to each parsed action using provenance overlap.

    `clue_qa_indices` is the causal eligibility mask. `retrieved_qa_indices`
    records whether the action's evidence was actually exposed to the answer
    agent.  The local score is the mean F1 of clue-eligible QAs that also
    retrieved the action; if retrieval diagnostics are unavailable it falls
    back to all clue-eligible QAs. An unused action receives 0 rather than a
    fabricated counterfactual value.
    """
    actions = _actions_from_completion(completion)
    score_rows = _per_qa_map(per_qa)
    output: list[ActionAttribution] = []
    seen_actions: set[str] = set()
    for action_index, action in enumerate(actions):
        signature = json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        is_duplicate = signature in seen_actions
        seen_actions.add(signature)
        provenance = set(action_provenance_ids(action))
        clue_hits: list[int] = []
        retrieval_hits: list[int] = []
        for qa in qa_group:
            qa_index = int(qa.get("qa_index", -1))
            if not is_duplicate and provenance.intersection(qa_clue_ids(qa)):
                clue_hits.append(qa_index)
            score_row = score_rows.get(qa_index)
            if not is_duplicate and score_row and provenance.intersection(_flatten_ids(score_row.get("retrieved_ids"))):
                retrieval_hits.append(qa_index)

        eligible = sorted(set(clue_hits).intersection(retrieval_hits)) if per_qa is not None else clue_hits
        scored = [float(score_rows[index].get("f1", 0.0)) for index in eligible if index in score_rows]
        local_score: Optional[float]
        operation = str(action.get("operation", "")).upper()
        if per_qa is None:
            local_score = None
        elif is_duplicate:
            local_score = 0.0
        elif mask_unscored and (operation in {"NOOP", "DELETE"} or not clue_hits):
            # These actions have no answer-F1 counterfactual. Treating them as
            # zero would make group normalization actively punish a correct
            # NOOP/DELETE or a memory intended only for future retention.
            local_score = None
        elif scored:
            local_score = statistics.fmean(scored)
        else:
            local_score = 0.0
        output.append(
            ActionAttribution(
                action_index=action_index,
                operation=operation,
                provenance_ids=tuple(sorted(provenance)),
                clue_qa_indices=tuple(sorted(set(clue_hits))),
                retrieved_qa_indices=tuple(sorted(set(retrieval_hits))),
                local_score=local_score,
                used_by_retrieval=bool(retrieval_hits),
                is_duplicate=is_duplicate,
            )
        )
    return output


def attribution_summary(
    completion: str,
    qa_group: Sequence[Mapping[str, Any]],
    per_qa: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    actions = attribute_actions(completion, qa_group, per_qa)
    qa_indices = {int(qa.get("qa_index", -1)) for qa in qa_group}
    clue_covered = {index for action in actions for index in action.clue_qa_indices}
    retrieval_covered = {index for action in actions for index in action.retrieved_qa_indices}
    return {
        "num_actions": len(actions),
        "actions_with_clue_credit": sum(bool(action.clue_qa_indices) for action in actions),
        "actions_used_by_retrieval": sum(action.used_by_retrieval for action in actions),
        "action_clue_coverage": (
            sum(bool(action.clue_qa_indices) for action in actions) / len(actions) if actions else 0.0
        ),
        "action_retrieval_use": (
            sum(action.used_by_retrieval for action in actions) / len(actions) if actions else 0.0
        ),
        "qa_clue_coverage": len(clue_covered.intersection(qa_indices)) / max(1, len(qa_indices)),
        "qa_retrieval_coverage": len(retrieval_covered.intersection(qa_indices)) / max(1, len(qa_indices)),
        "actions": [asdict(action) for action in actions],
    }


def _strict_actions(completion: str) -> list[dict[str, Any]]:
    """Return canonical action payloads after the V3 action-shape gate."""
    spans = action_field_spans(completion)
    root = _strict_actions_root(completion)
    root_members = _object_members(root)
    if set(root_members) != {"actions"}:
        raise ValueError("top-level JSON object must contain exactly actions")
    actions = root_members["actions"].value.value
    if not isinstance(actions, list) or len(actions) != len(spans):
        raise ValueError("strict action payloads and spans differ in length")
    return actions


def attribute_action_coalitions_from_actions(
    actions: Sequence[Mapping[str, Any]],
    qa_group: Sequence[Mapping[str, Any]],
    per_qa: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    mask_unscored: bool = True,
    qa_channel: str = "current",
) -> list[CoalitionActionAttribution]:
    """Conservatively attribute reward across canonical action payloads.

    For each QA, every grounded clue contributes ``1 / num_clues`` evidence.
    If several non-duplicate actions retain the same clue, that clue's share is
    divided equally among them. When retrieval diagnostics are available, an
    action contributes only clue IDs that were actually retrieved for the QA.
    Therefore the sum of action contributions for one QA is exactly
    ``F1 * covered_clue_fraction`` and can never exceed the observed F1.

    This is evidence allocation, not an invented counterfactual. DELETE/NOOP,
    actions with no grounded contribution, and natural examples without
    per-QA scores remain unscored when ``mask_unscored`` is true. Duplicate
    actions are excluded from the coalition and receive zero local score when
    scores exist, leaving the decision channel free to penalize duplication.

    Callers providing executor-native payloads must separately prove strict
    syntax/span admission and executor validity before applying policy credit.
    """
    qa_channel = str(qa_channel).strip()
    if not qa_channel:
        raise ValueError("qa_channel must be nonempty")
    if any(not isinstance(action, Mapping) for action in actions):
        raise ValueError("canonical actions must all be mappings")
    actions = [dict(action) for action in actions]
    score_rows = _per_qa_map(per_qa)
    signatures: set[str] = set()
    duplicates: list[bool] = []
    provenances: list[set[str]] = []
    for action in actions:
        signature = json.dumps(
            action, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        duplicates.append(signature in signatures)
        signatures.add(signature)
        provenances.append(set(action_provenance_ids(action)))

    contributions_by_action: list[list[QAActionContribution]] = [
        [] for _ in actions
    ]
    scored_qa_count = sum(
        bool(qa_clue_ids(qa)) and int(qa.get("qa_index", -1)) in score_rows
        for qa in qa_group
    )
    for qa in qa_group:
        qa_index = int(qa.get("qa_index", -1))
        clues = tuple(sorted(set(qa_clue_ids(qa))))
        if not clues:
            continue
        score_row = score_rows.get(qa_index)
        retrieved = (
            set(_flatten_ids(score_row.get("retrieved_ids")))
            if score_row is not None and per_qa is not None
            else None
        )
        evidence_by_action: list[set[str]] = []
        for action_index, provenance in enumerate(provenances):
            evidence = provenance.intersection(clues)
            if retrieved is not None:
                evidence.intersection_update(retrieved)
            if duplicates[action_index]:
                evidence.clear()
            evidence_by_action.append(evidence)
        contributors_per_clue = {
            clue: sum(clue in evidence for evidence in evidence_by_action)
            for clue in clues
        }
        qa_f1 = (
            float(score_row.get("f1", 0.0)) if score_row is not None else None
        )
        for action_index, evidence in enumerate(evidence_by_action):
            if not evidence:
                continue
            evidence_share = sum(
                1.0 / contributors_per_clue[clue] for clue in evidence
            ) / len(clues)
            contribution = qa_f1 * evidence_share if qa_f1 is not None else None
            contributions_by_action[action_index].append(QAActionContribution(
                qa_index=qa_index,
                clue_ids=clues,
                contributed_clue_ids=tuple(sorted(evidence)),
                evidence_share=evidence_share,
                reward_contribution=contribution,
                qa_channel=qa_channel,
            ))

    output: list[CoalitionActionAttribution] = []
    has_scores = bool(score_rows)
    for action_index, action in enumerate(actions):
        contributions = contributions_by_action[action_index]
        if duplicates[action_index] and has_scores:
            local_score: Optional[float] = 0.0
        elif not has_scores:
            local_score = None
        elif any(row.reward_contribution is not None for row in contributions):
            local_score = sum(
                float(row.reward_contribution or 0.0) for row in contributions
            ) / max(1, scored_qa_count)
        elif mask_unscored:
            local_score = None
        else:
            local_score = 0.0
        output.append(CoalitionActionAttribution(
            action_index=action_index,
            operation=str(action.get("operation") or "").upper(),
            provenance_ids=tuple(sorted(provenances[action_index])),
            contributions=tuple(contributions),
            local_score=local_score,
            used_by_retrieval=bool(contributions) if has_scores else False,
            is_duplicate=duplicates[action_index],
        ))
    return output


def attribute_action_coalitions(
    completion: str,
    qa_group: Sequence[Mapping[str, Any]],
    per_qa: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    mask_unscored: bool = True,
    qa_channel: str = "current",
) -> list[CoalitionActionAttribution]:
    """Parse a strict completion, then attribute its canonical actions."""
    return attribute_action_coalitions_from_actions(
        _strict_actions(completion),
        qa_group,
        per_qa,
        mask_unscored=mask_unscored,
        qa_channel=qa_channel,
    )


def scored_clue_qa_count(
    qa_group: Sequence[Mapping[str, Any]],
    per_qa: Optional[Sequence[Mapping[str, Any]]],
) -> int:
    """Count QAs that define clue evidence and have a scorer row."""
    score_rows = _per_qa_map(per_qa)
    return sum(
        bool(qa_clue_ids(qa)) and int(qa.get("qa_index", -1)) in score_rows
        for qa in qa_group
    )


def merge_action_coalition_channels(
    channels: Sequence[
        tuple[str, Sequence[CoalitionActionAttribution], int]
    ],
) -> tuple[CoalitionActionAttribution, ...]:
    """Merge current and retention evidence on one shared action sequence.

    Each input local score was normalized by its own channel's scored QA count.
    Recomputing from the conserved per-QA contributions avoids averaging those
    channel means equally when they contain different numbers of QAs. QA
    indices may overlap across channels; ``qa_channel`` keeps their provenance
    unambiguous in diagnostics.
    """
    if not channels:
        return ()
    action_count = len(channels[0][1])
    total_scored_qas = 0
    for label, attributions, scored_qas in channels:
        label = str(label).strip()
        if not label:
            raise ValueError("coalition channel label must be nonempty")
        if len(attributions) != action_count:
            raise ValueError("coalition channels differ in action count")
        if isinstance(scored_qas, bool) or not isinstance(scored_qas, int) or scored_qas < 0:
            raise ValueError("scored QA counts must be nonnegative integers")
        total_scored_qas += scored_qas
        for action in attributions:
            if any(row.qa_channel != label for row in action.contributions):
                raise ValueError("contribution QA channel differs from channel label")

    output: list[CoalitionActionAttribution] = []
    for action_index in range(action_count):
        rows = [channel[1][action_index] for channel in channels]
        reference = rows[0]
        if any(
            row.action_index != reference.action_index
            or row.operation != reference.operation
            or row.provenance_ids != reference.provenance_ids
            or row.is_duplicate != reference.is_duplicate
            for row in rows[1:]
        ):
            raise ValueError("coalition channels do not describe the same actions")
        contributions = tuple(
            contribution
            for row in rows
            for contribution in row.contributions
        )
        scored_contributions = [
            float(contribution.reward_contribution)
            for contribution in contributions
            if contribution.reward_contribution is not None
        ]
        if reference.is_duplicate and total_scored_qas:
            local_score: Optional[float] = 0.0
        elif scored_contributions and total_scored_qas:
            local_score = sum(scored_contributions) / total_scored_qas
        else:
            local_score = None
        output.append(CoalitionActionAttribution(
            action_index=reference.action_index,
            operation=reference.operation,
            provenance_ids=reference.provenance_ids,
            contributions=contributions,
            local_score=local_score,
            used_by_retrieval=any(row.used_by_retrieval for row in rows),
            is_duplicate=reference.is_duplicate,
        ))
    return tuple(output)


def prepare_v3_rollout_credit(
    *,
    completion: str,
    action_log: Mapping[str, Any],
    behavior: Optional[Mapping[str, Any]],
    current_qa_group: Sequence[Mapping[str, Any]],
    current_per_qa: Optional[Sequence[Mapping[str, Any]]],
    retention_qa_group: Sequence[Mapping[str, Any]] = (),
    retention_per_qa: Optional[Sequence[Mapping[str, Any]]] = None,
    related_memory_count: int,
    stopped_by_guard: bool = False,
    expected_primary_operation: Optional[str] = None,
    required_update_target_indices: Optional[Sequence[int]] = None,
) -> V3PreparedRollout:
    """Prepare strict action/content/decision signals for one V3 rollout.

    This function never normalizes across rollouts and never projects tokens;
    those are group operations. It only validates one executor result, derives
    exact field spans, conservatively combines current and retention clue
    contributions, and attaches decision labels when an explicit synthetic
    contract is supplied. Natural examples receive no invented operation or
    target labels.
    """
    if isinstance(related_memory_count, bool) or not isinstance(
        related_memory_count, int
    ) or related_memory_count < 0:
        raise ValueError("related_memory_count must be a nonnegative integer")
    if not valid_for_policy_credit(
        action_log, behavior, stopped_by_guard=stopped_by_guard
    ):
        return V3PreparedRollout(
            valid_for_credit=False,
            field_spans=(),
            content_attributions=(),
            content_scores=(),
            decision_diagnostics=None,
            decision_scores=(),
            current_scored_qas=0,
            retention_scored_qas=0,
            parse_error="executor_or_rollout_validity_gate_failed",
        )
    try:
        spans = tuple(action_field_spans(completion))
        diagnostics = decision_behavior_diagnostics(
            completion,
            related_memory_count,
            expected_primary_operation=expected_primary_operation,
            required_update_target_indices=required_update_target_indices,
        )
        if not diagnostics.action_shape_valid:
            raise ValueError(diagnostics.parse_error or "decision shape invalid")
        current = tuple(attribute_action_coalitions(
            completion,
            current_qa_group,
            current_per_qa,
            qa_channel="current",
        ))
        current_count = scored_clue_qa_count(current_qa_group, current_per_qa)
        channels: list[
            tuple[str, Sequence[CoalitionActionAttribution], int]
        ] = [("current", current, current_count)]
        retention_count = 0
        if retention_qa_group:
            retention = tuple(attribute_action_coalitions(
                completion,
                retention_qa_group,
                retention_per_qa,
                qa_channel="retention",
            ))
            retention_count = scored_clue_qa_count(
                retention_qa_group, retention_per_qa
            )
            channels.append(("retention", retention, retention_count))
        combined = merge_action_coalition_channels(channels)
        if not (
            len(spans)
            == len(combined)
            == len(diagnostics.actions)
        ):
            raise ValueError("V3 action signals differ in length")
    except ValueError as error:
        return V3PreparedRollout(
            valid_for_credit=False,
            field_spans=(),
            content_attributions=(),
            content_scores=(),
            decision_diagnostics=None,
            decision_scores=(),
            current_scored_qas=0,
            retention_scored_qas=0,
            parse_error=str(error),
        )
    return V3PreparedRollout(
        valid_for_credit=True,
        field_spans=spans,
        content_attributions=combined,
        content_scores=tuple(row.local_score for row in combined),
        decision_diagnostics=diagnostics,
        decision_scores=tuple(row.decision_score for row in diagnostics.actions),
        current_scored_qas=current_count,
        retention_scored_qas=retention_count,
    )


def coalition_attribution_summary(
    completion: str,
    qa_group: Sequence[Mapping[str, Any]],
    per_qa: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Return JSON-safe action and QA coverage diagnostics for V3 audits."""
    actions = attribute_action_coalitions(completion, qa_group, per_qa)
    qa_clues = {
        int(qa.get("qa_index", -1)): set(qa_clue_ids(qa)) for qa in qa_group
    }
    covered_by_qa: dict[int, set[str]] = {index: set() for index in qa_clues}
    reward_by_qa: Counter[int] = Counter()
    for action in actions:
        for contribution in action.contributions:
            covered_by_qa[contribution.qa_index].update(
                contribution.contributed_clue_ids
            )
            if contribution.reward_contribution is not None:
                reward_by_qa[contribution.qa_index] += contribution.reward_contribution
    coverage = {
        str(index): len(covered_by_qa[index]) / max(1, len(clues))
        for index, clues in qa_clues.items()
    }
    return {
        "num_actions": len(actions),
        "actions_with_coalition_credit": sum(
            action.local_score is not None for action in actions
        ),
        "duplicate_actions": sum(action.is_duplicate for action in actions),
        "qa_clue_coverage": coverage,
        "qa_allocated_reward": {
            str(index): float(value) for index, value in sorted(reward_by_qa.items())
        },
        "actions": [asdict(action) for action in actions],
    }


def retention_causality_diagnostics(
    conversation_rewards: Optional[Sequence[float]],
    attributions: Sequence[Sequence[CoalitionActionAttribution]],
    *,
    variance_epsilon: float = 1e-8,
) -> RetentionCausalityDiagnostics:
    """Diagnose global retention spread versus provenance-local evidence.

    A varying conversation reward remains a valid group-level signal because
    every rollout starts from the same prefix bank. This diagnostic asks a
    narrower question: can that spread also be localized to current actions
    that retained and retrieved explicit retention clues? A warning does not
    invalidate the global reward; unrelated ADDs may causally alter top-k
    retrieval through interference. It only forbids fabricating action-local
    retention labels when no clue-linked mutation exists.
    """
    if variance_epsilon < 0:
        raise ValueError("variance_epsilon must be nonnegative")
    rollout_count = len(attributions)
    if conversation_rewards is not None and len(conversation_rewards) != rollout_count:
        raise ValueError("conversation rewards and attribution rollouts differ")
    rewards = [float(value) for value in (conversation_rewards or [])]
    reward_std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
    active = bool(conversation_rewards is not None and reward_std > variance_epsilon)
    actions = [action for rollout in attributions for action in rollout]
    attributed = [action for action in actions if action.contributions]
    local_scores = [
        float(action.local_score)
        for action in attributed if action.local_score is not None
    ]
    local_std = statistics.pstdev(local_scores) if len(local_scores) > 1 else 0.0
    warning = (
        "retention_variance_unlocalized_to_clue_actions"
        if active and not attributed else None
    )
    return RetentionCausalityDiagnostics(
        rollout_count=rollout_count,
        conversation_reward_std=reward_std,
        conversation_channel_active=active,
        actions=len(actions),
        actions_with_retention_evidence=len(attributed),
        retention_local_score_std=local_std,
        warning=warning,
    )


def normalized(values: Sequence[float], eps: float = 1e-6) -> list[float]:
    if not values:
        return []
    center = statistics.fmean(values)
    spread = statistics.pstdev(values) if len(values) > 1 else 0.0
    return [(value - center) / (spread + eps) for value in values]


def rollout_coalition_normalized_scores(
    scores: Sequence[Sequence[Optional[float]]],
    *,
    eps: float = 1e-6,
) -> list[list[float]]:
    """Normalize conserved coalition totals, then allocate them to actions.

    ``attribute_action_coalitions`` makes the scored action values in one
    rollout sum to its covered-QA return. Flattening those values across the
    group before normalization destroys that invariant when rollouts contain
    different action counts. This helper instead normalizes rollout totals and
    redistributes each normalized total in proportion to the nonnegative raw
    contributions. A zero-total scored coalition shares its (typically
    negative) normalized rollout value uniformly. Unscored actions stay zero
    and are still controlled by the caller's explicit masks.
    """
    if eps <= 0 or not math.isfinite(float(eps)):
        raise ValueError("eps must be finite and positive")
    totals: list[float] = []
    scored_indices: list[int] = []
    for rollout_index, row in enumerate(scores):
        values = [float(value) for value in row if value is not None]
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError(
                f"rollout {rollout_index} coalition scores must be finite and nonnegative"
            )
        totals.append(sum(values))
        if values:
            scored_indices.append(rollout_index)
    normalized_totals = [0.0] * len(scores)
    scored_normalized = normalized(
        [totals[index] for index in scored_indices], eps=eps
    )
    for rollout_index, value in zip(scored_indices, scored_normalized):
        normalized_totals[rollout_index] = value
    output: list[list[float]] = []
    for row, total, normalized_total in zip(scores, totals, normalized_totals):
        scored = [index for index, value in enumerate(row) if value is not None]
        values = [0.0] * len(row)
        if not scored:
            output.append(values)
            continue
        if total > eps:
            for index in scored:
                values[index] = normalized_total * float(row[index]) / total  # type: ignore[arg-type]
        else:
            share = normalized_total / len(scored)
            for index in scored:
                values[index] = share
        output.append(values)
    return output


def compose_hierarchical_advantages(
    session_advantages: Sequence[float],
    attributions: Sequence[Sequence[ActionAttribution]],
    conversation_rewards: Optional[Sequence[float]] = None,
    session_weight: float = 0.55,
    action_weight: float = 0.30,
    conversation_weight: float = 0.15,
    drop_zero_variance_components: bool = False,
) -> list[RolloutCredit]:
    """Mix independently normalized session, action, and retention returns."""
    if len(session_advantages) != len(attributions):
        raise ValueError("session advantages and rollout attributions differ in length")
    if conversation_rewards is not None and len(conversation_rewards) != len(attributions):
        raise ValueError("conversation rewards and rollout attributions differ in length")
    if min(session_weight, action_weight, conversation_weight) < 0:
        raise ValueError("credit weights must be nonnegative")
    total_weight = session_weight + action_weight + conversation_weight
    if not math.isclose(total_weight, 1.0, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"credit weights must sum to one, got {total_weight}")

    def component_has_variance(values: Sequence[float]) -> bool:
        return len(values) > 1 and statistics.pstdev(values) > 1e-8

    conversation_values = (
        [float(value) for value in conversation_rewards]
        if conversation_rewards is not None else []
    )
    has_conversation = conversation_rewards is not None and (
        not drop_zero_variance_components
        or component_has_variance(conversation_values)
    )
    conv_advantages = (
        normalized(conversation_values)
        if conversation_rewards is not None
        else [0.0] * len(attributions)
    )
    flat_local = [
        float(action.local_score)
        for rollout in attributions
        for action in rollout
        if action.local_score is not None
    ]
    has_action = bool(flat_local) and (
        not drop_zero_variance_components
        or component_has_variance(flat_local)
    )
    active_total = (
        session_weight
        + (action_weight if has_action else 0.0)
        + (conversation_weight if has_conversation else 0.0)
    )
    if active_total <= 0:
        raise ValueError("at least one active credit component must have positive weight")
    session_scale = session_weight / active_total
    action_scale = action_weight / active_total if has_action else 0.0
    conversation_scale = conversation_weight / active_total if has_conversation else 0.0
    normalized_local = iter(normalized(flat_local))
    local_by_rollout: list[list[float]] = []
    for rollout in attributions:
        values = []
        for action in rollout:
            values.append(next(normalized_local) if action.local_score is not None else 0.0)
        local_by_rollout.append(values)

    output: list[RolloutCredit] = []
    for index, (session_advantage, rollout_actions) in enumerate(zip(session_advantages, attributions)):
        syntax = session_scale * float(session_advantage) + conversation_scale * conv_advantages[index]
        action_advantages = tuple(
            syntax + action_scale * local_advantage
            for local_advantage in local_by_rollout[index]
        )
        output.append(
            RolloutCredit(
                syntax_advantage=syntax,
                action_advantages=action_advantages,
                local_scores=tuple(action.local_score for action in rollout_actions),
                conversation_advantage=conv_advantages[index],
            )
        )
    return output


def compose_v3_field_advantages(
    session_advantages: Sequence[float],
    content_scores: Sequence[Sequence[Optional[float]]],
    decision_scores: Sequence[Sequence[Optional[float]]],
    conversation_rewards: Optional[Sequence[float]] = None,
    *,
    session_weight: float = 0.50,
    content_weight: float = 0.20,
    conversation_weight: float = 0.15,
    decision_weight: float = 0.15,
    variance_epsilon: float = 1e-8,
    content_normalization: str = "flat_action",
) -> V3CreditComposition:
    """Compose independently normalized V3 channels without fake labels.

    Session and conversation are rollout-global signals. Content and decision
    are optional action-local signals: ``None`` means genuinely unscored and is
    preserved as a false projection mask, not converted to zero supervision.
    A channel with no measured variance is dropped and the remaining requested
    weights are renormalized. If every channel is inactive, the function
    returns all-zero credit rather than inventing a gradient.

    Token projection is intentionally separate. V3 callers must use
    :func:`group_mean_conserving_field_token_advantages`; centering each
    completion independently can erase single-action local credit.
    """
    rollout_count = len(session_advantages)
    if len(content_scores) != rollout_count or len(decision_scores) != rollout_count:
        raise ValueError("V3 channel rollout counts differ")
    if conversation_rewards is not None and len(conversation_rewards) != rollout_count:
        raise ValueError("conversation rewards and session advantages differ in length")
    action_counts = [len(row) for row in content_scores]
    if any(len(row) != count for row, count in zip(decision_scores, action_counts)):
        raise ValueError("content and decision action counts differ")

    requested = V3ChannelWeights(
        float(session_weight), float(content_weight),
        float(conversation_weight), float(decision_weight),
    )
    requested_values = tuple(asdict(requested).values())
    if any(value < 0 for value in requested_values):
        raise ValueError("V3 channel weights must be nonnegative")
    if not math.isclose(sum(requested_values), 1.0, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"V3 channel weights must sum to one, got {requested_values}")
    if variance_epsilon < 0:
        raise ValueError("variance_epsilon must be nonnegative")
    if content_normalization not in {"flat_action", "rollout_coalition"}:
        raise ValueError(
            "content_normalization must be flat_action or rollout_coalition"
        )

    def has_variance(values: Sequence[float]) -> bool:
        return (
            len(values) > 1
            and statistics.pstdev(float(value) for value in values) > variance_epsilon
        )

    session_values = [float(value) for value in session_advantages]
    conversation_values = (
        [float(value) for value in conversation_rewards]
        if conversation_rewards is not None else []
    )
    flat_content = [
        float(value) for row in content_scores for value in row if value is not None
    ]
    flat_decision = [
        float(value) for row in decision_scores for value in row if value is not None
    ]
    content_population = (
        [
            sum(float(value) for value in row if value is not None)
            for row in content_scores
            if any(value is not None for value in row)
        ]
        if content_normalization == "rollout_coalition"
        else flat_content
    )
    measured = {
        "session": has_variance(session_values),
        "content": has_variance(content_population),
        "conversation": has_variance(conversation_values),
        "decision": has_variance(flat_decision),
    }
    active = {
        name: enabled and getattr(requested, name) > 0.0
        for name, enabled in measured.items()
    }
    active_total = sum(
        getattr(requested, name) for name, enabled in active.items() if enabled
    )
    effective = V3ChannelWeights(**{
        name: (getattr(requested, name) / active_total if enabled and active_total else 0.0)
        for name, enabled in active.items()
    })

    session_norm = session_values if active["session"] else [0.0] * rollout_count
    conversation_norm = (
        normalized(conversation_values)
        if active["conversation"] else [0.0] * rollout_count
    )
    content_iter = iter(
        normalized(flat_content) if active["content"] and content_normalization == "flat_action"
        else []
    )
    decision_iter = iter(normalized(flat_decision) if active["decision"] else [])
    content_norm: list[list[float]] = []
    decision_norm: list[list[float]] = []
    coalition_content_norm = (
        rollout_coalition_normalized_scores(content_scores)
        if active["content"] and content_normalization == "rollout_coalition"
        else None
    )
    for rollout_index, (content_row, decision_row) in enumerate(
        zip(content_scores, decision_scores)
    ):
        content_norm.append(
            coalition_content_norm[rollout_index]
            if coalition_content_norm is not None
            else [
                next(content_iter) if value is not None and active["content"] else 0.0
                for value in content_row
            ]
        )
        decision_norm.append([
            next(decision_iter) if value is not None and active["decision"] else 0.0
            for value in decision_row
        ])

    output: list[V3RolloutCredit] = []
    for rollout_index, action_count in enumerate(action_counts):
        syntax = (
            effective.session * session_norm[rollout_index]
            + effective.conversation * conversation_norm[rollout_index]
        )
        output.append(V3RolloutCredit(
            syntax_advantage=syntax,
            decision_advantages=tuple(
                syntax + effective.decision * value
                for value in decision_norm[rollout_index]
            ),
            content_advantages=tuple(
                syntax + effective.content * value
                for value in content_norm[rollout_index]
            ),
            decision_masks=tuple(
                active["decision"] and value is not None
                for value in decision_scores[rollout_index]
            ),
            content_masks=tuple(
                active["content"] and value is not None
                for value in content_scores[rollout_index]
            ),
            conversation_advantage=conversation_norm[rollout_index],
        ))
        if len(output[-1].decision_advantages) != action_count:
            raise AssertionError("V3 decision action count changed during composition")
        if len(output[-1].content_advantages) != action_count:
            raise AssertionError("V3 content action count changed during composition")

    return V3CreditComposition(
        rollouts=tuple(output),
        active_channels=tuple(name for name, enabled in active.items() if enabled),
        requested_weights=requested,
        effective_weights=effective,
    )


def action_object_spans(completion: str) -> list[tuple[int, int]]:
    """Return character spans of top-level objects in the `actions` array."""
    match = re.search(r'["\']actions["\']\s*:', completion)
    if not match:
        return []
    array_start = completion.find("[", match.end())
    if array_start < 0:
        return []
    spans: list[tuple[int, int]] = []
    in_string = False
    escaped = False
    array_depth = 1
    object_depth = 0
    object_start: Optional[int] = None
    for index in range(array_start + 1, len(completion)):
        char = completion[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "[":
            array_depth += 1
        elif char == "]":
            array_depth -= 1
            if array_depth == 0:
                break
        elif char == "{":
            if object_depth == 0 and array_depth == 1:
                object_start = index
            object_depth += 1
        elif char == "}":
            object_depth -= 1
            if object_depth == 0 and object_start is not None:
                spans.append((object_start, index + 1))
                object_start = None
            if object_depth < 0:
                raise ValueError("unbalanced action object")
    if array_depth != 0 or object_depth != 0:
        raise ValueError("unbalanced actions array")
    return spans


def valid_for_action_span_credit(completion: str, expected_actions: int) -> bool:
    """Whether legacy V1/V2 action credit can be projected without salvage.

    The executor may safely salvage action objects from a malformed outer JSON
    array.  Such a completion must still receive the whole-completion validity
    penalty: projecting local credit through the permissive span parser would
    either crash or assign gradients to an ambiguous structure.
    """
    if isinstance(expected_actions, bool) or not isinstance(expected_actions, int):
        raise ValueError("expected_actions must be a nonnegative integer")
    if expected_actions < 0:
        raise ValueError("expected_actions must be a nonnegative integer")
    try:
        spans = action_object_spans(completion)
    except ValueError:
        return False
    return len(spans) == expected_actions


def token_advantages(
    tokenizer: Any,
    completion: str,
    syntax_advantage: float,
    action_advantages: Sequence[float],
    conserve_action_mean: bool = False,
) -> list[float]:
    """Project action character spans onto completion-token advantages."""
    spans = action_object_spans(completion)
    if len(spans) != len(action_advantages):
        raise ValueError(
            f"parsed {len(spans)} action spans but received {len(action_advantages)} advantages"
        )
    encoded = tokenizer(
        completion,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    offsets = encoded.get("offset_mapping")
    if offsets is None:
        raise RuntimeError("hierarchical credit requires a fast tokenizer with offset mappings")
    token_actions: list[Optional[int]] = [None] * len(offsets)
    for token_index, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        for action_index, (span_start, span_end) in enumerate(spans):
            if start < span_end and end > span_start:
                token_actions[token_index] = action_index
                break
    projected = [float(value) for value in action_advantages]
    if conserve_action_mean and projected:
        counts = [token_actions.count(index) for index in range(len(projected))]
        if any(count <= 0 for count in counts):
            raise RuntimeError("an action span received no completion tokens")
        residuals = [value - float(syntax_advantage) for value in projected]
        total = sum(counts)
        weighted_residual = sum(
            count * residual for count, residual in zip(counts, residuals)
        ) / total
        projected = [
            float(syntax_advantage) + residual - weighted_residual
            for residual in residuals
        ]
    output = [float(syntax_advantage)] * len(offsets)
    for token_index, action_index in enumerate(token_actions):
        if action_index is not None:
            output[token_index] = projected[action_index]
    return output
