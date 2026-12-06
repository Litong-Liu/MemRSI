#!/usr/bin/env python3
"""Field-normalized auxiliary objective for memory-manager SFT.

The deployed replay arms weight decision tokens by global operation-token
frequency.  That conflates dataset frequency with per-row decision difficulty
and lets long payloads dilute operation/target supervision.  This module keeps
the normal token-mean CE as a base channel, then allocates a fixed auxiliary
fraction to per-action operation and target fields.  Each action is normalized
before actions are averaged, so MIXED rows do not receive more total mass just
because they contain more actions.

The pure loss helpers are wired into the Qwen3.5 SFT trainer only behind the
explicit ``--field-normalized-objective`` flag. The default and historical
operation-weighted paths are unchanged; no running job is modified implicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from hierarchical_credit import action_field_spans


@dataclass(frozen=True)
class DecisionFieldTokenGroups:
    operation: tuple[tuple[int, ...], ...]
    target: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class FieldNormalizedLoss:
    loss: torch.Tensor
    base_loss: torch.Tensor
    decision_loss: torch.Tensor
    operation_loss: torch.Tensor | None
    target_loss: torch.Tensor | None
    decision_aux_fraction: float
    target_share: float


def _overlapping_tokens(
    offsets: Sequence[Sequence[int]], span: tuple[int, int]
) -> tuple[int, ...]:
    start_span, end_span = span
    return tuple(
        index
        for index, pair in enumerate(offsets)
        if int(pair[1]) > int(pair[0])
        and int(pair[0]) < end_span
        and int(pair[1]) > start_span
    )


def decision_field_token_groups_from_offsets(
    completion: str,
    offsets: Sequence[Sequence[int]],
) -> DecisionFieldTokenGroups:
    """Map each strict action's operation and target values to token indices."""
    spans = action_field_spans(completion)
    operation: list[tuple[int, ...]] = []
    target: list[tuple[int, ...]] = []
    for action_index, action in enumerate(spans):
        op_tokens = _overlapping_tokens(offsets, action.operation_value_span)
        target_tokens = _overlapping_tokens(
            offsets, action.target_memory_indices_value_span
        )
        if not op_tokens:
            raise RuntimeError(
                f"action {action_index} operation value received no tokens"
            )
        if not target_tokens:
            raise RuntimeError(
                f"action {action_index} target value received no tokens"
            )
        operation.append(op_tokens)
        target.append(target_tokens)
    return DecisionFieldTokenGroups(tuple(operation), tuple(target))


def _group_channel_mean(
    per_token_loss: torch.Tensor,
    valid_mask: torch.Tensor,
    groups: Sequence[Sequence[int]],
) -> torch.Tensor | None:
    means: list[torch.Tensor] = []
    length = int(per_token_loss.numel())
    for group_index, group in enumerate(groups):
        indices = [int(index) for index in group]
        if not indices or any(index < 0 or index >= length for index in indices):
            raise ValueError(f"decision token group {group_index} is empty or out of range")
        selected = torch.tensor(indices, device=per_token_loss.device, dtype=torch.long)
        active = valid_mask.index_select(0, selected)
        if not bool(active.any()):
            raise ValueError(f"decision token group {group_index} has no valid labels")
        means.append(per_token_loss.index_select(0, selected)[active].mean())
    return torch.stack(means).mean() if means else None


def field_normalized_sft_loss(
    per_token_loss: torch.Tensor,
    valid_mask: torch.Tensor,
    groups: DecisionFieldTokenGroups,
    *,
    decision_aux_fraction: float = 0.25,
    target_share: float = 0.60,
) -> FieldNormalizedLoss:
    """Mix base token CE with fixed-mass per-action decision channels.

    ``per_token_loss`` and ``valid_mask`` are one-dimensional and already
    aligned after the causal shift.  Group indices must use that same indexing.
    If only one decision channel exists, it receives the full auxiliary mass.
    If neither exists, the function fails closed instead of silently claiming
    a field-normalized objective.
    """
    if per_token_loss.ndim != 1 or valid_mask.ndim != 1:
        raise ValueError("per_token_loss and valid_mask must be one-dimensional")
    if per_token_loss.shape != valid_mask.shape:
        raise ValueError("per_token_loss and valid_mask shapes differ")
    if valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be boolean")
    if not bool(valid_mask.any()):
        raise ValueError("no valid labels")
    if not 0.0 <= decision_aux_fraction <= 1.0:
        raise ValueError("decision_aux_fraction must be in [0, 1]")
    if not 0.0 <= target_share <= 1.0:
        raise ValueError("target_share must be in [0, 1]")

    base = per_token_loss[valid_mask].mean()
    operation = _group_channel_mean(
        per_token_loss, valid_mask, groups.operation
    )
    target = _group_channel_mean(per_token_loss, valid_mask, groups.target)
    if operation is None and target is None:
        raise ValueError("strict completion has no operation/target token groups")
    if operation is None:
        decision = target
    elif target is None:
        decision = operation
    else:
        decision = (1.0 - target_share) * operation + target_share * target
    assert decision is not None
    loss = (1.0 - decision_aux_fraction) * base + decision_aux_fraction * decision
    return FieldNormalizedLoss(
        loss=loss,
        base_loss=base,
        decision_loss=decision,
        operation_loss=operation,
        target_loss=target,
        decision_aux_fraction=float(decision_aux_fraction),
        target_share=float(target_share),
    )


def _batch_group_channel_mean(
    per_token_loss: torch.Tensor,
    valid_mask: torch.Tensor,
    group_ids: torch.Tensor,
) -> torch.Tensor | None:
    row_means: list[torch.Tensor] = []
    for row_index in range(per_token_loss.shape[0]):
        row_groups = group_ids[row_index]
        action_means: list[torch.Tensor] = []
        for group_id in sorted(set(int(value) for value in row_groups.tolist() if value >= 0)):
            selected = row_groups.eq(group_id) & valid_mask[row_index]
            if not bool(selected.any()):
                raise ValueError(
                    f"decision group {group_id} in row {row_index} has no valid labels"
                )
            action_means.append(per_token_loss[row_index][selected].mean())
        if action_means:
            row_means.append(torch.stack(action_means).mean())
    return torch.stack(row_means).mean() if row_means else None


def field_normalized_batch_sft_loss(
    per_token_loss: torch.Tensor,
    valid_mask: torch.Tensor,
    operation_group_ids: torch.Tensor,
    target_group_ids: torch.Tensor,
    *,
    decision_aux_fraction: float = 0.25,
    target_share: float = 0.60,
) -> FieldNormalizedLoss:
    """Batch form used by the trainer after causal-label shifting.

    Base CE is the ordinary mean over all valid completion tokens. Decision CE
    first averages tokens within each action, actions within each row, and then
    rows within the batch. Thus a long payload or a MIXED row with more actions
    cannot acquire extra auxiliary mass.
    """
    tensors = (valid_mask, operation_group_ids, target_group_ids)
    if per_token_loss.ndim != 2 or any(value.ndim != 2 for value in tensors):
        raise ValueError("batched field objective expects two-dimensional tensors")
    if any(value.shape != per_token_loss.shape for value in tensors):
        raise ValueError("batched field objective tensor shapes differ")
    if valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be boolean")
    if not bool(valid_mask.any()):
        raise ValueError("no valid labels")
    if not 0.0 <= decision_aux_fraction <= 1.0:
        raise ValueError("decision_aux_fraction must be in [0, 1]")
    if not 0.0 <= target_share <= 1.0:
        raise ValueError("target_share must be in [0, 1]")

    base = per_token_loss[valid_mask].mean()
    operation = _batch_group_channel_mean(
        per_token_loss, valid_mask, operation_group_ids
    )
    target = _batch_group_channel_mean(
        per_token_loss, valid_mask, target_group_ids
    )
    if operation is None and target is None:
        raise ValueError("strict batch has no operation/target token groups")
    if operation is None:
        decision = target
    elif target is None:
        decision = operation
    else:
        decision = (1.0 - target_share) * operation + target_share * target
    assert decision is not None
    loss = (1.0 - decision_aux_fraction) * base + decision_aux_fraction * decision
    return FieldNormalizedLoss(
        loss=loss,
        base_loss=base,
        decision_loss=decision,
        operation_loss=operation,
        target_loss=target,
        decision_aux_fraction=float(decision_aux_fraction),
        target_share=float(target_share),
    )
