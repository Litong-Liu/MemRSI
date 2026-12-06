from __future__ import annotations

import json

import pytest
import torch

from sft_field_objective import (
    DecisionFieldTokenGroups,
    decision_field_token_groups_from_offsets,
    field_normalized_batch_sft_loss,
    field_normalized_sft_loss,
)


def _action(operation, targets, memory):
    return {
        "operation": operation,
        "target_memory_indices": targets,
        "memory": memory,
    }


def test_strict_field_mapping_keeps_one_group_per_action() -> None:
    memory = {"text": "payload", "metadata": {}, "images": []}
    completion = json.dumps({"actions": [
        _action("UPDATE", [3], memory),
        _action("ADD", [], memory),
    ]}, separators=(",", ":"))
    offsets = [(index, index + 1) for index in range(len(completion))]
    groups = decision_field_token_groups_from_offsets(completion, offsets)
    assert len(groups.operation) == len(groups.target) == 2
    assert "UPDATE" in "".join(completion[index] for index in groups.operation[0])
    assert "3" in "".join(completion[index] for index in groups.target[0])
    assert "[]" == "".join(completion[index] for index in groups.target[1])


def test_fixed_auxiliary_mass_is_not_diluted_by_payload_length() -> None:
    # Decision CE is 3, payload CE is 1.  Adding payload tokens moves only the
    # base channel; the 25% decision channel remains exactly 3.
    short = torch.tensor([3.0, 3.0, 1.0, 1.0], requires_grad=True)
    long = torch.tensor([3.0, 3.0] + [1.0] * 100, requires_grad=True)
    short_groups = DecisionFieldTokenGroups(((0,),), ((1,),))
    long_groups = DecisionFieldTokenGroups(((0,),), ((1,),))
    short_result = field_normalized_sft_loss(
        short, torch.ones_like(short, dtype=torch.bool), short_groups
    )
    long_result = field_normalized_sft_loss(
        long, torch.ones_like(long, dtype=torch.bool), long_groups
    )
    assert short_result.decision_loss.item() == pytest.approx(3.0)
    assert long_result.decision_loss.item() == pytest.approx(3.0)
    assert long_result.loss.item() > 1.49  # does not collapse to payload CE ~=1


def test_action_count_does_not_change_equal_action_channel_mean() -> None:
    one = torch.tensor([2.0, 4.0, 1.0])
    two = torch.tensor([2.0, 4.0, 2.0, 4.0, 1.0])
    one_result = field_normalized_sft_loss(
        one,
        torch.ones_like(one, dtype=torch.bool),
        DecisionFieldTokenGroups(((0,),), ((1,),)),
    )
    two_result = field_normalized_sft_loss(
        two,
        torch.ones_like(two, dtype=torch.bool),
        DecisionFieldTokenGroups(((0,), (2,)), ((1,), (3,))),
    )
    assert one_result.decision_loss.item() == pytest.approx(3.2)
    assert two_result.decision_loss.item() == pytest.approx(3.2)


def test_target_share_and_gradients_are_explicit() -> None:
    values = torch.tensor([2.0, 6.0, 1.0], requires_grad=True)
    result = field_normalized_sft_loss(
        values,
        torch.ones_like(values, dtype=torch.bool),
        DecisionFieldTokenGroups(((0,),), ((1,),)),
        decision_aux_fraction=0.4,
        target_share=0.75,
    )
    assert result.operation_loss.item() == pytest.approx(2.0)
    assert result.target_loss.item() == pytest.approx(6.0)
    assert result.decision_loss.item() == pytest.approx(5.0)
    result.loss.backward()
    assert values.grad is not None
    assert values.grad[1] > values.grad[0] > values.grad[2]


def test_invalid_shapes_or_empty_groups_fail_closed() -> None:
    values = torch.ones(3)
    valid = torch.ones(3, dtype=torch.bool)
    with pytest.raises(ValueError, match="no operation/target"):
        field_normalized_sft_loss(
            values, valid, DecisionFieldTokenGroups((), ())
        )
    with pytest.raises(ValueError, match="out of range"):
        field_normalized_sft_loss(
            values, valid, DecisionFieldTokenGroups(((5,),), ((1,),))
        )


def test_batch_objective_equalizes_rows_and_actions_but_keeps_global_base() -> None:
    values = torch.tensor([
        [4.0, 2.0, 1.0, 1.0],
        [8.0, 6.0, 3.0, 0.0],
    ], requires_grad=True)
    valid = torch.tensor([
        [True, True, True, True],
        [True, True, True, False],
    ])
    operation_ids = torch.tensor([
        [0, -1, -1, -1],
        [0, 1, -1, -1],
    ])
    target_ids = torch.tensor([
        [-1, 0, -1, -1],
        [-1, -1, 0, -1],
    ])
    result = field_normalized_batch_sft_loss(
        values, valid, operation_ids, target_ids,
        decision_aux_fraction=0.25, target_share=0.60,
    )
    # Global token base: (4+2+1+1+8+6+3)/7.
    assert result.base_loss.item() == pytest.approx(25 / 7)
    # Operation rows: row0=4, row1=(8+6)/2=7 -> 5.5.
    assert result.operation_loss.item() == pytest.approx(5.5)
    # Target rows: row0=2, row1=3 -> 2.5.
    assert result.target_loss.item() == pytest.approx(2.5)
    assert result.decision_loss.item() == pytest.approx(3.7)
    result.loss.backward()
    assert values.grad is not None
