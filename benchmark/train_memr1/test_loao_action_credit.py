import random
from types import SimpleNamespace

import pytest

from loao_action_credit import (
    apply_state_transition_trunk_branch_credit,
    compare_action_routing_to_baseline,
    group_center_loao_scores,
    per_qa_sign_coherence,
    project_action_mass_to_tokens,
    route_adaptive_final_state_anchored_loao,
    route_final_state_anchored_loao,
    route_group_centered_fallback,
)


def _span(start: int, end: int):
    return SimpleNamespace(action_span=(start, end))


def test_group_centering_is_bounded_and_zero_mean():
    result = group_center_loao_scores(
        [[1.0, None, -2.0], [4.0, 0.5]],
        [["ADD", "ADD", "DELETE"], ["UPDATE", "NOOP"]],
        min_scored_actions=4,
        min_scored_fraction=0.5,
        advantage_clip=2.0,
    )
    assert result.active
    values = [
        value
        for rollout in result.action_advantages
        for value in rollout
        if value is not None
    ]
    assert sum(values) == pytest.approx(0.0, abs=1e-8)
    assert max(abs(value) for value in values) <= 2.0 + 1e-8
    assert result.action_advantages[0][1] is None


def test_single_action_completion_keeps_group_relative_signal():
    result = group_center_loao_scores(
        [[0.1], [0.2], [0.3], [0.4]],
        [["ADD"], ["ADD"], ["UPDATE"], ["DELETE"]],
        min_scored_actions=4,
        min_scored_fraction=1.0,
    )
    assert result.active
    assert all(rollout[0] != 0.0 for rollout in result.action_advantages)


@pytest.mark.parametrize(
    "scores,reason",
    [
        ([[1.0], [None]], "insufficient_scored_actions"),
        ([[1.0, None, None], [2.0, None, None]], "insufficient_scored_fraction"),
        ([[1.0, 1.0], [1.0, 1.0]], "zero_variance"),
    ],
)
def test_gates_fail_closed(scores, reason):
    ops = [["ADD"] * len(row) for row in scores]
    result = group_center_loao_scores(
        scores,
        ops,
        min_scored_actions=2,
        min_scored_fraction=0.5,
    )
    assert not result.active
    assert result.gate_reason == reason
    assert all(
        value in (None, 0.0)
        for rollout in result.action_advantages
        for value in rollout
    )


def test_action_token_projection_conserves_mass_and_ignores_unscored():
    projection = project_action_mass_to_tokens(
        offsets_by_completion=[[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]],
        field_spans_by_completion=[[_span(0, 2), _span(2, 5)]],
        action_advantages=[[2.0, None]],
    )
    assert projection.token_advantages[0] == pytest.approx((1.0, 1.0, 0.0, 0.0, 0.0))
    assert projection.scored_actions == 1
    assert projection.scored_tokens == 2
    assert projection.token_mass_residual_max < 1e-12


def test_short_and_long_actions_receive_equal_total_mass():
    projection = project_action_mass_to_tokens(
        offsets_by_completion=[[(i, i + 1) for i in range(10)]],
        field_spans_by_completion=[[_span(0, 1), _span(1, 10)]],
        action_advantages=[[1.5, -1.5]],
    )
    values = projection.token_advantages[0]
    assert sum(values[:1]) == pytest.approx(1.5)
    assert sum(values[1:]) == pytest.approx(-1.5)


def test_nonfinite_score_rejected():
    with pytest.raises(ValueError, match="finite"):
        group_center_loao_scores(
            [[float("nan")]], [["ADD"]], min_scored_actions=1,
            min_scored_fraction=0.0,
        )


def test_group_fallback_preserves_local_and_routes_every_missing_action():
    result = route_group_centered_fallback(
        local_action_advantages=[[2.0, None], [None], [-1.0, None]],
        pair_rollout_indices=[0, 0, 1],
        rollout_group_advantages=[0.5, -0.5],
        local_credit_active=True,
    )
    assert result.action_advantages == (
        (2.0, 0.5),
        (0.5,),
        (-1.0, -0.5),
    )
    assert result.local_observed_action_count == 2
    assert result.local_routed_action_count == 2
    assert result.fallback_action_count == 3
    assert result.routed_action_count == result.total_action_count == 5
    assert result.fallback_action_fraction == pytest.approx(0.6)
    assert result.fallback_abs_advantage_mass == pytest.approx(1.5)


def test_inactive_local_pool_falls_back_for_all_strict_actions():
    result = route_group_centered_fallback(
        local_action_advantages=[[0.0, None], [0.0]],
        pair_rollout_indices=[0, 1],
        rollout_group_advantages=[1.25, -0.75],
        local_credit_active=False,
    )
    assert result.action_advantages == ((1.25, 1.25), (-0.75,))
    assert result.local_observed_action_count == 2
    assert result.local_routed_action_count == 0
    assert result.fallback_action_count == result.routed_action_count == 3


def test_final_state_routing_conserves_positive_and_negative_trajectory_mass():
    result = route_final_state_anchored_loao(
        marginal_scores=[
            [1.0, 2.0, 3.0, 4.0],
            [4.0, 3.0, 2.0, 1.0],
            [None],
        ],
        pair_rollout_indices=[0, 1, 2],
        rollout_group_advantages=[2.0, -1.0, 0.5],
    )
    assert sum(value for value in result.action_advantages[0] if value is not None) \
        == pytest.approx(2.0)
    assert sum(value for value in result.action_advantages[1] if value is not None) \
        == pytest.approx(-1.0)
    assert result.action_advantages[2] == (None,)
    assert all(value >= 0.0 for value in result.action_advantages[0])
    assert all(value <= 0.0 for value in result.action_advantages[1])
    assert result.directional_trajectory_count == 2
    assert result.active_trajectory_count == 2
    assert result.inactive_trajectory_count == 1
    assert result.conservation_residual_max < 1e-12


def test_final_state_routing_uses_uniform_small_and_tied_fallbacks():
    result = route_final_state_anchored_loao(
        marginal_scores=[[1.0, 2.0, 3.0], [7.0, 7.0, 7.0, 7.0]],
        pair_rollout_indices=[0, 1],
        rollout_group_advantages=[0.6, -0.8],
    )
    assert result.action_advantages[0] == pytest.approx((0.2, 0.2, 0.2))
    assert result.action_advantages[1] == pytest.approx((-0.2,) * 4)
    assert result.uniform_small_set_trajectory_count == 1
    assert result.uniform_tie_trajectory_count == 1
    assert result.routed_action_count == result.scored_action_count == 7
    assert result.active


def test_final_state_routing_masks_unscored_and_handles_zero_advantage():
    result = route_final_state_anchored_loao(
        marginal_scores=[[1.0, None, 3.0, 4.0]],
        pair_rollout_indices=[0],
        rollout_group_advantages=[0.0],
    )
    assert result.action_advantages == ((0.0, None, 0.0, 0.0),)
    assert result.zero_advantage_trajectory_count == 1
    assert result.routed_abs_advantage_mass == 0.0
    assert not result.active


def test_adaptive_boundaries_conserve_one_trajectory_mass_across_segments():
    result = route_adaptive_final_state_anchored_loao(
        marginal_scores=[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]],
        operations_by_pair=[[
            "ADD", "UPDATE", "ADD", "ADD", "DELETE", "ADD", "ADD", "ADD",
        ]],
        pair_rollout_indices=[0],
        rollout_group_advantages=[3.0],
    )
    values = result.action_advantages[0]
    assert sum(values) == pytest.approx(3.0)
    assert sum(values[:2]) == pytest.approx(1.0)
    assert sum(values[2:5]) == pytest.approx(1.0)
    assert sum(values[5:]) == pytest.approx(1.0)
    assert result.adaptive_temporal_boundaries
    assert result.routing_unit_scope == "adaptive_segment"
    assert result.logical_segment_count == result.active_segment_count == 3
    assert result.state_modifying_boundary_count == 2
    assert result.multi_segment_trajectory_count == 1
    assert result.conservation_residual_max < 1e-12
    assert result.segment_conservation_residual_max < 1e-12


def test_density_aware_adaptive_boundaries_partition_by_scored_action_count():
    result = route_adaptive_final_state_anchored_loao(
        marginal_scores=[[1.0, 2.0, 3.0, None, 5.0, 6.0, 7.0, 8.0, 9.0]],
        operations_by_pair=[[
            "ADD", "UPDATE", "ADD", "ADD", "DELETE", "ADD", "ADD", "ADD", "ADD",
        ]],
        pair_rollout_indices=[0],
        rollout_group_advantages=[3.5],
        segment_mass_allocation="scored_action_count",
    )
    values = result.action_advantages[0]
    assert sum(value for value in values if value is not None) == pytest.approx(3.5)
    assert sum(value for value in values[:2] if value is not None) == pytest.approx(0.875)
    assert sum(value for value in values[2:5] if value is not None) == pytest.approx(0.875)
    assert sum(value for value in values[5:] if value is not None) == pytest.approx(1.75)
    assert values[3] is None
    assert result.segment_mass_allocation == "scored_action_count"
    assert result.active_segment_scored_action_counts == (2, 2, 4)
    assert result.active_segment_mass_fractions == pytest.approx((0.25, 0.25, 0.5))
    assert result.conservation_residual_max < 1e-12


def test_density_aware_single_active_segment_is_exactly_round06():
    kwargs = {
        "marginal_scores": [[1.0, None, 3.0, 4.0]],
        "operations_by_pair": [["ADD", "ADD", "ADD", "ADD"]],
        "pair_rollout_indices": [0],
        "rollout_group_advantages": [-0.75],
    }
    round06 = route_adaptive_final_state_anchored_loao(**kwargs)
    density = route_adaptive_final_state_anchored_loao(
        **kwargs, segment_mass_allocation="scored_action_count"
    )
    assert density.action_advantages == round06.action_advantages
    assert density.conservation_residual_max == round06.conservation_residual_max


def test_confidence_shrinkage_reduces_directional_dispersion_and_conserves_mass():
    result = route_adaptive_final_state_anchored_loao(
        marginal_scores=[[1.0, 2.0, 3.0, 4.0]],
        operations_by_pair=[["ADD", "ADD", "ADD", "ADD"]],
        pair_rollout_indices=[0],
        rollout_group_advantages=[2.0],
        confidence_shrinkage_constant=4.0,
    )
    assert result.action_advantages[0] == pytest.approx((0.25, 0.25, 0.5, 1.0))
    assert sum(result.action_advantages[0]) == pytest.approx(2.0)
    assert result.segment_mass_allocation == "equal_active_segments"
    assert result.confidence_shrinkage_active
    assert result.confidence_shrinkage_constant == 4.0
    assert result.confidence_shrinkage_segment_count == 1
    assert result.confidence_shrinkage_effective_segment_count == 1
    assert result.confidence_shrinkage_trajectory_count == 1
    assert result.active_segment_confidence_factors == pytest.approx((0.5,))
    assert (
        result.active_segment_post_shrinkage_dispersion[0]
        == pytest.approx(result.active_segment_pre_shrinkage_dispersion[0] * 0.5)
    )
    assert result.conservation_residual_max < 1e-12
    assert result.segment_conservation_residual_max < 1e-12


def test_confidence_shrinkage_uses_equal_mass_across_adaptive_segments():
    result = route_adaptive_final_state_anchored_loao(
        marginal_scores=[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]],
        operations_by_pair=[[
            "ADD", "ADD", "ADD", "UPDATE", "ADD", "ADD", "ADD", "ADD",
        ]],
        pair_rollout_indices=[0],
        rollout_group_advantages=[-2.0],
        confidence_shrinkage_constant=4.0,
    )
    values = result.action_advantages[0]
    assert sum(values[:4]) == pytest.approx(-1.0)
    assert sum(values[4:]) == pytest.approx(-1.0)
    assert sum(values) == pytest.approx(-2.0)
    assert result.active_segment_mass_fractions == pytest.approx((0.5, 0.5))
    assert result.active_segment_confidence_factors == pytest.approx((0.5, 0.5))
    assert result.confidence_shrinkage_segment_count == 2
    assert result.confidence_shrinkage_effective_segment_count == 2


@pytest.mark.parametrize("constant", [0.0, -1.0, float("nan"), float("inf")])
def test_confidence_shrinkage_rejects_invalid_constant(constant):
    with pytest.raises(ValueError, match="confidence_shrinkage_constant"):
        route_adaptive_final_state_anchored_loao(
            marginal_scores=[[1.0]],
            operations_by_pair=[["ADD"]],
            pair_rollout_indices=[0],
            rollout_group_advantages=[1.0],
            confidence_shrinkage_constant=constant,
        )


def test_support_confined_variance_control_changes_only_directional_support():
    result = route_adaptive_final_state_anchored_loao(
        marginal_scores=[[1.0, 2.0, 3.0, 4.0]],
        operations_by_pair=[["ADD", "ADD", "ADD", "ADD"]],
        pair_rollout_indices=[0],
        rollout_group_advantages=[2.0],
        support_confined_variance_control=True,
    )
    assert result.action_advantages[0] == pytest.approx(
        (0.0, 0.0, 2.0 / 3.0, 4.0 / 3.0)
    )
    assert sum(result.action_advantages[0]) == pytest.approx(2.0)
    assert result.support_confined_variance_control_active
    assert result.support_confined_evaluated_segment_count == 1
    assert result.support_confined_eligible_segment_count == 1
    assert result.support_confined_effective_segment_count == 1
    assert result.support_confined_effective_trajectory_count == 1
    assert result.active_segment_directional_support_sizes == (2,)
    assert result.active_segment_support_dispersions == pytest.approx((0.5,))
    assert result.active_segment_support_mixing_coefficients == pytest.approx(
        (2.0 / 3.0,)
    )
    assert result.active_segment_support_routing_modes == (
        "support_confined_variance_control",
    )
    assert (
        result.active_segment_post_support_weight_dispersions[0]
        < result.active_segment_pre_support_weight_dispersions[0]
    )
    assert result.support_confined_zero_mask_residual_max == 0.0


def test_support_confined_variance_control_preserves_negative_mass_and_mask():
    result = route_adaptive_final_state_anchored_loao(
        marginal_scores=[[1.0, 2.0, 3.0, 4.0]],
        operations_by_pair=[["ADD", "ADD", "ADD", "ADD"]],
        pair_rollout_indices=[0],
        rollout_group_advantages=[-2.0],
        support_confined_variance_control=True,
    )
    assert result.action_advantages[0] == pytest.approx(
        (-4.0 / 3.0, -2.0 / 3.0, 0.0, 0.0)
    )
    assert sum(result.action_advantages[0]) == pytest.approx(-2.0)
    assert all(value <= 0.0 for value in result.action_advantages[0])
    assert result.support_confined_zero_mask_residual_max == 0.0


def test_support_confined_variance_control_retains_round06_edge_paths():
    small_kwargs = {
        "marginal_scores": [[1.0, None, 3.0]],
        "operations_by_pair": [["ADD", "ADD", "ADD"]],
        "pair_rollout_indices": [0],
        "rollout_group_advantages": [0.6],
    }
    small_round06 = route_adaptive_final_state_anchored_loao(**small_kwargs)
    small_support = route_adaptive_final_state_anchored_loao(
        **small_kwargs, support_confined_variance_control=True
    )
    assert small_support.action_advantages == small_round06.action_advantages
    assert small_support.action_advantages == ((0.3, None, 0.3),)
    assert small_support.support_confined_effective_segment_count == 0
    assert small_support.active_segment_support_routing_modes == (
        "round06_small_set",
    )

    singleton_kwargs = {
        "marginal_scores": [[0.0, 0.0, 0.0, 10.0]],
        "operations_by_pair": [["ADD", "ADD", "ADD", "ADD"]],
        "pair_rollout_indices": [0],
        "rollout_group_advantages": [1.0],
    }
    singleton_round06 = route_adaptive_final_state_anchored_loao(
        **singleton_kwargs
    )
    singleton_support = route_adaptive_final_state_anchored_loao(
        **singleton_kwargs, support_confined_variance_control=True
    )
    assert singleton_support.action_advantages == singleton_round06.action_advantages
    assert singleton_support.action_advantages == ((0.0, 0.0, 0.0, 1.0),)
    assert singleton_support.active_segment_directional_support_sizes == (1,)
    assert singleton_support.active_segment_support_routing_modes == (
        "round06_single_support",
    )


def test_support_confined_and_round08_shrinkage_are_mutually_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        route_adaptive_final_state_anchored_loao(
            marginal_scores=[[1.0, 2.0, 3.0, 4.0]],
            operations_by_pair=[["ADD", "ADD", "ADD", "ADD"]],
            pair_rollout_indices=[0],
            rollout_group_advantages=[1.0],
            confidence_shrinkage_constant=4.0,
            support_confined_variance_control=True,
        )


@pytest.mark.parametrize(
    "deltas,expected",
    [
        ([0.1], 1.0),
        ([0.0], 0.0),
        ([0.1, -0.1], 0.0),
        ([0.1, 0.1], 1.0),
        ([0.2, -0.1], 1.0 / 3.0),
    ],
)
def test_per_qa_sign_coherence_exact_cases(deltas, expected):
    assert per_qa_sign_coherence(deltas) == pytest.approx(expected)


def test_per_qa_sign_coherence_reweights_only_round09_directional_component():
    kwargs = {
        "marginal_scores": [[1.0, 2.0, 3.0, 4.0]],
        "operations_by_pair": [["ADD", "ADD", "ADD", "ADD"]],
        "pair_rollout_indices": [0],
        "rollout_group_advantages": [2.0],
        "support_confined_variance_control": True,
    }
    round09 = route_adaptive_final_state_anchored_loao(**kwargs)
    result = route_adaptive_final_state_anchored_loao(
        **kwargs,
        per_qa_deltas_by_pair=[[
            (1.0,), (1.0,), (1.0,), (1.0, -0.5),
        ]],
        qa_sign_coherence_credit=True,
    )
    assert round09.action_advantages[0] == pytest.approx(
        (0.0, 0.0, 2.0 / 3.0, 4.0 / 3.0)
    )
    assert result.action_advantages[0] == pytest.approx((0.0, 0.0, 1.0, 1.0))
    assert sum(result.action_advantages[0]) == pytest.approx(2.0)
    assert result.qa_sign_coherence_active
    assert result.qa_sign_coherence_stop_gradient_metadata
    assert result.qa_sign_coherence_evaluated_segment_count == 1
    assert result.qa_sign_coherence_eligible_segment_count == 1
    assert result.qa_sign_coherence_effective_segment_count == 1
    assert result.qa_sign_coherence_effective_trajectory_count == 1
    assert result.qa_sign_coherence_non_unity_action_count == 1
    assert result.qa_sign_coherence_non_unity_segment_count == 1
    assert result.active_segment_qa_sign_coherences[0] == pytest.approx(
        (1.0, 1.0, 1.0, 1.0 / 3.0)
    )
    assert result.active_segment_pre_coherence_directional_distributions[0] \
        == pytest.approx((0.25, 0.75))
    assert result.active_segment_post_coherence_directional_distributions[0] \
        == pytest.approx((0.5, 0.5))
    assert result.qa_sign_coherence_zero_mask_residual_max == 0.0


def test_per_qa_sign_coherence_zero_weight_falls_back_exact_round09():
    kwargs = {
        "marginal_scores": [[1.0, 2.0, 3.0, 4.0]],
        "operations_by_pair": [["ADD", "ADD", "ADD", "ADD"]],
        "pair_rollout_indices": [0],
        "rollout_group_advantages": [-2.0],
        "support_confined_variance_control": True,
    }
    round09 = route_adaptive_final_state_anchored_loao(**kwargs)
    result = route_adaptive_final_state_anchored_loao(
        **kwargs,
        per_qa_deltas_by_pair=[[
            (1.0, -1.0), (2.0, -2.0), (1.0,), (1.0,),
        ]],
        qa_sign_coherence_credit=True,
    )
    assert result.action_advantages == round09.action_advantages
    assert result.qa_sign_coherence_weighted_zero_fallback_segment_count == 1
    assert result.qa_sign_coherence_effective_segment_count == 0
    assert result.active_segment_qa_sign_coherence_routing_modes == (
        "round09_zero_weighted_directional_fallback",
    )


def test_per_qa_sign_coherence_retains_round09_edge_paths_exactly():
    for scores, advantage in (
        ([1.0, None, 3.0], 0.6),
        ([7.0, 7.0, 7.0, 7.0], -0.8),
        ([1.0, 2.0, 3.0, 4.0], 0.0),
        ([0.0, 0.0, 0.0, 10.0], 1.0),
    ):
        kwargs = {
            "marginal_scores": [scores],
            "operations_by_pair": [["ADD"] * len(scores)],
            "pair_rollout_indices": [0],
            "rollout_group_advantages": [advantage],
            "support_confined_variance_control": True,
        }
        metadata = [[None if score is None else (1.0, -0.5) for score in scores]]
        round09 = route_adaptive_final_state_anchored_loao(**kwargs)
        result = route_adaptive_final_state_anchored_loao(
            **kwargs,
            per_qa_deltas_by_pair=metadata,
            qa_sign_coherence_credit=True,
        )
        assert result.action_advantages == round09.action_advantages
        assert result.qa_sign_coherence_effective_segment_count == 0


@pytest.mark.parametrize(
    "metadata,match",
    [
        ([[None, (1.0,), (1.0,), (1.0,)]], "missing"),
        ([[(1.0,), (1.0,), (1.0,)]], "action counts"),
        ([[(1.0,), (1.0,), (float("nan"),), (1.0,)]], "finite"),
    ],
)
def test_per_qa_sign_coherence_rejects_misaligned_or_nonfinite_metadata(
    metadata, match
):
    with pytest.raises(ValueError, match=match):
        route_adaptive_final_state_anchored_loao(
            marginal_scores=[[1.0, 2.0, 3.0, 4.0]],
            operations_by_pair=[["ADD", "ADD", "ADD", "ADD"]],
            pair_rollout_indices=[0],
            rollout_group_advantages=[1.0],
            support_confined_variance_control=True,
            per_qa_deltas_by_pair=metadata,
            qa_sign_coherence_credit=True,
        )


def test_per_qa_sign_coherence_randomized_conservation_mask_and_none_alignment():
    rng = random.Random(20261027)
    for _ in range(250):
        action_count = rng.randint(4, 10)
        scores = [rng.uniform(-2.0, 2.0) for _ in range(action_count)]
        masked = rng.randrange(action_count)
        scores[masked] = None
        advantage = rng.choice((-1.0, 1.0)) * rng.uniform(0.05, 3.0)
        metadata = [
            None if score is None else tuple(
                rng.uniform(-1.0, 1.0) for _ in range(rng.randint(1, 6))
            )
            for score in scores
        ]
        kwargs = {
            "marginal_scores": [scores],
            "operations_by_pair": [["ADD"] * action_count],
            "pair_rollout_indices": [0],
            "rollout_group_advantages": [advantage],
            "support_confined_variance_control": True,
        }
        round09 = route_adaptive_final_state_anchored_loao(**kwargs)
        result = route_adaptive_final_state_anchored_loao(
            **kwargs,
            per_qa_deltas_by_pair=[metadata],
            qa_sign_coherence_credit=True,
        )
        values = result.action_advantages[0]
        assert values[masked] is None
        assert sum(value for value in values if value is not None) \
            == pytest.approx(advantage, abs=1e-10)
        assert all(
            value * advantage >= 0.0
            for value in values if value is not None
        )
        for round09_value, value in zip(round09.action_advantages[0], values):
            if round09_value == 0.0:
                assert value == 0.0
        assert result.conservation_residual_max <= 1e-10
        assert result.qa_sign_coherence_zero_mask_residual_max == 0.0


def test_adaptive_segment_mass_allocation_rejects_unknown_mode():
    with pytest.raises(ValueError, match="segment_mass_allocation"):
        route_adaptive_final_state_anchored_loao(
            marginal_scores=[[1.0]],
            operations_by_pair=[["ADD"]],
            pair_rollout_indices=[0],
            rollout_group_advantages=[1.0],
            segment_mass_allocation="unknown",
        )


def test_adaptive_no_boundary_is_exactly_baseline_routing():
    kwargs = {
        "marginal_scores": [[1.0, None, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]],
        "pair_rollout_indices": [0, 1],
        "rollout_group_advantages": [0.75, -1.25],
    }
    baseline = route_final_state_anchored_loao(**kwargs)
    adaptive = route_adaptive_final_state_anchored_loao(
        **kwargs,
        operations_by_pair=[
            ["ADD", "ADD", "ADD", "ADD"],
            ["ADD", "ADD", "ADD", "ADD"],
        ],
    )
    assert adaptive.action_advantages == baseline.action_advantages
    assert adaptive.conservation_residual_max == baseline.conservation_residual_max
    assert adaptive.state_modifying_boundary_count == 0
    assert adaptive.logical_segments_by_trajectory == (1, 1)


def test_adaptive_unscored_state_action_still_defines_boundary_and_stays_masked():
    result = route_adaptive_final_state_anchored_loao(
        marginal_scores=[[1.0, None, 2.0]],
        operations_by_pair=[["ADD", "UPDATE", "ADD"]],
        pair_rollout_indices=[0],
        rollout_group_advantages=[2.0],
    )
    assert result.action_advantages == ((1.0, None, 1.0),)
    assert result.logical_segments_by_trajectory == (2,)
    assert result.active_segments_by_trajectory == (2,)
    assert result.scored_state_modifying_action_count == 0


def test_adaptive_empty_actions_fail_closed_without_fabricating_segments():
    result = route_adaptive_final_state_anchored_loao(
        marginal_scores=[[], []],
        operations_by_pair=[[], []],
        pair_rollout_indices=[0, 1],
        rollout_group_advantages=[1.0, -1.0],
    )
    assert result.action_advantages == ((), ())
    assert not result.active
    assert result.active_trajectory_count == 0
    assert result.inactive_trajectory_count == 2
    assert result.logical_segment_count == 0


def test_final_routing_comparison_is_strictly_mask_aligned_and_epsilon_bound():
    comparison = compare_action_routing_to_baseline(
        candidate=[[0.0, None, 0.500002], [0.25]],
        baseline=[[0.0, None, 0.5], [0.25]],
        pair_rollout_indices=[3, 4],
        normalization_epsilon=1e-6,
    )
    assert comparison.effectively_changed
    assert comparison.changed_action_count == 1
    assert comparison.changed_trajectory_count == 1
    assert comparison.weight_difference_max == pytest.approx(2e-6)
    assert comparison.masks_exact

    with pytest.raises(RuntimeError, match="masks differ"):
        compare_action_routing_to_baseline(
            candidate=[[0.0]], baseline=[[None]], pair_rollout_indices=[0]
        )
    with pytest.raises(ValueError, match="action counts"):
        compare_action_routing_to_baseline(
            candidate=[[0.0]], baseline=[[0.0, 1.0]], pair_rollout_indices=[0]
        )
    with pytest.raises(ValueError, match="finite"):
        compare_action_routing_to_baseline(
            candidate=[[float("nan")]],
            baseline=[[0.0]],
            pair_rollout_indices=[0],
        )


def test_coalition_adjusted_round09_router_randomized_invariants() -> None:
    rng = random.Random(11092026)
    for case in range(250):
        action_count = rng.randint(4, 10)
        singleton = [rng.uniform(-1.0, 1.0) for _ in range(action_count)]
        masked = rng.randrange(action_count)
        singleton[masked] = None
        adjusted = list(singleton)
        scored = [index for index, value in enumerate(singleton) if value is not None]
        component = rng.sample(scored, k=min(len(scored), rng.randint(2, 4)))
        symmetric_adjustment = rng.uniform(-0.4, 0.4)
        if abs(symmetric_adjustment) < 1e-3:
            symmetric_adjustment = 0.125
        for index in component:
            adjusted[index] += symmetric_adjustment
        operations = [
            rng.choice(("ADD", "ADD", "ADD", "UPDATE", "DELETE"))
            for _ in range(action_count)
        ]
        advantage = rng.choice((-1.0, 1.0)) * rng.uniform(0.01, 3.0)
        kwargs = {
            "operations_by_pair": [operations],
            "pair_rollout_indices": [0],
            "rollout_group_advantages": [advantage],
            "support_confined_variance_control": True,
            "normalization_epsilon": 1e-6,
            "conservation_tolerance": 1e-4,
        }
        baseline = route_adaptive_final_state_anchored_loao(
            marginal_scores=[singleton], **kwargs
        )
        candidate = route_adaptive_final_state_anchored_loao(
            marginal_scores=[adjusted], **kwargs
        )
        comparison = compare_action_routing_to_baseline(
            candidate=candidate.action_advantages,
            baseline=baseline.action_advantages,
            pair_rollout_indices=[0],
            normalization_epsilon=1e-6,
        )
        candidate_values = candidate.action_advantages[0]
        baseline_values = baseline.action_advantages[0]
        assert candidate_values[masked] is baseline_values[masked] is None
        assert sum(value for value in candidate_values if value is not None) \
            == pytest.approx(advantage, abs=1e-10)
        assert sum(value for value in baseline_values if value is not None) \
            == pytest.approx(advantage, abs=1e-10)
        assert candidate.conservation_residual_max <= 1e-10
        assert candidate.segment_conservation_residual_max <= 1e-10
        assert candidate.support_confined_zero_mask_residual_max == 0.0
        assert baseline.support_confined_zero_mask_residual_max == 0.0
        assert comparison.masks_exact
        assert comparison.effectively_changed == (
            comparison.weight_difference_max > 1e-6
        )


@pytest.mark.parametrize(
    "scores,advantage",
    [([4.0, 3.0, 2.0, 1.0], 2.0), ([-4.0, -3.0, -2.0, -1.0], -2.0)],
)
def test_state_transition_trunk_branch_exact_half_split(scores, advantage):
    operations = [["ADD", "ADD", "ADD", "UPDATE"]]
    baseline = route_adaptive_final_state_anchored_loao(
        marginal_scores=[scores],
        operations_by_pair=operations,
        pair_rollout_indices=[0],
        rollout_group_advantages=[advantage],
        support_confined_variance_control=True,
    )
    candidate = apply_state_transition_trunk_branch_credit(
        round09=baseline,
        marginal_scores=[scores],
        operations_by_pair=operations,
        pair_rollout_indices=[0],
        rollout_group_advantages=[advantage],
    )
    values = candidate.action_advantages[0]
    assert values[3] == pytest.approx(0.5 * advantage)
    assert sum(values[:3]) == pytest.approx(0.5 * advantage)
    assert sum(values) == pytest.approx(advantage)
    assert candidate.state_transition_eligible_segment_count == 1
    assert candidate.state_transition_effective_segment_count == 1
    assert candidate.state_transition_effective_trajectory_count == 1
    assert candidate.state_transition_round09_masks_exact
    assert candidate.state_transition_hard_zero_residual_max == 0.0
    assert candidate.state_transition_segment_conservation_residual_max <= 1e-12


def test_state_transition_trunk_branch_preserves_none_and_hard_zeros():
    scores = [[4.0, None, 3.0, 1.0]]
    operations = [["ADD", "ADD", "ADD", "DELETE"]]
    baseline = route_adaptive_final_state_anchored_loao(
        marginal_scores=scores,
        operations_by_pair=operations,
        pair_rollout_indices=[0],
        rollout_group_advantages=[1.0],
        support_confined_variance_control=True,
    )
    candidate = apply_state_transition_trunk_branch_credit(
        round09=baseline,
        marginal_scores=scores,
        operations_by_pair=operations,
        pair_rollout_indices=[0],
        rollout_group_advantages=[1.0],
    )
    assert candidate.action_advantages[0][1] is None
    assert candidate.action_advantages[0][3] == pytest.approx(0.5)
    assert sum(
        value for value in candidate.action_advantages[0] if value is not None
    ) == pytest.approx(1.0)
    comparison = compare_action_routing_to_baseline(
        candidate=candidate.action_advantages,
        baseline=baseline.action_advantages,
        pair_rollout_indices=[0],
    )
    assert comparison.masks_exact
    assert comparison.effectively_changed


def test_state_transition_trunk_branch_ineligible_is_exact_round09_identity():
    scores = [[4.0, 3.0, 2.0, -1.0]]
    operations = [["ADD", "ADD", "ADD", "UPDATE"]]
    baseline = route_adaptive_final_state_anchored_loao(
        marginal_scores=scores,
        operations_by_pair=operations,
        pair_rollout_indices=[0],
        rollout_group_advantages=[2.0],
        support_confined_variance_control=True,
    )
    candidate = apply_state_transition_trunk_branch_credit(
        round09=baseline,
        marginal_scores=scores,
        operations_by_pair=operations,
        pair_rollout_indices=[0],
        rollout_group_advantages=[2.0],
    )
    assert candidate.action_advantages == baseline.action_advantages
    assert candidate.state_transition_sign_matched_segment_count == 0
    assert candidate.state_transition_eligible_segment_count == 0
    assert candidate.state_transition_effective_segment_count == 0


def test_state_transition_trunk_branch_no_boundary_is_exact_identity():
    scores = [[4.0, 3.0, 2.0, 1.0]]
    operations = [["ADD", "ADD", "ADD", "ADD"]]
    baseline = route_adaptive_final_state_anchored_loao(
        marginal_scores=scores,
        operations_by_pair=operations,
        pair_rollout_indices=[0],
        rollout_group_advantages=[2.0],
        support_confined_variance_control=True,
    )
    candidate = apply_state_transition_trunk_branch_credit(
        round09=baseline,
        marginal_scores=scores,
        operations_by_pair=operations,
        pair_rollout_indices=[0],
        rollout_group_advantages=[2.0],
    )
    assert candidate.action_advantages == baseline.action_advantages
    assert candidate.state_transition_evaluated_segment_count == 0


def test_state_transition_trunk_branch_rejects_mask_mismatch():
    scores = [[4.0, 3.0, 2.0, 1.0]]
    operations = [["ADD", "ADD", "ADD", "UPDATE"]]
    baseline = route_adaptive_final_state_anchored_loao(
        marginal_scores=scores,
        operations_by_pair=operations,
        pair_rollout_indices=[0],
        rollout_group_advantages=[2.0],
        support_confined_variance_control=True,
    )
    with pytest.raises(RuntimeError, match="different masks"):
        apply_state_transition_trunk_branch_credit(
            round09=baseline,
            marginal_scores=[[4.0, None, 2.0, 1.0]],
            operations_by_pair=operations,
            pair_rollout_indices=[0],
            rollout_group_advantages=[2.0],
        )
