# Round 10 implementation reconciliation

## Accepted scientific change

The final Qwen proposal introduces one learning-harness change: retain the
Round-09 final-state-anchored, adaptive-segment, support-confined LOAO router,
but use the already-computed per-QA fixed-action counterfactual deltas to measure
the sign coherence of each selected action:

`rho_i = |sum_q delta_iq| / sum_q |delta_iq|`, with `rho_i = 0` when the
denominator is zero.

For an admitted Round-09 support `D`, only its directional component changes:

`w_i = A_s [(1-c)/|D| + c d_i rho_i / sum_D(d rho)]`.

The retained coefficient remains
`c = 1/(1+pstdev(raw_marginals_on_support))`. If `sum_D(d rho)` is numerically
zero, the exact precomputed Round-09 weights are used. Round-09 small-set, tie,
zero-advantage, and single-support paths remain unchanged. Unscored actions stay
`None`; actions outside admitted support remain exactly `0.0`; segment and
trajectory advantage mass are conserved.

## Proposal clarifications

The implementation resolves wording errors without changing the proposal's
single causal hypothesis:

- Sign coherence is scale-invariant reliability, not impact magnitude.
- It reallocates the normalized directional component; it does not multiply
  the whole Round-09 weight.
- It uses only scored provenance-eligible QAs remaining after the existing
  answer-QA budget, not unknown or unscored QAs.
- Old logs contain 1,677 pairs; 1,670 is the ADD-operation count. They do not
  establish the prior mixed-sign rate, so no unmeasured 50% criterion is used.
- Required logging is unconditional in the new mode; no nonexistent CLI flags
  were added.

## Code and correctness

Implementation commit: `255f153a82b5263160c75149d0d6b98e7ddfce66`.

- `action_difference_rewards.py` persists finite, QA-index-aligned delta
  vectors from already materialized full/counterfactual scorer outputs.
- `train_manager_grpo_episodes.py` keys metadata by
  `(rollout_index, turn_position, action_index)` and builds a strict parallel
  `None` mask before routing.
- `loao_action_credit.py` implements the parameter-free formula, exact R9
  fallback, hard-zero and conservation checks, histograms, and explicit
  R10-versus-R9 effective segment/trajectory counters.
- Before every optimizer update, the distributed gate requires at least one
  segment and trajectory whose final R10 weights differ from exact R9 by more
  than the existing numerical epsilon.
- The final optimizer update now also synchronizes to all 32 vLLM rollout
  workers. Its durable `ACK_32_OF_32` receipt must match the final checkpoint
  adapter SHA; this closes an infrastructure receipt gap without changing
  rollout or gradient semantics.

No manager prompt, action schema, executor, reward, scorer, GME, data schedule,
formal retrieval, answer prompt, answer model, or judge behavior changed.

## Validation

- Focused action-difference/router/trainer suite: 80 passed; one historical
  Round-01 source-identity assertion intentionally deselected.
- Pure router suite: 42 passed, including 250 randomized conservation and
  hard-zero cases.
- Python compilation and `git diff --check`: passed.
- Formal experiment remains exactly 10 optimizer steps, 8 groups x 8
  trajectories, LR `1e-6`, with Round 09 as both initializer and KL reference.
