# Round 08 implementation reconciliation

## Sole proposal and scientific repair

Qwen3.5-9B first emitted one proposal titled *Confidence-Aware Advantage
Shrinkage for Sparse Segments*. Mechanical schema validation passed, but the
scientific gate rejected its `sqrt(n)` formula before implementation because
it increased sparse segments' relative mass and could differ from Round 06 on
only the same 7/640 multi-segment trajectories as rejected Round 07.

A deterministic non-thinking repair repeated the byte-identical proposal. A
focused reasoning-enabled repair by the same Qwen model then corrected the
same causal hypothesis rather than introducing another candidate. The sealed
corrected proposal SHA-256 is
`67e7a437f11d3c7630c11dd241d06d08f106b088b3f49b8997daf810572c85b7`.

## Executable estimator

Round 08 starts from retained Round 06 and retains its UPDATE/DELETE temporal
boundaries and equal mass over active segments. For an active segment with
detached segment mass `A_s`, `n` scored actions, and Round-06 routed action
weights `w_i` satisfying `sum_i w_i = A_s`, it computes

`c = n / (n + 4)`

`u_i = A_s / n`

`w'_i = (1 - c) u_i + c w_i`.

Therefore `sum_i w'_i = A_s` exactly up to floating-point tolerance. Unscored
actions remain `None`. Equal active-segment allocation also preserves the
whole-trajectory final-session advantage. The formula is evaluated for every
active segment, including ordinary one-segment trajectories, while the logs
separately count segments where pre-shrinkage dispersion is nonzero and the
formula changes the routed weights.

This is a credit-routing modification only. It does not change policy
generation, counterfactual selection, reward, answer/scorer calls, manager
prompt/schema, state transitions, or formal inference. It adds no model call
and no additional GPU tier.

## Implementation controls

- New credit assignment:
  `final_state_anchored_loao_v1_with_confidence_aware_shrinkage`.
- Confidence constant is fixed at `4.0`; there is no sweep or runtime tuning.
- Existing Round-06 and Round-07 modes remain byte-semantically unchanged when
  confidence shrinkage is disabled.
- Logs record confidence factors, active/effective segment and trajectory
  counts, and per-segment pre/post dispersion.
- Invalid non-finite or non-positive constants fail closed.
- Per-segment and per-trajectory residuals above `1e-4` fail closed.
- The R7 prefix cache is bound to the same R6 adapter, but the strict trainer
  orchestration hash changed with this implementation; therefore Round 08
  rebuilds the exact-80 prefix cache with vLLM rather than rewriting a receipt.

## Validation

- Router unit tests: 26 passed.
- Related counterfactual/trainer tests: 74 passed, with the historical
  Round-1 byte-identity test explicitly deselected because an evolution round
  intentionally changes the trainer source.
- Randomized conservation/masking/dispersion cases: 1,000 passed.
- No rollout, answer, scorer, GME, reward, or inference code was added or
  modified.

