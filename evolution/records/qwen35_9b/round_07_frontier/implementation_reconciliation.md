# Round 07 implementation reconciliation

The sole Qwen proposer selected one bounded credit-assignment change: retain
Round 06's UPDATE/DELETE-triggered temporal segments, but partition the fixed
final-session trajectory advantage among active segments in proportion to the
number of measured LOAO actions in each segment. The raw proposal is preserved
with SHA-256
`7fb3bd9b30eba61fa37991794cb629258636fd5984b0fd541400ea4788bf4bf2`.

The proposal incorrectly states that Round 06 allocates mass to empty
segments. The retained implementation already masks inactive segments. Codex
therefore applies the proposal without that false premise and without a second
scientific choice:

- The detached group-centered final-session advantage `A` remains the sole
  utility target.
- UPDATE and DELETE retain the exact Round-06 deterministic boundaries.
- Let active segment `s` contain `n_s` measured marginals and let
  `N = sum_s n_s`. Its mass is exactly `A * n_s / N`.
- The retained directional LOAO router distributes that mass within segment
  `s`; unmeasured actions remain `None`.
- A one-active-segment trajectory is exactly Round 06. Inactive segments
  receive no mass. Per-segment and whole-trajectory conservation remain
  fail-closed at `1e-4`.
- Evidence-priority counterfactual selection, four-ablation and sixteen-QA
  caps, reward, optimizer, manager/executor semantics, and frozen formal
  inference remain unchanged.
- No rollout, answer, embedding, scorer, or counterfactual call is added.

The implementation records the measured-action count and allocated mass
fraction for every active segment. It introduces no density threshold, sweep,
operation bonus, or inference-harness change.

