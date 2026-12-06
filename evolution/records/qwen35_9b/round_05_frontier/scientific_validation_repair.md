# Scientific validation failure: repair the same operation-aware proposal

Preserve the single proposal family **operation-aware final-state anchored
credit**, its session granularity, its Round-04 final-utility mass conservation,
and its zero-extra-call budget. Do not introduce dense chunking, a second
candidate, a reward change, or a proposal portfolio.

The mechanically valid JSON is not yet a scientifically supported learning
harness. It assumes that UPDATE and DELETE have higher semantic utility and
assigns them a fixed `1.5x` routing prior. The evidence does not support that
assumption:

- Round 04 applied 5,692 ADD, 38 UPDATE, two DELETE, and two NOOP operations.
- Its 1,730 scored counterfactual pairs contained 1,721 ADD and only nine
  UPDATE pairs; no DELETE or NOOP pair was scored.
- Seven of the nine UPDATE difference scores were exactly zero, one was
  positive (`0.05139`), and two were negative (`-0.01626`, `-0.00913`).

Thus the measured problem is operation-stratified **counterfactual
undermeasurement**, not evidence that every non-ADD action should receive a
positive bonus. The proposed fixed multiplier would affect at most 0.52% of
currently scored pairs and could inject an unsupported action prior while
leaving the missing measurements untouched.

Repair the same operation-aware causal proposal so it changes deterministic
counterfactual measurement allocation rather than inventing reward. Within the
existing maximum of four ablations per trajectory, give eligible rare
state-modifying operations deterministic coverage before filling the remaining
slots with the existing selection priority. Specify one exact rule for ties,
multiple non-ADD actions, more non-ADD actions than the budget, missing or
invalid actions, and trajectories with no non-ADD action. The rule must be
derived only from action type and the existing deterministic priority; do not
use the current trajectory reward or future score to choose an intervention.

Keep Round-04 final-state anchored routing unchanged after the selected
counterfactual scores are observed: group-centered final-session advantage is
the conserved total mass, measured LOAO marginals only route it, unscored
actions remain masked, and the per-trajectory conservation residual remains at
most `1e-4`. Keep the scorer and QA-call caps unchanged. Add logs and an atomic
gate that distinguish eligible, selected, scored, and nonzero-marginal actions
by operation, so the ten-step run proves the modification actually activated.

Return the same required one-object schema. This is a scientific repair of the
single Qwen-selected operation-aware credit proposal, not permission to search
for an alternative. Fix every constant and fallback so Codex has no remaining
scientific choice. The current mechanically valid proposal SHA-256 is
`d155e609aa3131b0a82f2a49f21f699faa9dbe3161dad59705760f86deeb3663`.
