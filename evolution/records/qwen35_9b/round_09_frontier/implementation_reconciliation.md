# Round 09 implementation reconciliation

## Sole Qwen proposal

Qwen3.5-9B selected *Support-Confined Variance Control*. The initial proposal
and two invalid repairs are retained for audit; none was trained. The final
single proposal is
`artifacts/learning_harness_evolution_qwen_v1/round_09_frontier/proposer/qwen35_bf16_v4_support_preserving_finalize/proposal.json`
with SHA-256
`d295f0f9d17a6defc2c05df992db2b813d1ec6728e1a9f42e9d53a6360575dee`.

The hypothesis is one bounded change to Round 06: reduce within-support weight
variance without assigning credit outside Round 06's sign-matched directional
support. It is active on ordinary one-segment trajectories and adds no model,
scorer, retrieval, or counterfactual call.

## Executable estimator

For a Round-06 directional segment with detached mass `A`, standardized
exact-replay marginals `z_i`, and sign-matched magnitudes

`d_i = max(sign(A) z_i, 0)`,

let `D = {i : d_i > 0}`, `m = |D|`, and let `sigma_D` be the population
standard deviation of the already measured raw marginals in `D`. For `m >= 2`
Round 09 computes

`c = 1 / (1 + sigma_D)`,

`w'_i = A [(1 - c) / m + c d_i / sum_{j in D} d_j]` for `i in D`,

and `w'_i = 0` for every scored action outside `D`. Unscored actions remain
`None`. The support weights sum to `A`, retain its sign, and the equal active
segment allocation still conserves the whole trajectory advantage.

The generated JSON wrote the directional term as `A*z_i/sum(|z|)`, whose sign
would be wrong for negative `A`, while simultaneously requiring exact mass
conservation and sign-matched support. The implementation uses the proposal's
stated sign-matched magnitude `d_i`, which is exactly the retained Round-06
definition. The JSON also said to use all-action uniform routing for `m < 2`,
which conflicts with its hard-zero invariant. The executable edge rule is the
minimal invariant-preserving interpretation: small-set, tied/empty-support,
zero-advantage, and one-support-action segments retain their exact Round-06
weights. Only an admitted directional support with `m >= 2` is redistributed.
These are correctness repairs to the one Qwen proposal, not additional
scientific choices.

## Runtime controls

- New credit assignment:
  `final_state_anchored_loao_v1_with_support_confined_variance_control`.
- Policy initializer and round-local KL reference: retained Round 06.
- Learning rate: `1e-6`; exactly 10 optimizer steps, 8 groups x 8 trajectories.
- Per global step, the activation gate requires at least one changed segment
  and trajectory before `optimizer.step()`.
- Logs record evaluated/eligible/effective segments and trajectories, support
  sizes, raw-support dispersion, mixing coefficients, pre/post support-weight
  dispersion, routing modes, conservation residuals, and hard-zero residual.
- A non-zero outside-support weight fails immediately; segment and trajectory
  mass residuals above `1e-4` fail immediately.
- Round-08 all-action confidence shrinkage and Round-09 support-confined control
  are mutually exclusive.
- The trainer source hash changed, so the R6-bound exact-80 prefix is rebuilt
  with vLLM instead of relabeling an old strict binding receipt.

## Prelaunch validation

- Router tests: 30 passed.
- Relevant router/counterfactual/trainer tests: 80 passed; the historical
  Round-1 byte-source-identity test was explicitly deselected because an
  evolution round intentionally changes trainer source.
- Randomized conservation, masking, sign, and dispersion cases: 1,000 passed.
- No manager prompt, action schema, executor, reward, scorer, retrieval, or
  formal inference code was modified.
