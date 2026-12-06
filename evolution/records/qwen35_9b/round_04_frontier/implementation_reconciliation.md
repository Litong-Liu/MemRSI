# Round 04 frontier implementation reconciliation

The Qwen proposal is implemented as one estimator, not a portfolio. For each
trajectory, the final reward produces the ordinary group-centered GRPO
advantage `A`. Exact trace replay produces up to four scored final-state LOAO
marginals. Invalid or unscored actions remain masked.

- With fewer than four scored actions, every scored action receives `A / n`.
- Otherwise, standardize the marginals within that trajectory. For `A > 0`,
  use the positive standardized values as routing weights; for `A < 0`, use
  the magnitudes of the negative standardized values.
- If the selected directional weights tie or have zero mass, use `A / n`.
- Normalize the selected weights so the action advantages sum exactly to `A`.
  The accepted residual is at most `1e-4`.
- Counterfactual rewards are detached scalar targets. Token projection
  conserves each action's mass, and the policy objective is normalized by the
  number of trajectories with scored actions rather than dividing the mass a
  second time by action count.
- No additional model calls are introduced relative to Round 02.

Both policy and round-local KL reference start from the retained Round-02
frontier. The rejected Round-03 checkpoint is never loaded. Its R2-bound
prefix bank is reused because the frontier and all prefix-affecting semantics
are unchanged; only post-prefix credit routing changed.
