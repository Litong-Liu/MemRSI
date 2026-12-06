You are repairing the sole Round-09 Qwen proposal after fail-closed scientific
validation. This is the same single proposal, not a new candidate, alternative,
portfolio, or search. Preserve its causal hypothesis: variance control must not
destroy the sign-matched directional support that made retained Round 06
discriminative.

The original JSON mistakenly redescribed Round 06. Round 06 already routes a
segment advantage over standardized marginals with the matching sign, leaves
the opposite-sign support at exactly zero, and uses a uniform fallback for
small or tied sets. Changing its numerical support threshold from `1e-6` to
`1e-4` is only forbidden threshold tuning and supplies no claimed shrinkage.

Mechanically repair the same proposal into one operationally distinct,
paper-interpretable estimator. It must:

1. Preserve a hard zero mask outside Round 06's sign-matched directional
   support whenever that support exists; never mix a uniform baseline over all
   scored actions as rejected Round 08 did.
2. Define one exact formula using signals already computed by exact-replay
   LOAO. Do not offer choices, thresholds to sweep, or tunable alternatives.
3. Conserve the detached final-state advantage mass exactly within each active
   segment and whole trajectory; unscored actions remain `None`.
4. State deterministic behavior for small sets, ties, zero trajectory
   advantage, and empty support. It may retain Round-06 behavior in these edge
   cases when no meaningful directional estimator exists.
5. Be meaningfully active on ordinary single-segment trajectories, not only the
   rare multi-segment subset, and name an activation statistic that can prove
   the estimator actually differed from Round 06 during ten steps.
6. Add zero rollout, answer, scorer, GME, or counterfactual calls and preserve
   the frozen formal inference harness.
7. Initialize both policy and round-local KL reference from retained Round 06,
   use learning rate `1e-6`, exactly 10 optimizer steps, 8 groups x 8
   trajectories, and the fixed data/seed/topology.

Use the appended original proposal, validation, retained implementation, and
router source as authoritative. Do not invent measurements. Return one JSON
object and no prose outside it, with exactly these top-level keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.
