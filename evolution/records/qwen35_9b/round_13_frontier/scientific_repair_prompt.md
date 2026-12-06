You are repairing the sole Round-13 Qwen proposal, not proposing an
alternative.  Preserve its causal hypothesis and title: State-Transition
Aligned Trunk/Branch GRPO should couple a trace-valid UPDATE/DELETE boundary
(trunk) with the content actions in its Round-09 logical segment (branches).
Return exactly one JSON object with the same required top-level schema as the
input proposal and no prose outside it.

The first proposal is mechanically valid JSON but cannot be implemented as
written.  Repair every issue below while keeping one bounded ten-step
experiment:

1. Its algorithm says alpha is derived from a ratio, while its formula fixes
   alpha to 0.5.  Use one definition only.  For this round, use the declared
   fixed 0.5 trunk/branch split; learned or dynamic alpha remains future work.
2. `A_trunk + 0.5 A_branch` does not conserve the unchanged final-session
   segment mass.  Define an exact mass-conserving estimator.  A valid concrete
   form is: start from the Round-09 final-session segment mass `M_s` and its
   independently computed support-confined action vector.  In an eligible
   segment with exactly one trace-valid UPDATE/DELETE boundary `j`, a finite
   exact-replay singleton marginal `d_j` whose sign matches `M_s`, and at least
   one nonzero directional branch action, assign `A_j = 0.5 M_s`; remove `j`
   from the branch vector, renormalize the remaining Round-09 same-sign branch
   weights to sum to `0.5 M_s`, and keep every off-support/unscored action
   exactly zero.  All ineligible segments use the independently computed exact
   Round-09 vector by declared design.  Specify the zero/degenerate cases and
   prove segment, trajectory, and token mass conservation.
3. Do not invent per-action `QA_F1(a_ref)`.  Use existing exact executor-trace
   replay and the frozen answer scorer to measure only the trunk singleton
   marginal.  Existing Round-09 singleton marginals remain the branch routing
   signal.
4. Do not claim a counterfactual manager/policy rollout is on-policy merely
   because it shares a memory snapshot.  This repair should require no extra
   policy rollout: it may add at most one exact-replay answer-scorer ablation
   for the single trunk per eligible trajectory.  Bound the added scorer calls
   by 64 per step and bound added answer-QA calls explicitly.  Keep the 56-H200
   topology at 32 rollout + 8 policy DDP + 8 scorer + 8 GME.
5. Remove the two-second timeout, silent `A_trunk=0`, branch clipping, and any
   claim that policy weights can differ before `optimizer.step()`.  Structural
   replay, alignment, budget, nonfinite, or conservation failure must clear
   gradients and abort before the update.  A segment without an eligible trunk
   follows the declared exact Round-09 route and is not an error.
6. The linked activation gate must compare the final candidate action/token
   advantage vector against an independently routed Round-09 baseline before
   every update.  It passes only if at least one eligible segment has one
   trunk, one branch, trunk marginal sign agreement, a trunk allocation change
   greater than `1e-6`, a branch allocation change greater than `1e-6`, exact
   structural masks/hard zeros, and global segment/trajectory residual at most
   `1e-4` and token residual at most `1e-8`.
7. Preserve the frozen Round-09 parent for both policy and KL reference, LR
   `1e-6`, exact ten steps, 8 groups x 8 trajectories, seed 42, synchronized
   vLLM rollout workers, reward/data/schedule/model/inference/evaluation, and
   promotion threshold judge mean strictly above `0.8802816901408451`.
8. Distinguish the mechanism from rejected Round 05 operation-priority
   selection: it must not displace ADD actions from the existing four-action
   singleton budget.  The one trunk marginal is an additive, bounded scoring
   channel used only where an actual boundary exists.  It must also remain
   distinct from Round-12 ordered-prefix path attribution.

Give exact implementation sites, CLI values, deterministic/randomized tests,
runtime receipts, measured extra cost, and the rejected-round behavior.  Do
not add a second candidate or change the scientific direction.

Return one JSON object with exactly these top-level keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.
