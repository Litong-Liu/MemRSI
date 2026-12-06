# Scientific validation failure: repair the same proposal

The mechanically valid proposal is titled **Session-Level Final-State Anchored
Action Credit**.  Preserve that single hypothesis, session temporal
granularity, and final-state action comparison.  Do not introduce another
candidate.

The current JSON is not yet an operationally distinct learning-harness change:
Round 02 already uses one session-level decision, exact trace-native replay,
final session-boundary leave-one-action-out banks, and final-state QA scoring.
Merely renaming that existing estimator `final_state_anchored_loao_v1` would
repeat the retained frontier and is scientifically invalid.

The proposal itself supplies the intended distinct invariant in
`prelaunch_tests`: **the action advantages sum to the group advantage**.  Repair
the same proposal by defining a precise, deterministic estimator in which:

1. the ordinary group-centered trajectory advantage derived from the frozen
   final-session reward is the conserved per-trajectory advantage mass;
2. existing final-state LOAO marginals determine how that mass is routed among
   eligible action token spans, rather than independently replacing the global
   trajectory advantage as in the retained harness;
3. the rule handles positive, negative, zero, missing, and tied LOAO marginals,
   has an explicit normalization and fallback, and conserves the declared
   advantage mass to numerical tolerance;
4. all quantities used as targets are stop-gradient, invalid/unscored actions
   are explicitly masked or assigned a precisely defined fallback, and no
   reward, prompt, executor, data, or formal-evaluation change is introduced;
5. any scale, temperature, clipping, or epsilon is fixed explicitly so Codex
   does not need to choose a new scientific hyperparameter;
6. added scorer/model-call cost is stated exactly.

Return the same required one-object schema.  Explain the difference from
Round-02 raw LOAO action advantages inside `algorithm`, `credit_assignment`,
and `implementation_plan`.  Do not propose chunking, operation-specific reward
bonuses, a new reward, or a second alternative.

The mechanically valid but scientifically incomplete JSON was:

```json
{
  "title": "Session-Level Final-State Anchored Action Credit",
  "hypothesis": "The Round-03 regression occurred because chunking introduced temporally local credit signals that optimized lexical overlap rather than final session utility. Anchoring all action advantages to the single final session reward (rather than intermediate chunk states) reduces noisy local updates and aligns the gradient with the frozen formal evaluation metric.",
  "measured_bottleneck": "Round-03's chunked granularity increased local-credit coverage (73/80 active groups) but degraded the primary judge mean (-0.01056), indicating that fine-grained local decisions optimized for intermediate states rather than the final semantic utility.",
  "algorithm": "GRPO with Session-Level Final-State Anchored LOAO (Modified Estimator)",
  "temporal_granularity": "session",
  "credit_assignment": "final_state_anchored_loao_v1",
  "correctness_invariants": "The policy prompt, visible action schema, executor semantics, reward definition and weights, answer/retrieval harness, dataset, exact episode order, seed, initializer (Round-02), and frozen evaluation remain unchanged. Granularity reverts to session-level (one decision per trajectory).",
  "implementation_plan": "1. Revert granularity to 'session' (one rollout decision per trajectory). 2. Compute LOAO counterfactuals at the final session state only (not per chunk). 3. Compute action advantages using the final session reward as the sole reference point for all actions in the trajectory. 4. Retain trace-native executor replay for exact action semantics. 5. Ensure the KL reference is the Round-02 adapter.",
  "cli_contract": "No manager-facing CLI change; run from the same initializer, schedule, reward, and exact prefix cache. Set --granularity session.",
  "prelaunch_tests": "Verify that a single session-level rollout produces exactly one set of LOAO interventions. Verify that the final session reward is finite and non-zero. Verify that the action advantages sum to the group advantage.",
  "runtime_activation_gate": "Before the first optimizer mutation, require at least one active group, finite action advantages, scored actions, non-zero routed action-policy-gradient mass, and exactly one session-level decision per trajectory.",
  "logging_contract": "Log active groups, scored action count/fraction, skip reasons, counterfactual calls, action advantage mass, and action/token routing. Log 'final_state_anchored' flag.",
  "extra_cost": "No additional policy rollout; bounded counterfactual bank replay at the session boundary dominates the incremental cost (same as Round-02).",
  "ten_step_success_criteria": "Complete exactly 10 optimizer steps; activate action credit in at least five steps; produce non-zero scored actions and action-policy-gradient mass; keep all objective metrics finite; maintain session-level granularity.",
  "risks_and_guards": "Risk: Reduced credit density compared to chunking. Guard: Ensure the final-state anchor provides sufficient signal-to-noise ratio by masking invalid actions strictly. Risk: Policy stagnation if final reward is flat. Guard: Retain the Round-02 learning rate cap (2e-6) and KL beta (0.03).",
  "next_round_if_retained": "If judge mean improves, evolve by mixing session-level final rewards with sparse intermediate chunk rewards (weighted by causal importance) while retaining the final-state anchor."
}
```
