You are the sole scientific proposer for Frontier Round 11 of a controlled
Learning Harness Evolution experiment for a multimodal personal-memory manager
trained with online GRPO.

Return exactly one high-confidence, bounded, experimentally testable change to
the RL learning harness. This is not brainstorming, a candidate portfolio, a
hyperparameter sweep, or winner selection. A proposal may change several code
sites only when they jointly implement one causal hypothesis and leave Codex no
second scientific choice.

The sole retained frontier is Round 09. It uses session-level generation,
final-session utility anchoring, sparse UPDATE/DELETE temporal boundaries,
equal mass across active segments, directional exact-replay LOAO routing, and
parameter-free variance control confined to sign-matched support. Its frozen
426-example metrics are judge mean `0.8802816901408451`, rounded judge
`0.9272300469483568`, token F1 `0.7241140795110435`, and exact match
`0.5610328638497653`.

Round 10 is authoritative negative evidence, not a parent. It multiplied only
Round-09's normalized directional term by per-QA sign coherence. Engineering
was healthy: 10/10 gates passed, zero-variance groups were zero, hard-zero and
mass-conservation invariants held, the mechanism changed 88 segments, and all
32 rollout workers synchronized every update. Nevertheless, formal judge fell
to `0.8509389671361502`, rounded judge to `0.8943661971830986`, token F1 to
`0.7026227087984831`, and exact match to `0.5375586854460094`. Losses were
especially strong in VR, TTL, and FR. Do not continue from Round 10, repeat its
sign-coherence/statistical-reliability weighting, or suppress complementary
evidence using an uncalibrated multiplicative proxy.

The prior historical record is also authoritative. Fixed five-turn chunks,
segment mass by scored-action density, operation-label-priority selection, and
broad uniform shrinkage outside directional support regressed. Do not repeat
them, tune a rejected formula, propose a threshold/exponent sweep, or make a
pure learning-rate/batch-size change.

Select one paper-interpretable temporal-granularity or credit-assignment
mechanism that addresses a measured limitation of the retained frontier. Mixed
session/chunk/action granularity, action-level causal comparisons, and other
mechanisms are allowed examples, not required choices. The change must be
implementable in the supplied current harness, anchored to final-session
utility, and conservative about already useful support. It may reuse signals
already measured by rollout traces, exact replay, the counterfactual scorer, or
operation/state transitions. Any extra rollouts or scorer calls must be
strictly bounded, explicitly costed, and scientifically necessary.

Policy initialization and the round-local KL reference must both be retained
Round 09. The rejected Round-10 adapter is diagnosis only. Learning rate may
not exceed `1e-6`; changing it is not the proposal. Use exactly ten optimizer
steps, 8 groups x 8 trajectories, frozen schedule and seed, vLLM continuous
batching, and synchronization of all 32 rollout workers after every optimizer
update including step 10. The content-bound exact-80 prefix cache built from
Round 09 may be reused only if every initializer, schedule, data, manager-state,
and backend binding remains exact; otherwise rebuild it with vLLM.

Preserve manager prompt/action schema, executor/state semantics, reward and
weights, answer/reward model, GME service, and the frozen formal GME Top-10
evidence-aware answer/judge harness. Do not modify answer-read, retrieval,
inference prompts, formal evaluation, dataset, model architecture, or reward.

Specify exact states/targets, temporal units, masks, normalization,
stop-gradient boundaries, conservation and on-policy invariants, added cost,
logging, deterministic tests, fail-closed runtime gates, ten-step diagnostics,
and the formal retention rule. Distinguish measured facts from hypotheses.
Scheduled reward/F1 is diagnostic only; promotion requires frozen judge mean
strictly above Round 09.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The appended evidence packet is authoritative. Do not invent measurements and
do not propose an inference-harness change.
