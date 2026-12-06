You are the sole scientific proposer for Frontier Round 10 of a controlled
Learning Harness Evolution experiment for a multimodal personal-memory manager
trained with online GRPO.

Return exactly one high-confidence, bounded, experimentally testable change to
the RL learning harness. This is not brainstorming, a candidate portfolio, a
hyperparameter sweep, or winner selection. A proposal may couple details only
when they implement one causal hypothesis and leave Codex no second scientific
choice.

The sole retained frontier is Round 09. It uses session-level generation,
final-session utility anchoring, sparse UPDATE/DELETE temporal boundaries,
equal mass across active segments, directional exact-replay LOAO routing, and
parameter-free variance control confined to Round-06 sign-matched support. Its
frozen 426-example metrics are judge mean `0.8802816901408451`, rounded judge
`0.9272300469483568`, token F1 `0.7241140795110435`, and exact match
`0.5610328638497653`. All four improved over its Round-06 parent.

The historical record is authoritative evidence. Fixed five-turn chunks,
segment mass by scored-action density, and broad uniform shrinkage across
actions outside directional support regressed. Do not repeat them, tune the
Round-09 mixing formula, propose a threshold/exponent sweep, or continue from
any rejected checkpoint. Remaining Round-09 losses versus Round 06 were
concentrated in AR, FR, and VR, while CD, KR, MR, TR, and TTL improved. Treat
category correlations as diagnostic evidence, not proven causality.

Select one paper-interpretable temporal-granularity or credit-assignment
mechanism that addresses a measured limitation of the current frontier. It
must remain conservative, implementable in the supplied training code, and
anchored to final-session utility. It may use signals already measured by the
rollout, exact replay, counterfactual scorer, or operation trace. Any extra
calls must be strictly bounded, explicitly costed, and scientifically
necessary. Prefer no extra calls when an equally causal estimator is available.

Policy initialization and the round-local KL reference must both be retained
Round 09. Learning rate may not exceed `1e-6`; changing it is not the proposal.
Use exactly ten optimizer steps, 8 groups x 8 trajectories, frozen schedule and
seed, vLLM continuous batching, and per-update rollout-policy synchronization.
Rebuild the content-bound exact-80 prefix cache from Round 09 with vLLM.

Preserve manager prompt/action schema, executor/state semantics, reward and
weights, answer/reward model, GME service, and frozen formal GME Top-10
evidence-aware answer/judge harness. Do not modify answer-read, inference
prompts, or formal evaluation. Do not silently enlarge scope into a new reward,
new dataset, model change, or architecture change.

Specify exact states/targets, masks, normalization, stop-gradient boundaries,
conservation and on-policy invariants, cost, logging, deterministic tests,
fail-closed runtime gates, ten-step diagnostics, and the formal retention rule.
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
