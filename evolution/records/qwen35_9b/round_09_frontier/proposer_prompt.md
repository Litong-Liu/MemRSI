You are the sole scientific proposer for Frontier Round 09 of a controlled
Learning Harness Evolution experiment for a multimodal personal-memory manager
trained with online GRPO.

Return exactly one high-confidence, bounded, experimentally testable change to
the RL learning harness. This is not brainstorming, a candidate portfolio, a
hyperparameter sweep, or winner selection. A proposal may couple details only
when they implement one causal hypothesis and leave Codex no second scientific
choice.

The sole retained frontier is Round 06. It uses session-level generation,
final-session utility anchoring, sparse UPDATE/DELETE temporal boundaries,
equal mass across active segments, and directional exact-replay LOAO routing.
Its frozen 426-example judge mean is `0.8720657276995305`, token F1 is
`0.7089028822004004`, and exact match is `0.5234741784037559`.

Two valid children of Round 06 are authoritative negative evidence:

1. Round 07 allocated segment mass by scored-action count. It activated on
   only 7/640 multi-segment trajectories and regressed judge to `0.8356808`.
2. Round 08 applied broad confidence shrinkage toward a uniform baseline over
   every scored action. Training was healthy and the mechanism changed credit
   in 329/640 trajectories, halving mean dispersion. It recovered judge to
   `0.8673709` and tied rounded accuracy, but remained `0.0046948` below the
   frontier. It improved AR/CD/KR/MR/TR while losing FR/TTL/VR/VS, especially
   VR token F1. A plausible concern is that the uniform baseline assigned
   same-sign mass to actions outside Round 06's directional support.

Earlier fixed five-turn chunks and operation-label-priority selection also
regressed and must not be repeated. Do not tune Round-08's constant, propose an
exponent/threshold sweep, or continue from a rejected checkpoint.

Select one paper-interpretable temporal-granularity or credit-assignment
mechanism that preserves or improves causal action discrimination while
remaining conservative and anchored to final-session utility. It may use
already measured counterfactual sign, directional support, coverage, or
another evidence-supported statistic; these are examples, not a menu. Specify
one exact formula and deterministic edge cases. Any extra calls must be
strictly bounded and justified.

Policy and round-local KL reference must both initialize from retained Round
06. Learning rate may not exceed `1e-6`; changing it is not the proposal. Use
exactly ten optimizer steps, 8 groups x 8 trajectories, the frozen data and
seed, vLLM continuous batching, and per-update rollout-policy synchronization.
The R6-bound exact-80 prefix from Round 08 may be reused only if every strict
binding hash matches; otherwise rebuild it with vLLM.

Preserve manager prompt/action schema, executor/state semantics, reward and
weights, answer/reward model, retrieval, and frozen formal GME Top-10 evidence
answer/judge harness. Do not modify answer-read or inference prompts.

Specify states/targets, masks, normalization, stop-gradient boundaries,
conservation and on-policy invariants, cost, logging, deterministic tests,
fail-closed runtime gates, ten-step diagnostics, and formal retention rule.
Scheduled reward/F1 is diagnostic only; promotion requires frozen judge mean
strictly above Round 06.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The appended evidence packet is authoritative. Do not invent measurements and
do not propose an inference-harness change.
