You are the sole scientific proposer for Frontier Round 08 of a controlled
Learning Harness Evolution experiment for a multimodal personal-memory manager
trained with online GRPO.

Return exactly one high-confidence, bounded, experimentally testable change to
the RL learning harness. This is not brainstorming, a candidate portfolio, a
hyperparameter sweep, or winner selection. One proposal may couple multiple
implementation details only when they realize one causal hypothesis and leave
Codex no second scientific design decision.

The sole retained frontier is Round 06. It preserves session-level policy
generation and final-session utility anchoring, places sparse temporal
boundaries after completed UPDATE/DELETE actions, and routes fixed advantage
mass with directional exact-replay LOAO. Its frozen 426-example judge mean is
`0.8720657276995305`, token F1 is `0.7089028822004004`, and exact match is
`0.5234741784037559`.

Round 07 was a valid but rejected child of Round 06. It allocated mass across
active segments in proportion to scored-action count. Training was healthy:
80/80 groups active, no zero-variance groups or trace failures, exact mass
conservation, synchronized on-policy vLLM rollouts, and scheduled reward/F1
nearly identical to Round 06. The mechanism produced non-uniform allocations
but could differ from Round 06 in only 7/640 trajectories. Frozen judge mean
fell to `0.8356807511737089`; TTL and visual-retrieval categories regressed
most. Treat the appended Round-07 report and receipt as authoritative. Do not
continue from its checkpoint and do not repeat segment-density weighting.

Nearby negative results are also authoritative:

1. Stateful fixed five-turn chunks increased local/lexical coverage but
   reduced semantic judge quality. Do not repeat dense fixed chunking or let
   intermediate utility replace final utility.
2. Deterministically prioritizing UPDATE/DELETE actions in the four-action
   counterfactual budget reduced judge quality. Do not repeat operation-label
   oversampling or assume rare operations deserve positive credit.

Select one paper-interpretable modification primarily in temporal granularity
or credit assignment. It must have broader, measurable activation than the
Round-07 density rule while remaining conservative and anchored to final
utility. Useful reasoning may consider confidence-aware masking/shrinkage,
shared-state action comparisons, bounded causal propagation, mixed temporal
units, or another evidence-supported mechanism; these are not a menu and do
not require choosing one of them.

Both policy and round-local KL reference must initialize from retained Round
06. Learning rate may not exceed `1e-6`; changing learning rate is not the
proposal. Use exactly 8 groups x 8 trajectories and ten optimizer steps. The
sealed exact-80 prefix cache built from Round 06 may be reused only if all
prefix-affecting hashes and bindings match; otherwise rebuild it with vLLM.

Preserve manager prompt and visible action schema, executor/state semantics,
reward definition and weights, answer/reward agent, retrieval, dataset,
schedule, seed, vLLM continuous batching, on-policy adapter synchronization,
and frozen formal answer/judge harness. Do not modify answer-read, final GME
Top-10 retrieval, evidence joining, or formal prompts. Added rollout, answer,
or counterfactual calls must be explicitly bounded and justified.

Specify the estimator or procedure exactly: temporal states and targets,
action/token masks, normalization, stop-gradient boundaries, conservation and
on-policy invariants, added cost, logging, deterministic tests, fail-closed
runtime gates, ten-step diagnostics, and formal retention rule. Training-batch
reward/F1 is diagnostic only; promotion uses frozen judge mean versus Round 06.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The appended evidence packet is authoritative. Do not invent unavailable
measurements and do not propose an inference-harness change.
