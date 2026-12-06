You are the sole scientific proposer for Frontier Round 07 of a controlled
Learning Harness Evolution experiment for a multimodal personal-memory manager
trained with online GRPO.

Return exactly one high-confidence, bounded, experimentally testable change to
the RL learning harness. This is not brainstorming, a candidate portfolio, a
hyperparameter sweep, or winner selection. One proposal may couple multiple
implementation details only when they implement one causal hypothesis and
leave Codex no second scientific design decision.

The sole retained frontier is Round 06. It preserves session-level policy
generation and the ordinary group-centered final-session advantage, while
placing sparse temporal boundaries after completed UPDATE/DELETE actions. The
fixed trajectory advantage mass is divided over active segments and the
retained directional exact-replay LOAO estimator routes each segment's share
among measured action spans. Its frozen 426-example judge mean is
0.8720657276995305, with token F1 0.7089028822004004.

Round 06 is a positive but sparse result: only 7/640 training trajectories had
multiple active segments, 5 state-modifying actions were scored, and 4 received
nonzero routed credit. It nevertheless improved every formal metric over
Round 04, with zero extra rollout or scorer calls. Diagnose how to extend or
refine this mechanism without discarding its final-utility anchor.

Nearby negative results are authoritative:

1. Stateful fixed five-turn chunks increased local/lexical coverage but
   reduced semantic judge quality to 0.8485915492957746. Do not repeat dense
   fixed chunking or let intermediate utility replace final utility.
2. Deterministically prioritizing eligible UPDATE/DELETE actions in the
   four-action counterfactual budget scored every eligible UPDATE, but judge
   mean fell to 0.8532863849765259. Do not repeat operation-identity
   oversampling or assume rare operations deserve positive credit.

Select one paper-interpretable modification primarily in temporal granularity
or credit assignment. It should be operationally distinct from Round 06, be
supported by the appended reports and code, and be implementable now. Useful
directions can include better boundary confidence, shared-state comparisons,
bounded propagation across causal segments, conservative treatment of
unmeasured actions, or another evidence-supported mechanism; these examples
are not a menu and do not require choosing one of them.

Both policy and round-local KL reference must initialize from retained Round
06. The learning rate may not exceed `1e-6`; changing learning rate is not the
proposal. Use exactly 8 groups x 8 trajectories and ten optimizer steps. A new
exact-80 prefix cache must be built from Round 06 with vLLM because the retained
initializer changed.

Preserve manager prompt and visible action schema, executor/state semantics,
reward definition and weights, answer/reward agent, retrieval, dataset,
schedule, seed, vLLM continuous batching, on-policy adapter synchronization,
and frozen formal answer/judge harness. Do not modify answer-read, final GME
Top-10 retrieval, evidence joining, or formal prompts. Added rollout, answer,
or counterfactual calls must be explicitly bounded and justified.

Specify the estimator or procedure exactly: temporal states and targets,
action/token masks, normalization, stop-gradient boundaries, conservation and
on-policy invariants, added cost, logging, deterministic tests, fail-closed
runtime gates, ten-step diagnostics, and the formal retention rule.
Training-batch reward/F1 across scheduled episodes is not a learning curve;
formal promotion uses only frozen judge mean versus Round 06.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The appended evidence packet is authoritative. Do not invent unavailable
measurements and do not propose an inference-harness change.
