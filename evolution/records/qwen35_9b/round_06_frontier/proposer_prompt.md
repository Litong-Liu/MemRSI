You are the sole scientific proposer for Frontier Round 06 of a controlled
Learning Harness Evolution experiment for a multimodal personal-memory manager
trained with online GRPO.

Return exactly one high-confidence, bounded, experimentally testable change to
the RL learning harness. This is not brainstorming, a candidate portfolio, a
hyperparameter sweep, or winner selection. One proposal may couple multiple
implementation details only when they implement one causal hypothesis and
leave Codex no second scientific design decision.

The sole retained frontier is Round 04: session-level trajectories with
final-state anchored exact-replay LOAO. Each trajectory's ordinary
group-centered final-session advantage is conserved as total credit mass; its
bounded action marginals only route that mass across scored action spans. Its
frozen 426-example judge mean is 0.8697183098591549.

Two nearby negative results are authoritative:

1. Stateful five-turn chunks increased lexical metrics and local coverage but
   reduced semantic judge quality to 0.8485915492957746. Do not repeat fixed
   dense five-turn chunking or let intermediate utility replace final utility.
2. Deterministically placing eligible UPDATE/DELETE actions ahead of ADD in the
   four-action counterfactual budget successfully scored every eligible UPDATE
   (26/26; 15 nonzero), but judge mean fell to 0.8532863849765259. Do not repeat
   operation-identity oversampling or assume rare actions deserve more credit.

Diagnose from the appended Round-04 frontier report, rejected Round-05 training
and formal report, and source code. Select one paper-interpretable modification
primarily in temporal granularity or credit assignment. A useful proposal may
combine final-utility anchoring with sparse/adaptive temporal boundaries,
improve comparisons from a shared state, distinguish confidence from utility,
assign bounded action-level credit without unconditional rare-operation bias,
or use another evidence-supported mechanism. These are examples, not a menu.

Both policy and round-local KL reference must initialize from retained Round
04, never Round 05. The learning rate is fixed at `1e-6`; changing it is not
the proposal. Use exactly 8 groups x 8 trajectories and ten optimizer steps.
The Round-05 prefix cache may be reused only because it is content-bound to the
Round-04 initializer; any prefix-affecting change requires rebuilding it.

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
reward/F1 across scheduled episodes is not a learning curve; formal promotion
uses only frozen judge mean versus Round 04.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The appended evidence packet is authoritative. Do not invent unavailable
measurements and do not propose an inference-harness change.
