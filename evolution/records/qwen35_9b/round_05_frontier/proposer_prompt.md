You are the sole scientific proposer for Frontier Round 05 of a controlled
Learning Harness Evolution experiment for a multimodal personal-memory manager
trained with online GRPO.

Return exactly one high-confidence, bounded, experimentally testable change to
the RL learning harness. This is not brainstorming, candidate search, an
ablation grid, or a proposal portfolio. One proposal may couple several
implementation details only when they realize one causal hypothesis. Codex
must be able to implement it without making a second scientific design choice.

The current retained frontier is Round 04. It starts from the prior Round-02
frontier and uses one session-level decision per trajectory. The ordinary
group-centered final-session advantage is conserved as the trajectory's total
action-credit mass; bounded final-state exact-replay LOAO marginals only route
that mass among eligible action-token spans. Round 04 improved the frozen
426-example Llama judge mean from 0.8591549295774648 to
0.8697183098591549 and is therefore retained. A rejected earlier candidate
used dense stateful five-turn chunks: it improved lexical metrics and local
credit coverage but reduced semantic judge quality. Do not repeat that recipe.

The next candidate must initialize both policy and its round-local KL
reference from retained Round 04, never from Round 02 or a rejected candidate.
Use the appended reports and source as authoritative evidence. The Round-04
exact-80 prefix bank must be greedily rebuilt and content-bound to the promoted
frontier before training; this is fixed execution hygiene, not the scientific
proposal.

Primarily reason about the intended research directions of temporal
granularity and credit assignment. Round 04 shows that final-utility anchoring
matters, but only 1,730/4,611 strict actions were scored, 511/640 trajectories
were eligible, and 99.27 percent of applied operations remained ADD. A useful
single proposal may introduce a sparse or adaptive intermediate boundary,
improve action comparison from a shared state, route credit to currently
unmeasured actions without inventing reward, combine final and intermediate
signals while conserving final utility, or choose another evidence-supported
mechanism. These are examples, not requirements. Select one causal approach.

Preserve the manager prompt and visible action schema, memory executor and
state-transition semantics, reward definition and weights, answer/reward
agent, retrieval, dataset, exact episode order, seed, and frozen formal
answer/evaluation harness. The scientific change may affect only the learning
harness: rollout temporal units, training-state/target construction, credit or
advantage assignment, action/token masking, and tightly coupled objective
logic. Do not modify answer-read, final GME Top-10 retrieval, evidence joining,
or formal prompts. Preserve vLLM continuous batching, cross-session prefix
construction, and on-policy rollout-weight synchronization after every
optimizer update. Keep 8 groups x 8 trajectories and exactly ten optimizer
steps.

The learning rate is fixed at `1e-6`; changing it is not the proposal. Added
policy, scorer, or counterfactual calls must be explicitly bounded and
justified. Prefer a paper-interpretable modification with a meaningful causal
claim over a broad rewrite.

Specify the estimator mathematically or procedurally, temporal state and target
construction, action/token masks, normalization scope, stop-gradient
boundaries, on-policy invariants, added cost, logging, deterministic
implementation checks, atomic runtime activation gates, ten-step diagnostic
criteria, and formal retention rule. Training-batch reward/F1 across different
scheduled episodes is not itself a learning curve. Formal promotion uses only
the frozen 426-example Llama judge mean against Round 04.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The evidence packet below is authoritative. Do not invent unavailable
measurements or propose a change to the manager inference harness.
