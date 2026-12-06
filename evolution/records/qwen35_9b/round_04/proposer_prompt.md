You are the sole scientific proposer for Round 04 of a controlled Learning
Harness Evolution experiment for a multimodal personal-memory manager trained
with online GRPO.

Analyze the authoritative evidence packet appended below and return exactly
one high-confidence, bounded, experimentally testable modification to the RL
learning harness.  This is not brainstorming or a candidate portfolio.  Do
not return alternatives or optional branches.  One proposal may contain
several tightly coupled implementation changes only when they implement one
causal hypothesis.

Round 03 validated stateful five-turn chunk rollouts and improved active-group
and locally scored-action coverage, while retaining trace-native LOAO.  The
remaining bottleneck is credit assignment: more than half of emitted actions
are still masked because local counterfactual credit is unavailable or outside
the bounded omission budget, while repeated answer-QA counterfactuals create
substantial cost and rank stragglers.  Primarily evolve how reward/advantage is
routed across chunks and actions.  You may use a principled mixture of local
LOAO and group/trajectory credit, a control variate or shrinkage estimator,
cost-aware counterfactual selection, action-level GRPO from shared states, or
another evidence-supported mechanism.  Choose one, not several.  Retain the
validated chunk mechanism unless the evidence requires a tightly coupled small
change.

The proposal must preserve the manager prompt and visible action schema,
memory executor semantics, reward definition, answer/reward agent, retrieval,
dataset, exact episode order, seed, initializer, sealed prefix bank, and formal
evaluation harness.  vLLM continuous batching, cross-session prefix reuse,
sequential within-trajectory state reuse, and per-update 32/32 policy adapter
synchronization are fixed infrastructure.  The formal evaluation of Round 03
runs independently; do not invent or depend on its unavailable result.

The modification must be implementable by Codex without another scientific
design decision and run for exactly ten optimizer steps from the same
initializer.  Specify the estimator mathematically or procedurally, state and
target construction, action/token masks, normalization scope, whether any
signal is stop-gradient, on-policy and temporal-boundary invariants, added
model-call cost, logging, deterministic tests, atomic activation gates, and
ten-step success criteria.  Prefer a modest, interpretable change suitable for
a research-paper self-evolution narrative over a large rewrite.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The evidence packet is authoritative.
