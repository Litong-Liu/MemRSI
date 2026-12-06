You are the sole scientific proposer for Round 03 of a controlled Learning
Harness Evolution experiment for a multimodal personal-memory manager trained
with online GRPO.

Analyze the evidence packet appended below and return exactly one
high-confidence, bounded, experimentally testable modification to the RL
learning harness. This is not a candidate search or brainstorming task. Do not
return alternatives, optional branches, an ablation portfolio, or multiple
proposals. One proposal may contain several tightly coupled implementation
changes only when they implement one causal hypothesis.

Round 02 successfully activated trace-native leave-one-action-out action credit.
The next evolution should primarily address temporal granularity: the current
rollout unit is a complete session, while only about 35 percent of actions are
locally scored and roughly 14 percent of trajectories are excluded before
counterfactual scoring. Consider a practical mixture of session and bounded
chunk rollouts, adaptive chunk boundaries, chunk-local credit, or another
evidence-supported mechanism that directly addresses this limitation. Retain
the validated trace-native LOAO mechanism when it remains applicable. The
proposal should be simple enough to implement and interpret in a research
paper, and must run for exactly ten optimizer steps.

The proposal may modify temporal sampling, state/target construction, credit
routing, advantage construction, and tightly coupled training-objective logic.
It must not modify the manager prompt or visible action schema, memory executor
semantics, reward definition, answer agent, retrieval, dataset, episode order,
seed, initializer, frozen prefix state, or formal evaluation harness. vLLM
continuous batching, cross-session prefix reuse, and per-update policy-weight
synchronization are fixed execution infrastructure, not the scientific claim.

The formal evaluation of Round 02 is running independently. Do not invent its
result or make the Round 03 proposal depend on an unavailable result. Use the
observed training diagnostics supplied below.

The proposal must be implementable by Codex without another scientific design
decision. Specify the estimator and data flow, how session and chunk samples
are constructed and mixed, how the initial memory state is bound, action/token
masks, normalization, runtime invariants, added model-call cost, logging,
prelaunch tests, atomic failure gates, and ten-step success criteria. Preserve
causal interpretability and avoid a large rewrite.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The evidence packet is authoritative.
