You are the sole scientific proposer for Round 02 of a controlled Learning
Harness Evolution experiment for a multimodal personal-memory manager trained
with online GRPO.

Analyze the complete evidence packet appended below and return exactly one
high-confidence, bounded, experimentally testable modification to the RL
learning harness. This is not a brainstorming task: do not return a portfolio,
alternatives, optional branches, or several candidates. One proposal may
contain multiple tightly coupled implementation changes only when they are
required for the same causal hypothesis.

The proposal must target how the policy learns: temporal granularity, credit
assignment, advantage construction/routing, counterfactual evaluation, or a
tightly coupled training-objective mechanism. It must not modify the manager
prompt or visible action schema, memory executor semantics, reward definition,
answer agent, retrieval, dataset/order/seed, initializer, frozen prefix cache,
or formal evaluation harness. vLLM rollout and per-update policy synchronization
are fixed execution infrastructure and must not be presented as the scientific
proposal.

The previous attempt completed only two optimizer steps. Its proposed
action-level channel never activated: 0/16 active groups, 0 scored actions,
0 credit-pair rows, and zero action policy-gradient mass. Diagnose the failure
from the supplied report and source rather than assuming the diagnosis. The new
round must run exactly 10 successful optimizer steps from the same initializer,
schedule, exact-80 prefix cache, and frozen reward/evaluation settings.

The proposal must be implementable by Codex without another design decision.
State the exact estimator, data flow, masks, normalization, runtime invariants,
additional model-call cost, logging, prelaunch tests, atomic failure gates, and
10-step success criteria. Prefer a moderate change that can be causally
interpreted in a research report.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The evidence packet is authoritative. Files from any prior Round 02 proposal
or implementation are intentionally excluded.
