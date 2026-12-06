You are the sole scientific proposer for the next frontier candidate in a
controlled Learning Harness Evolution experiment for a multimodal personal
memory manager trained with online GRPO.

Return exactly one high-confidence, bounded, experimentally testable change to
the RL learning harness.  This is not brainstorming, ablation enumeration, or
a proposal portfolio.  One proposal may couple several implementation details
only when they realize one causal hypothesis.  Codex must be able to implement
it without making a second scientific design decision.

The retained frontier is Round 02, whose session-level trace-native LOAO run
improved all frozen formal metrics.  A corrected continuation from that
frontier then used stateful five-turn chunks with chunk-boundary LOAO.  Its
internal credit coverage, training F1, formal token F1, and exact match all
improved, but its frozen Llama judge mean and rounded judge regressed; it was
therefore rejected.  The next candidate must initialize both policy and
round-local KL reference from retained Round 02, never from the rejected
candidate.  Use the appended reports and source as authoritative evidence.

Primarily reason about the two intended research directions: temporal
granularity and credit assignment.  The rejected result means that merely
creating more local chunk decisions or increasing counterfactual budgets is
not sufficient.  A useful proposal may, for example, anchor sparse local
decisions to session-level utility, mix session and action/chunk signals with a
well-defined estimator, select only causally important boundaries, reduce
redundant/noisy local actions, or construct action-level comparisons from the
same state.  These are examples, not requirements.  Choose the single approach
best supported by the evidence.

Preserve the manager prompt and visible action schema, memory executor and
state-transition semantics, reward definition and weights, answer/reward
agent, retrieval, dataset, exact episode order, seed, formal answer harness,
and frozen evaluation.  Preserve vLLM continuous batching, cross-session
prefix reuse, on-policy synchronization after every optimizer update, and the
fixed 8 groups x 8 trajectories topology.  The run is exactly ten optimizer
steps.  Learning rate must be positive and no greater than `2e-6`; changing the
learning rate is not the scientific proposal.  Added scorer/model calls must
be explicitly bounded and justified.

Specify the estimator mathematically or procedurally, temporal state and
target construction, action/token masks, normalization scope, stop-gradient
boundaries, on-policy invariants, added cost, logging, deterministic
implementation checks, atomic runtime activation gates, ten-step diagnostic
criteria, and what formal result would retain it.  Training-batch reward/F1
across different scheduled episodes is not itself a learning curve.  Formal
promotion uses only the frozen 426-example Llama judge mean against Round 02.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The evidence packet below is authoritative.  Do not invent unavailable
measurements, change the final answer/retrieval harness, or propose training
from the rejected checkpoint.
