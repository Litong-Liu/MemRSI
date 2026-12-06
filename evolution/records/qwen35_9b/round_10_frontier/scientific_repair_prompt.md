You are mechanically repairing the one Round-10 Learning Harness Evolution
proposal after a failed scientific validation. Return one repaired proposal,
not a portfolio and not a second candidate. The original proposal, validation
report, retained Round-09 analysis and implementation, and current source are
appended below.

The repair must resolve every blocking issue in the validation report. Its
causal mechanism must be observably different from retained Round 09, directly
implementable by Codex, and experimentally attributable after ten steps. Do
not claim a measured bottleneck contradicted by the evidence. Keep policy and
round-local KL initialization at Round 09, learning rate at or below `1e-6`,
the fixed 8 x 8 x 10 schedule, vLLM synchronization, unchanged reward, and
unchanged formal inference/evaluation.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.
