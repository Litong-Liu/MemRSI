Produce the sole final Round-10 Learning Harness Evolution proposal. Earlier
drafts were scientifically rejected identities and are not candidates. Use the
appended measured diagnostics, retained Round-09 report, and scorer/router
source to derive exactly one new, high-coverage credit-assignment mechanism.

Do not propose fixed action/turn windows, chunks, UPDATE/DELETE-only behavior,
segment-density mass, broad uniform shrinkage, tuning the Round-09 coefficient,
or any renamed Round-09 routing. Do not invent measurements. The current
counterfactual scorer already computes per-QA full and ablated F1 values before
collapsing them to one scalar; using those values adds zero calls. This is an
available signal, not a required formula. If you use it, specify the exact
parameter-free statistic, its stop-gradient role, composition with Round-09,
and deterministic behavior for one QA, zero deltas, inconsistent signs, and
numerical ties.

The mechanism must preserve the retained Round-09 hard support mask, `None`
mask for unscored actions, final-session utility anchor, exact segment and
trajectory mass conservation, and small/tie/single-support semantics unless a
strictly more causal estimator is fully justified. It must affect a meaningful
fraction of the observed training distribution, be implementable without an
experimenter choice, and have fail-closed activation diagnostics.

Keep the retained Round-09 policy and round-local KL reference, LR <= `1e-6`,
the exact 8 groups x 8 trajectories x 10 steps schedule, frozen seed/data and
reward, vLLM synchronization, and an R9-bound exact-80 prefix rebuilt with
vLLM. Formal inference/evaluation stays frozen. Retention requires judge mean
strictly above `0.8802816901408451`.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.
