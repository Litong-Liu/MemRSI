Mechanically finalize the sole Round-10 per-QA sign-consistency proposal. Do
not introduce another hypothesis. Correct its contradicted reliability formula
and return one complete JSON proposal.

Use this exact parameter-free reliability for each already-scored action:

`rho_i = abs(sum_q delta_iq) / sum_q abs(delta_iq)` when the denominator is
positive, and `rho_i = 0` when every per-QA delta is zero.

Thus a single nonzero QA has reliability 1, perfectly agreeing signs have 1,
balanced opposite signs approach 0, and the statistic is scale invariant. Do
not use the old run's mean absolute marginal, an alpha, a threshold, or a new
hyperparameter.

Compose reliability with the retained Round-09 directional routing only after
Round-09 has selected sign-matched support `D`: replace each directional value
`d_i` by `d_i * rho_i` in the directional component, retain Round-09's
support-uniform variance-control component and coefficient unchanged, and
renormalize the reliability-weighted directional component over `D`. If its
sum is numerically zero, fall back to the exact unmodified Round-09 weights for
that segment. Keep exact Round-09 behavior for small-set, tie, zero-advantage,
and single-support paths. Preserve exact hard zero outside `D`, `None` for
unscored actions, and segment/trajectory mass conservation.

The per-QA delta vector is computed from the same existing full and ablated
scorer responses and is stop-gradient metadata. Persist it through the
counterfactual result/diagnostic row into the router with strict alignment and
finite-value checks. This adds zero model/scorer calls. Log reliability,
activation, pre/post directional distribution, conservation, and zero-mask
residuals. Fail closed before each optimizer update unless at least one segment
and trajectory was effectively changed relative to Round 09.

All experiment controls remain as previously specified: retained Round-09
policy and KL reference, LR <= `1e-6`, R9-bound exact-80 vLLM prefix rebuild,
8 x 8 x 10 schedule, and frozen formal evaluation with strict judge-mean
retention above `0.8802816901408451`.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.
