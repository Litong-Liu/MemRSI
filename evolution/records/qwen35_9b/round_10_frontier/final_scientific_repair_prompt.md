You are producing the sole final Round-10 Learning Harness Evolution proposal.
Two drafts were invalid because they exactly redescribed the retained Round-09
implementation despite an explicit correction. Invalid drafts are not
candidates. Discard their false causal hypothesis and derive one different,
scientifically valid mechanism from the retained analysis and code evidence.

Hard forbidden identity pattern: do not propose UPDATE/DELETE segmentation,
equal active-segment mass, per-segment sign-matched support, per-segment
`pstdev`, or `1/(1+dispersion)` as the new mechanism. Those are already Round
09. Do not change Round-09 small-set/tie/single-support cases to uniform credit,
do not tune a coefficient/threshold/exponent, and do not propose alternatives
or a sweep.

Propose exactly one non-identity change to temporal granularity or credit
assignment. It must name an actual measured limitation, give a fully specified
deterministic algorithm and edge cases, and state how it composes with retained
Round-09 routing. Prefer signals already available in the current rollout,
operation trace, per-action exact replay, counterfactual QA scoring, or group
statistics. A bounded additional counterfactual is allowed only if its causal
value and exact cost are stated. It must have enough potential activation to be
meaningful in ten steps; do not rely only on the rare multi-segment subset.

Keep one 10-step experiment: retained Round-09 policy and round-local KL
reference, LR <= `1e-6`, 8 groups x 8 trajectories, frozen seed/data/reward,
vLLM weight synchronization, and an R9-bound exact-80 prefix rebuilt with
vLLM. The formal inference/evaluation harness remains unchanged. Scheduled
reward is diagnostic; retention requires frozen 426-example judge mean strictly
above `0.8802816901408451`.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.
