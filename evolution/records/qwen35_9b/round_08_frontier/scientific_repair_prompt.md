You are repairing the sole Round-08 Learning Harness Evolution proposal. Do
not brainstorm, introduce another proposal, or change its causal hypothesis.
The retained hypothesis is confidence-aware shrinkage of noisy fine-grained
action credit while preserving final-session utility.

The original `sqrt(n_s)` segment-mass formula is invalid: relative to linear
mass it increases sparse segments' relative share, it repeats the rejected
Round-07 segment-density family, and it can activate on only 7/640 observed
trajectories. Correct the same proposal into one operationally exact
confidence-aware estimator that activates on ordinary single-segment scored
trajectories as well.

The correction must retain Round-06 adaptive UPDATE/DELETE boundaries and
equal detached trajectory-advantage mass across active segments. Within every
active segment, define a deterministic conservative shrinkage of directional
LOAO action-credit deviations toward a baseline using only already available
trace coverage; specify the exact confidence formula, baseline, masks, and
edge cases. The convex construction must exactly conserve the segment and
trajectory advantage mass, keep unscored actions masked, and add zero model or
scorer calls. It must log how broadly shrinkage activates and pre/post
dispersion. Choose one formula with fixed constants; do not return options,
sweeps, or leave Codex a scientific choice.

Policy initialization and round-local KL reference remain retained Round 06.
Keep session-level online policy generation, reward, counterfactual selection,
manager prompt/schema, state transitions, frozen data/schedule/seed, vLLM
on-policy synchronization, formal GME Top-10 evidence answer harness, and
frozen judge unchanged. Learning rate is at most `1e-6`; changing it is not the
proposal. Training is exactly ten steps, 8 groups x 8 trajectories.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The appended original proposal, validation report, retained-frontier report,
rejected-candidate report, and router source are authoritative.
