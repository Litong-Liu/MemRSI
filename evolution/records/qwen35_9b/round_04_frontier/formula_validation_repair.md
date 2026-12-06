# Formula validation failure: finalize the same conserved-credit proposal

Preserve the single proposal **Session-Level Final-State Anchored Action
Credit**, its session granularity, its final-state LOAO comparisons, and its
core distinction from Round 02: the final-session group-centered trajectory
advantage is a conserved total mass, while LOAO marginals only route that mass
among action-token spans.  Do not introduce another proposal.

The current output is scientifically distinct but not yet directly
implementable.  It says the routing function "normalizes positive, negative,
zero, and missing marginals" without defining the function.  Return the full
required JSON again and repair only this missing estimator specification.

Inside `algorithm` and `implementation_plan`, define exactly one deterministic
formula with named symbols for each trajectory's group advantage, eligible
actions, and final-state LOAO marginal.  It must explicitly specify:

- how valid marginals are centered/scaled or converted to nonnegative routing
  weights;
- how the sign of a positive or negative group advantage changes which actions
  receive more magnitude;
- every temperature, clip, epsilon, mixture coefficient, or other constant as
  a fixed numeric value;
- the exact fallback for zero group advantage, no valid marginal, one eligible
  action, tied marginals, and partially missing marginals;
- whether unscored strict actions are masked or receive fallback mass;
- stop-gradient boundaries;
- a numerical conservation equation and tolerance;
- the normalization scope (per trajectory, not across unrelated sessions).

The rule must route each trajectory's conserved advantage exactly once, add no
model/scorer calls, and leave reward, prompt, executor, data, schedule, answer,
retrieval, and formal evaluation frozen.  Do not give options, ranges, or
alternatives, and do not leave Codex to choose a hyperparameter.

The current same-proposal JSON to repair is the validated artifact with SHA-256
`e602954ba96122ce780e67698cf9a70f84cd290878dd27fe303bfc01bec97ae4`.
