# Round 10 proposal scientific validation

The first mechanically valid JSON proposal (SHA-256
`b3e11c95d68973095d489f41bfa05fcf6f31b714aa9789657b5c5a60c3d4402b`)
is scientifically invalid and must not enter training.

## Blocking identity error

Its claimed change, "Segment-Level Support-Confined Variance Control", is
already the retained Round-09 algorithm. The current implementation first
turns each adaptive UPDATE/DELETE-delimited segment into one pseudo-rollout,
assigns equal mass over active segments, then iterates over each segment. Inside
that segment it reconstructs sign-matched support, computes
`pstdev(support_raw_marginals)`, computes `1/(1+dispersion)`, blends only within
that segment's support, and enforces exact zero outside support. See
`loao_action_credit.py` around lines 640--850. It never computes the Round-09
dispersion over an entire multi-segment trajectory. Therefore the proposal's
measured bottleneck and causal hypothesis are false, and the proposed main path
is an identity transformation.

## Blocking fallback regression

The proposal says to route uniformly over all scored actions when support size
is below two. Round 09 deliberately preserves the exact retained Round-06
small-set, tie, zero-advantage, and single-support behavior. Uniformizing all
scored actions would leak advantage outside directional support, repeating the
failure mode excluded after Round 08.

## Mechanical provenance errors

The proposal attempts to reuse an R6-bound prefix cache even though Round 10
must rebuild an R9-bound exact-80 cache. It also names a nonexistent raw-input
manifest and an R7 output directory. These are repairable details, but reinforce
that the proposal did not follow the supplied frontier state.

## Required repair

Repair the sole Round-10 proposal into one genuinely non-identity learning-
harness mechanism, based on the supplied measured record and actual code.
Preserve Round-09 support-confined routing as the retained baseline and do not
alter its hard-zero, small-set, tie, or conservation semantics unless the new
single causal mechanism explicitly supplies a stricter causal estimator.

The repair must change either temporal granularity or credit assignment in a
way not already present. It must state exactly how it uses available rollout,
operation-trace, marginal, segment, or QA signals; specify deterministic edge
cases; and remain bounded enough for an exact 10-step experiment. Do not merely
rename existing segment routing, tune Round-09's coefficient, change a
threshold/exponent, or propose several alternatives. Extra scorer calls are
permitted only if strictly bounded and justified. Policy initialization and KL
reference are both the retained Round-09 checkpoint, LR is at most `1e-6`, and
the content-bound exact-80 prefix must be rebuilt from Round 09 with vLLM.

Return the same exact 16-key JSON schema and one proposal only.

## Failed repair attempt

The first repair (SHA-256
`3df22ada16208ea03d73922bf18044c2f640b2d8e54f83b336cb5f75b7b4d119`)
repeated the invalid proposal almost verbatim, including the contradicted
session-level bottleneck and unsafe uniform fallback. It is also invalid. The
final Qwen repair must discard that false hypothesis rather than preserve it.

## Invalid fixed-window draft

The later "Temporal-Windowed Marginal Aggregation" draft (SHA-256
`c1f3c16cbf1b505bf0cc4be8e80358d2a576c114041c9ee7871f67a28c65b6d3`)
is also invalid. It chooses the last four scored actions, but the fixed
counterfactual budget already caps every Round-09 segment at four scored
actions. Across all ten steps, active-segment scored-action counts were
`{1: 33, 2: 63, 3: 86, 4: 315}` and no segment exceeded four. Thus the alleged
window is the whole segment in every observed case. Its alternate hard masking
would only discard retained support, and its long-segment bottleneck was
invented rather than measured.

## Per-QA proposal formula correction

The later per-QA proposal (SHA-256
`1973d480a425cfa9199cd311c86aceed7a970a163e47bbfa4a1a3dfc2a07e1c5`)
contains a valid new causal hypothesis but an invalid formula. Its
`mean(abs(delta_q))` statistic grows for equal positive and negative changes,
so it amplifies the exact sign-inconsistent actions the hypothesis intends to
downweight. The hard-coded inverse of the old run's mean absolute marginal is
also neither parameter free nor scale stable. The proposal must retain its
single per-QA sign-consistency hypothesis but correct these two mathematical
errors before implementation.
