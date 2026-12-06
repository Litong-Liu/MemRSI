You are the sole scientific proposer for Frontier Round 12 of a controlled
Learning Harness Evolution experiment for a multimodal personal-memory manager
trained with online GRPO.

Return exactly one high-confidence, bounded, experimentally testable change to
the RL learning harness. This is not brainstorming, a candidate portfolio, a
hyperparameter sweep, or winner selection. Several code sites may change only
when they jointly implement one causal hypothesis and leave Codex no second
scientific choice.

The sole retained frontier is Round 09. It uses session-level generation,
final-session utility anchoring, sparse UPDATE/DELETE temporal boundaries,
equal mass across active segments, directional exact-replay LOAO routing, and
parameter-free variance control confined to sign-matched support. Its frozen
426-example metrics are judge mean `0.8802816901408451`, rounded judge
`0.9272300469483568`, token F1 `0.7241140795110435`, and exact match
`0.5610328638497653`. Policy initialization and the round-local KL reference
must both be the exact retained Round-09 adapter with SHA-256
`fd457dadafce39f1ec2add8b692800b20fc2fd085bad19b5e9693476459892e8`.

Round 10 is authoritative negative evidence, not a parent. Its per-QA
sign-coherence weighting was mechanically healthy but reduced frozen judge mean
to `0.8509389671361502`. Do not repeat sign-coherence/reliability suppression,
tune that formula, or use its checkpoint.

Round 11 is newer authoritative negative evidence and also is not a parent. It
attempted provenance-connected coalition interaction credit. For each component
it measured `h_C = m_C - sum_i(m_i)` and applied the symmetric adjustment
`m_i* = m_i + h_C/|C|` before the unchanged Round-09 router. The first global
step produced 43 effective components on 43 trajectories, 44 coalition scorer
calls, and 177 coalition answer-QA evaluations. Replay, budgets, finite
gradients, masks, hard zeros, and all mass-conservation checks passed. However,
zero final action weights and zero trajectories differed from exact Round 09;
the maximum routed-weight difference was only `1.3322676295501878e-15`, below
the exclusive `1e-6` gate. The run therefore aborted before optimizer step 1,
completed zero steps, wrote no candidate checkpoint, and left Round 09 intact.

This failure has a precise mathematical cause. Within a Round-09 logical
segment, adding the same scalar to every affected component score lies in the
router's translation null space: centering subtracts the shifted mean, the
standard deviation is unchanged, and both directional support and
support-dispersion mixing remain identical. Nonzero upstream interaction is
therefore insufficient; the proposed credit must create bounded action-specific
within-segment contrast that can survive the retained router. Do not weaken or
remove the downstream activation gate merely to make a proposal run.

Propose exactly one conservative credit-assignment mechanism that repairs this
measured null-space failure. A canonical fixed-order deletion/path decomposition
over a coalition is an allowed example, not a phrase to repeat without fully
specifying it. If using a path, define the exact pre-state, action order,
omission prefixes, fixed QA support shared by every prefix, full-episode
normalization, telescoping increments, treatment of actions outside a complete
component, cache identity, and why the resulting action-specific vector is not
just another component-wide affine shift. State clearly that any fixed-order
decomposition is path-dependent and is not Shapley value, a symmetric causal
interaction, proof of complementarity, or a policy-causal effect.

The proposal must feed its detached action scores through the untouched exact
Round-09 temporal segmentation and support-confined router. It must not alter
reward, manager prompt/action schema, executor/state semantics, answer/reward
model, GME service, dataset, model architecture, inference, retrieval,
answer-read, or formal evaluation. It must not add post-router perturbations,
clip adjusted scores, resample the policy/manager, or make a pure
learning-rate/batch-size change. The historical rejected mechanisms—fixed
five-turn chunks, scored-action-density segment mass, operation-label-priority
selection, and broad shrinkage outside directional support—remain forbidden.

Extra counterfactual answer-scorer work must be finite and preflighted per
rollout. Give exact worst-case scorer-call and answer-QA counts including the
existing singleton budget. Only whole-component budget insufficiency may fall
back to exact Round-09 singleton scores. Partial component/path credit is
forbidden. Replay, alignment, cache, missing-QA, and nonfinite failures must
abort before an optimizer update rather than silently fall back.

Define a linked, fail-closed activation gate before every update. At least one
same rollout and logical segment globally must contain a complete proposed
credit unit, an action-specific centered score-contrast change greater than
`1e-6`, and an actual final routed action-weight change greater than `1e-6`
versus an independently routed exact-Round-09 singleton baseline. A merely
nonzero upstream interaction/path total does not satisfy the gate. Also require
exact structural `None` masks, exact zeros outside each route's own final
directional support, the proposal's decomposition/conservation residual at most
`1e-12`, candidate and baseline segment/trajectory mass residual at most
`1e-4`, token-mass residual at most `1e-8`, exact canonical full replay,
zero trace failures, bounded budgets, stop-gradient metadata, finite scores and
gradient norms, and one globally consistent decision before `optimizer.step()`.
Failure must clear gradients, write an auditable receipt, and abort; no silent
whole-step Round-09 fallback.

Use exactly ten optimizer steps, 8 groups x 8 trajectories, session granularity,
the frozen schedule/data/seed/reward, learning rate exactly `1e-6`, vLLM
continuous batching, and synchronization of all 32 rollout workers after every
successful optimizer update including step 10. The content-bound exact-80
prefix cache may be reused only after its Round-09 initializer, schedule, data,
manager-state, source, and backend bindings validate exactly. Promotion still
requires frozen 426-example judge mean strictly above Round 09; training
reward/F1 is diagnostic only. Rejected Round-10 and Round-11 artifacts are
diagnostic evidence only and can never become parents.

Specify exact formulas, units, masks, normalization, stop-gradient boundaries,
conservation/on-policy invariants, edge cases, added cost, implementation sites,
deterministic and randomized tests, runtime logging, ten-step diagnostics, and
the next-round behavior if retained or rejected. Distinguish measured facts
from hypotheses and keep scientific claims restrained.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The appended evidence packet is authoritative. Do not invent measurements and
do not propose an inference-harness change.
