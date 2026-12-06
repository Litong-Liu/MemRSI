# Round 12 implementation reconciliation

## Status and authority

Qwen3.5-9B BF16 proposed one mechanism: canonical ordered-prefix deletion-path
credit over the existing Round-09 singleton-selected provenance components. The
frozen proposer artifact is
`artifacts/learning_harness_evolution_qwen_v1/round_12_frontier/proposer/qwen35_bf16_v4_reconciled_ordered_prefix_path/proposal.json`
with SHA-256
`fb2d4d3bb503fc6219de54617704f566451d50125e98420fe673761269080d0a`.

The proposer preserved several stale prose fields while keeping the sole causal
mechanism stable. This document is the binding Codex implementation
reconciliation. It does not introduce another mechanism or candidate. Where
the proposer prose conflicts with this document, this document is authoritative.

## Frozen parent and experiment

- Policy initialization and round-local KL reference are both the sole retained
  Round-09 adapter:
  `artifacts/learning_harness_evolution_qwen_v1/round_09_frontier/runs/frontier_r6_support_confined_variance_control_exact10_20261027T120134Z/runtime/training/step-10-final`,
  adapter SHA-256
  `fd457dadafce39f1ec2add8b692800b20fc2fd085bad19b5e9693476459892e8`.
- Round 10 and Round 11 are rejected evidence and can never be parents.
- Preserve session granularity, exact 10 optimizer steps, learning rate `1e-6`,
  eight groups by eight trajectories, seed 42, frozen data and schedule, frozen
  reward/scorer, frozen manager sampling and state transitions, the R9-bound
  exact-80 prefix cache, 56-GPU topology, and 32 TP1 vLLM rollout workers.
- Do not change rewards, resample the policy/manager, clip path scores, add
  sign-coherence/reliability suppression, or perturb weights after the exact
  Round-09 router.

## Sole Round-12 mechanism

At one session decision and QA channel, begin only with at most four actions
that the exact Round-09 singleton path already selected and fully scored. Form
the unchanged Round-11 transitive connected components: two actions connect
when their nonempty provenance-ID sets overlap or they address the same concrete
pre-decision target-memory index. Singleton or incomplete components are
untouched and retain exact Round-09 singleton scores.

For every completely eligible multi-action component
`C=(i_1,...,i_k)`, use existing executor/action-index order. For each action let
`E_i` be its already singleton-provenance-eligible QA-ID set and define once

`E_C = sorted(union_{i in C} E_i)`.

The full score and every prefix score must use exactly this fixed `E_C` and the
same frozen scorer. Starting from the exact pre-state, deterministically replay
the original full action batch. The unomitted replay must exactly reproduce the
sealed online bank. For `S_t={i_1,...,i_t}`, replay the batch while omitting all
and only actions in `S_t`; every other action and its order remain fixed. Each
prefix replay must be deterministic and executor-valid, but its counterfactual
bank need not equal the online final bank.

With full-episode normalization, define

`D_0 = 0`,

`D_t = (1/N_episode) * sum_{q in E_C}(F_full(q)-F_{-S_t}(q))`, and

`p_{i_t} = D_t-D_{t-1}`.

Replace exact-R9 singleton scores only for the completely scored component by
the detached path increments `p_i`. The only path conservation identity is
`sum_t p_{i_t}=D_k`, with absolute residual at most `1e-12`; there is no
conservation claim relative to the old singleton-score sum. Feed the complete
detached candidate score vector through the untouched exact Round-09 temporal
segmentation and support-confined variance-control router.

This is an order-dependent fixed-action deletion-path attribution heuristic.
It is not a Shapley value, symmetric causal-interaction estimate, proof of
complementarity, or policy-causal effect. Telescoping does not guarantee router
survival; the hypothesis is only that `p_i` may introduce non-affine within-
segment contrast, which the runtime gate must measure.

## Preflight, cache, budgets, and failure semantics

Preflight an entire component path before scoring or changing any component
score. Across all selected components per rollout:

- additional ordered-prefix scorer calls: at most 4;
- additional ordered-prefix answer-QA evaluations: at most 64;
- worst-case total including existing singleton work: at most 8 scorer calls
  and 80 answer-QA evaluations.

Insufficient scorer-call or answer-QA budget permits only whole-component
exact-R9 fallback. Partial path scoring or partial application is forbidden.
Replay, action/QA alignment, fixed-support, determinism, nonfinite value, cache
identity, or cache collision failures are structural and abort the global step
before any optimizer update; they never fall back.

Each cached prefix score binds and validates the complete canonical trace hash,
ordered full component, ordered omission prefix, QA channel, exact sorted
`E_C` QA IDs, and exact scorer identity/version. The implementation must reject
a collision or payload mismatch.

All `D_t`, `p_i`, fixed-support QA deltas, components, prefixes, masks, and
diagnostics are stop-gradient metadata.

## Fail-closed activation and update invariants

Before every optimizer update, one global collective must prove that on the
same rollout and same logical segment all three conditions hold:

1. at least one completely scored ordered-prefix component exists;
2. the centered within-segment candidate score contrast differs from exact-R9
   singleton contrast by more than `1e-6` for an action; and
3. an independently routed exact-R9 singleton baseline and candidate have a
   final routed action-weight difference greater than `1e-6`.

`D_k != 0` alone does not activate the mechanism. Gate failure clears gradients,
writes an abort receipt, and terminates before `optimizer.step()`; it must not
silently execute an exact-R9 update.

Every rank must additionally verify before update:

- candidate and baseline structural `None` masks are exactly identical;
- candidate weights are exactly zero outside candidate final directional
  support, and baseline weights are exactly zero outside baseline final
  directional support;
- every path telescoping residual is at most `1e-12`;
- both candidate and baseline segment/trajectory mass residuals are at most
  `1e-4`;
- token-mass residual is at most `1e-8`;
- zero trace failures and complete budget compliance;
- all metadata is detached and all scores and gradients are finite; and
- all ranks make one identical global proceed/abort decision.

After every successful update, including optimizer step 10, synchronize the
new adapter to and receive acknowledgements from all 32 vLLM rollout workers.

## Required tests and receipts

Deterministic and randomized tests must cover ordered components and prefixes,
fixed `E_C`, valid full and prefix replay, telescoping, full cache identity and
collision rejection, whole-component budget fallback, each structural abort,
same-rollout/same-logical-segment activation, independent exact-R9 routing,
structural `None` masks, each route's own hard-zero support, both mass residuals,
token residual, detached metadata, finite scores/gradients, global collective
agreement, and step-10 32/32 synchronization.

Per-step logs and failure receipts must include ordered components/prefixes,
exact `E_C` IDs/hash, `D_t`, `p_i`, telescoping residual, trace/scorer/cache
identity, calls and QA counts, budget/fallback reason, structural failures,
linked rollout/segment activation evidence, centered contrast delta, independent
R9 routed-weight delta, masks/support-zero checks, candidate/baseline mass and
token residuals, finite-score/gradient checks, collective decision, optimizer
step status, and adapter-sync acknowledgements.

## Promotion and succession

Training rewards and lexical metrics are diagnostic only. Promotion is decided
only by frozen 426-example formal evaluation: Round 12 must have judge mean
strictly greater than the Round-09 value `0.8802816901408451`. If promoted,
Round 13 may initialize and take its KL reference from the exact retained
Round-12 checkpoint. If Round 12 aborts, fails, ties, or regresses, Round 09
remains the sole frontier and parent.
