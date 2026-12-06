Repair the supplied Round-12 v2 JSON in place into one internally consistent
ordered-prefix deletion-path proposal. This is a final reconciliation of the
same mechanism, not a new proposal, candidate, or search branch. Return exactly
one JSON object with the identical top-level schema and no prose outside it.

The v2 `algorithm.path_decomposition`, `algorithm.scoring`, `algorithm.adjustment`,
and `algorithm.conservation` describe the intended mechanism. Preserve that
mechanism and reconcile every other field to it. In particular, delete all stale
v1 language about independently omitting one action, `m_j^C`, `r_j`, residual
calculation, and `m_j*=m_j+r_j`. These are incompatible with the ordered-prefix
path and must not appear anywhere, including implementation, tests, diagnostics,
risks, logs, invariants, or the next-round description.

The repaired proposal must satisfy every condition below:

1. Use only already-selected, fully singleton-scored Round-09 actions. Build the
   same deterministic Round-11 provenance-connected components using nonempty
   overlap of provenance IDs or the same concrete pre-decision target-memory
   index. Select at most four actions total. Singleton components and every
   action outside a fully scored multi-action component retain their exact
   Round-09 singleton score.
2. For each complete component `C=(i_1,...,i_k)`, preserve existing
   executor/action-index order. Define once
   `E_C = sorted(union_i E_i)`, where each `E_i` is that action's already
   singleton-provenance-eligible QA-ID set. Use this exact fixed `E_C` at every
   path point; never change QA support across prefixes.
3. Define `S_t={i_1,...,i_t}`. Starting from the exact pre-state, replay the
   original full action batch while omitting all and only actions in `S_t`, with
   every non-omitted action and ordering fixed. The unomitted full replay must
   exactly match the sealed online bank. A deterministic valid prefix-omission
   replay need not equal the online final bank.
4. Define `D_0=0` and
   `D_t=(1/N_episode) sum_{q in E_C}(F_full(q)-F_{-S_t}(q))` for `t>=1`.
   Replace the component's singleton scores by
   `p_{i_t}=D_t-D_{t-1}`. The only attribution conservation assertion is
   `sum_t p_{i_t}=D_k` with residual at most `1e-12`; do not conserve to the old
   singleton sum. Feed this detached score vector into the untouched exact
   Round-09 router. No clipping, reward changes, sign-coherence changes,
   resampling, or post-router perturbation.
5. Correct the bottleneck statement: Round-11 failed because allocating one
   coalition interaction value equally to every member adds a common within-
   component translation, which Round-09 within-segment centering removes. Do
   not claim that the scalar coalition interaction `h_C` itself is a vector in
   the router null space.
6. Preflight the entire component path. A maximum of four selected actions
   means at most four *additional* unique prefix scorer calls and at most 64
   *additional* answer-QA evaluations per rollout (`|E_C|<=16`). State the
   worst-case total, including existing singleton scoring, as eight scorer calls
   and 80 answer-QA evaluations. Do not call eight/80 the additional cost.
7. Cache identity must bind the full canonical trace identity/hash, ordered full
   component, ordered omission prefix, QA channel, exact sorted `E_C` IDs, and
   scorer identity/version. Detect collisions rather than accepting them.
8. Only insufficient path scorer-call or QA budget permits whole-component exact
   Round-09 fallback. Never partially score/apply a path. Replay, alignment,
   cache-identity/collision, fixed-QA support, nondeterminism, and nonfinite
   failures are structural and abort the step before update.
9. The runtime activation gate must link evidence on the same rollout *and the
   same logical segment*: at least one complete path component; action-specific
   centered within-segment score-contrast delta greater than `1e-6`; and actual
   final routed action-weight delta greater than `1e-6` versus an independently
   routed exact-R9 singleton baseline. `D_k != 0` alone is insufficient. On
   failure, clear gradients, write an abort receipt, and terminate before
   `optimizer.step()`; never silently run an exact-R9 update.
10. Require exact structural `None` masks; candidate and baseline exact hard
    zeros outside each one's own final directional support; path telescoping
    residual <=`1e-12`; candidate and baseline segment/trajectory mass residual
    <=`1e-4`; token residual <=`1e-8`; zero trace failures; complete-budget
    compliance; detached metadata; finite scores and gradients; one global
    collective decision before every update; and 32/32 rollout-worker adapter
    sync after every successful optimizer update including step 10.
11. Tests and logs must exercise and name ordered prefixes, fixed `E_C`,
    telescoping, cache identity, full-component fallback, structural abort,
    same-rollout/same-segment activation, independently routed R9 comparison,
    masks, hard-zero support, mass/token residuals, finite gradients, the global
    collective, and step-10 sync. Remove all stale single-action/residual tests.
12. State the scientific scope honestly: this is an order-dependent fixed-action
    deletion-path attribution heuristic, not a Shapley value, symmetric causal
    interaction estimate, proof of complementarity, or policy-causal effect.
13. Round-12 initialization and KL reference are the sole Round-09 frontier.
    Preserve exact session granularity, ten training steps, LR `1e-6`, frozen
    data/schedule/seed/reward/prefix binding/topology, and frozen formal eval.
    Round 10 and Round 11 remain rejected and can never be parents. Only if
    Round 12 passes frozen formal promotion may Round 13 inherit its checkpoint;
    otherwise Round 09 remains the parent. Do not say Round 12 inherits itself,
    and do not describe a speculative change of ordering or segmentation as
    already accepted.

Before returning JSON, internally verify that no field contradicts the formulas
or budgets above. Preserve the high-level Round-12 hypothesis, but make the
proposal title, measured bottleneck, algorithm, implementation plan, costs,
gates, invariants, tests, logging, risks, frozen contract, and succession all
describe this one and only one ordered-prefix path mechanism.
