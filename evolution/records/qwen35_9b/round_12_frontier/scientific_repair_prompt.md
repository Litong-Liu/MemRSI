Repair the supplied Round-12 draft into the same single causal proposal. Do not
introduce an alternative mechanism or a portfolio. The draft is mechanically
valid JSON but scientifically invalid as written for these mandatory reasons:

1. It calls the method a fixed-order path but independently omits exactly one
   action from the full batch for every action. That is the existing singleton
   intervention again, not a deletion path; `m_j^C` is not newly identified and
   `r_j=m_j^C-m_j` can be identically zero. Replace this with a true canonical
   ordered-prefix omission path from the exact pre-state.
2. For each complete component `C=(i_1,...,i_k)` in canonical executor/action
   index order, define one fixed QA support `E_C` as the sorted union of the
   already singleton-provenance-eligible QA IDs for all component actions. The
   exact same `E_C` must be scored at every path point. For
   `S_t={i_1,...,i_t}`, replay the original full action batch from the exact
   pre-state while omitting all and only actions in `S_t`, with every action not
   in `S_t` fixed. Require the full, unomitted replay to match the sealed online
   bank. Define `D_0=0` and, for `t>=1`,
   `D_t=(1/N_episode) sum_{q in E_C}(F_full(q)-F_{-S_t}(q))`. Replace component
   singleton scores by `p_{i_t}=D_t-D_{t-1}`. Then and only then
   `sum_t p_{i_t}=D_k` exactly (residual at most `1e-12`). Do not claim
   conservation to the old singleton sum.
3. Actions outside a fully and completely scored component retain exact
   Round-09 singleton scores. Never partially apply a path. Feed the resulting
   detached action-score vector through the untouched exact Round-09 router.
   No clipping and no post-router perturbation.
4. Canonical order must be the existing executor/action index order, not a sort
   involving set-valued provenance IDs. This is an order-dependent fixed-action
   deletion-path attribution heuristic. Explicitly disclaim Shapley value,
   symmetric causal interaction, proof of complementarity, and policy-causal
   effect.
5. Preflight a complete path before scoring. At most four selected actions total
   imply at most four unique extra prefix scorer calls per rollout. Since fixed
   `E_C` has at most 16 QAs, cap additional path answer-QA evaluations at 64 per
   rollout. Including existing singleton work, state the worst case as eight
   scorer calls and 80 answer-QA evaluations per rollout. Cache identity must
   bind the complete canonical trace identity/hash, ordered full component,
   ordered omission prefix, QA channel, and exact sorted `E_C` QA IDs.
6. Only insufficient path scorer/QA budget permits whole-component exact-R9
   fallback. Replay, alignment, cache identity/collision, missing fixed-QA
   support, nondeterminism, and nonfinite scores are structural failures and
   must abort the step before update; they are not fallback cases.
7. Gate failure must clear gradients, write an abort receipt, and terminate
   before `optimizer.step()`. Delete every statement that silently uses exact
   Round-09 behavior for the entire failed step.
8. The global gate must link all evidence on the same rollout and logical
   segment: at least one complete path component, action-specific centered
   within-segment score-contrast delta greater than `1e-6`, and actual final
   routed action-weight delta greater than `1e-6` versus an independently routed
   exact-R9 singleton baseline. Nonzero `D_k` alone is insufficient.
9. Require exact structural `None` masks; candidate and baseline exact hard
   zeros outside their own final directional support; path telescoping residual
   <=`1e-12`; candidate and baseline segment/trajectory mass residual
   <=`1e-4`; token residual <=`1e-8`; zero trace failures; complete-budget
   compliance; detached metadata; finite scores and gradients; one global
   collective decision before every update; and 32/32 adapter sync after every
   successful update including step 10.
10. Preserve exact Round-09 init and KL reference, session granularity, ten
    steps, LR `1e-6`, frozen data/schedule/seed/reward/prefix binding/topology,
    and the frozen formal evaluation. Round 10 and Round 11 remain rejected and
    can never become parents. If Round 12 is retained, the Round-12 checkpoint
    becomes the next parent; if it is rejected or aborts, Round 09 remains the
    parent. Correct the draft's erroneous “inherit Round-11 checkpoint” text.

Return one JSON object and no prose outside it, with exactly the same required
top-level schema as the draft. Preserve the high-level title/hypothesis but
replace every inconsistent formula, invariant, cost, fallback, gate, test, log,
risk, and next-round statement. This is a repair of one proposal, not a new
candidate.
