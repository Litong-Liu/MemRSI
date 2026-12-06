Return one full JSON object with exactly the same top-level schema as the
supplied Round-12 v3 proposal. Repair only the following remaining contract
defects in that same ordered-prefix deletion-path proposal. Do not propose a
different mechanism, candidate, or portfolio, and output no prose outside JSON.

The v3 ordered-prefix formulas are authoritative and must remain unchanged:
`E_C=sorted(union_i E_i)`, `S_t={i_1,...,i_t}` in executor/action-index order,
`D_0=0`, `D_t=(1/N_episode) sum_{q in E_C}(F_full(q)-F_{-S_t}(q))`, and
`p_{i_t}=D_t-D_{t-1}` with `sum_t p_{i_t}=D_k`. Preserve exact Round-09 routing
after replacing scores only for completely scored multi-action components.

Make every one of these exact consistency repairs throughout all fields:

1. Remove the words and concepts `residual calculation`, `action-specific
   residual`, `adjusted score`, and `coalition_hash`. They are stale v1 terms.
   Use `path increment p_i`, `path score delta versus singleton`,
   `ordered_component_hash`, and `ordered_prefix_hash` instead. Detached
   metadata includes all `D_t`, `p_i`, fixed-support QA deltas, component/path
   descriptors, masks, and diagnostics.
2. Define the fixed support explicitly as
   `E_C=sorted(union_{i in C} E_i)`, where each `E_i` is that action's already
   singleton-provenance-eligible QA-ID set. Use the exact same `E_C` for full
   and every prefix score. Missing or changing support is a structural abort.
3. The cache identity must bind all of: complete canonical trace identity/hash,
   ordered full component, ordered omission prefix, QA channel, exact sorted
   `E_C` QA IDs, and exact scorer identity/version. Collision is a structural
   abort.
4. State costs without ambiguity: ordered paths add at most four scorer calls
   and 64 answer-QA evaluations per rollout; total including the existing
   singleton work is at most eight scorer calls and 80 answer-QA evaluations.
   The total is not the additional cost. Preflight a whole component; budget
   insufficiency permits whole-component exact-R9 fallback only.
5. Add all required invariants verbatim in substance: exact structural `None`
   masks; candidate and independently routed R9 baseline have exact hard zeros
   outside each route's own final directional support; telescoping residual
   <=1e-12; candidate and baseline segment/trajectory mass residual <=1e-4;
   token residual <=1e-8; full unomitted replay exactly matches sealed online
   bank; zero trace failures; complete-budget compliance; detached metadata;
   finite scores and gradients; one globally collective decision before every
   optimizer update; 32/32 adapter sync after every successful update including
   step 10. A valid deterministic prefix-omission replay need not match the
   online final bank.
6. Expand deterministic and randomized prelaunch tests to explicitly cover:
   ordered prefixes; fixed `E_C`; telescoping; cache identity and collision;
   complete-component budget fallback; structural aborts; full replay; valid
   prefix replay; same-rollout/same-logical-segment activation; independently
   routed exact-R9 comparison; structural None masks; each route's own hard-zero
   support; candidate/baseline mass and token residuals; detached metadata;
   finite scores and gradients; global collective decision; and step-10 32/32
   sync. Do not retain tests named residual or adjusted score.
7. The activation condition must explicitly require all three observations on
   the *same rollout and same logical segment*: a complete proposed component,
   centered within-segment path-score contrast delta >1e-6, and final routed
   action-weight delta >1e-6 versus an independently routed exact-R9 singleton
   baseline. `D_k != 0` is insufficient. Failure clears gradients, writes an
   abort receipt, and terminates before `optimizer.step()`; no silent R9 update.
8. State that the method is an order-dependent fixed-action deletion-path
   attribution heuristic, not Shapley value, symmetric causal interaction,
   proof of complementarity, or policy-causal effect.
9. Correct succession exactly: Round 12 initializes from and uses KL reference
   from sole frontier Round 09. Round 10 and Round 11 are rejected and never
   parents. If and only if Round 12 strictly beats Round 09 on frozen 426-example
   judge mean, Round 12 is retained and Round 13 may inherit Round 12; otherwise
   Round 09 remains the parent. Never say `Round-12 will inherit Round-09` or
   that Round 12 becomes its own next parent. Do not promise a future change of
   path ordering or temporal segmentation.
10. Preserve session granularity, exact ten steps, LR 1e-6, 8x8 trajectories,
    frozen data/schedule/seed/reward/prefix binding/topology, vLLM rollout sync,
    frozen formal evaluation, and no reward/clipping/resampling/sign-coherence/
    post-router changes.
11. Treat router survival as a hypothesis, not a consequence of telescoping.
    Telescoping conserves `D_k` but does not prove that centered contrasts or
    routed weights change. Say the path increments *may* create non-affine
    action-specific contrasts, and require the linked runtime activation gate
    to measure whether they actually survive the router.

Before answering, scan every string in the JSON for contradictions with these
requirements. This is one Qwen-proposed mechanism being reconciled, not a new
scientific proposal.
