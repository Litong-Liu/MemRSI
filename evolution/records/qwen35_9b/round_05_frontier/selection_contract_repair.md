# Selection-contract validation failure: finalize the same proposal

Preserve the single proposal **Operation-Priority Deterministic
Counterfactual Allocation**, its session granularity, Round-04 final-state
anchored mass routing, unchanged reward, and zero-extra-call budget. Do not
introduce another proposal or change temporal granularity.

The scientific repair selected the correct causal mechanism but left two
implementation contradictions:

1. It orders UPDATE before DELETE even though the evidence supports only a
   shared state-modifying stratum, not an ordering between those operations.
2. Its test says a trajectory with two UPDATE and two ADD actions selects only
   the two UPDATE actions under a four-action budget, while the algorithm says
   remaining slots are filled with ADD actions.

The existing selector already constructs only label-free eligible candidates
(bank-changing, non-duplicate, non-NOOP, provenance-linked). Each candidate has
`operation`, an existing continuous `selection_priority` equal to summed
evidence share, and `action_index`. It sorts all candidates by
`(-selection_priority, action_index)` and takes at most four.

Repair the same proposal with this exact deterministic contract:

- Partition existing eligible candidates into one state-modifying stratum
  (`UPDATE` or `DELETE`) and one ordinary stratum (all remaining eligible
  operations, currently `ADD`; `NOOP` remains ineligible).
- Within each stratum preserve the existing order
  `(-selection_priority, action_index)`. Do not privilege UPDATE over DELETE.
- Concatenate state-modifying then ordinary candidates and take the first
  `max_ablations` entries. If no state-modifying candidate exists, the ordering
  must be bit-identical to Round 04. If more state-modifying candidates exist
  than the budget, keep the highest existing priorities with action index as
  the tie-break. Fill every remaining slot from the ordinary stratum.
- Preserve the existing answer-QA budget behavior after action selection; do
  not add backfilling or calls.
- A two-UPDATE/two-ADD example with budget four selects all four in stratum
  order; with budget two it selects both UPDATE candidates. A five-ADD example
  remains identical to Round 04 and selects its top four existing priorities.
- Keep `route_final_state_anchored_loao` unchanged. Unscored actions remain
  masked and the conserved advantage residual stays at most `1e-4`.
- Log eligible, budget-selected, actually scored, and nonzero-marginal counts
  by operation. The atomic selector gate is: no eligible state-modifying
  candidate may be skipped at the action-budget boundary while an ordinary
  candidate is selected, except when higher-priority state-modifying candidates
  already exhaust the budget. It must not require four selections when fewer
  than four candidates are eligible or the existing QA cap prevents scoring.

Return the same required one-object schema with one exact CLI mode and no
options or alternatives. This only makes the already selected proposal
directly implementable. The scientifically repaired proposal SHA-256 is
`1c402e6c5093599bf693665496316447ed871aec9d449333af99571ecd40a9cb`.
