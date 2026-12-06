# Round 05 implementation reconciliation

The Qwen-only proposer selected one scientific direction: allocate the existing
bounded counterfactual budget to rare state-modifying actions before ordinary
ADD actions. The raw structured proposal is preserved byte-for-byte in
`proposal.json`; its generated artifact SHA-256 is
`1c402e6c5093599bf693665496316447ed871aec9d449333af99571ecd40a9cb`.

The proposal contained two implementation-level contradictions rather than a
second scientific choice: it imposed UPDATE-before-DELETE without evidence,
and said that two UPDATE plus two ADD actions would select only two actions
under a budget of four. The contract-repair generation returned the same raw
proposal hash, so Codex resolves only those ambiguities while implementing the
single Qwen direction:

- Existing eligible candidates and their label-free evidence priority are
  unchanged.
- UPDATE and DELETE share one state-modifying stratum. Within that stratum,
  and within the ordinary stratum, ordering remains
  `(-selection_priority, action_index)`; operation type is not a tie-breaker.
- The state-modifying stratum is concatenated before the ordinary stratum and
  the first four candidates are taken. Remaining slots are filled by ADD.
- If no state-modifying candidate is eligible, selection is byte-for-byte the
  Round-04 evidence-priority path.
- QA-call truncation is applied after selection exactly as in Round 04, without
  backfill. Reward, final-state routing, conservation tolerance, rollout count,
  and scorer-call caps are unchanged.
- The atomic selector gate and operation distributions are logged for eligible,
  action-budget selected, actually scored, and nonzero-marginal actions.

This reconciliation is implementation, not proposal search: it introduces no
alternative strategy, hyperparameter, or additional model call.
