# Round 11 implementation reconciliation

The implementation preserves Round 09 as the policy/KL parent and routes the
new adjusted singleton vector through the exact Round-09 adaptive-segment,
support-confined router. Round 10 remains rejected and is not a parent.

The proposal's mode is implemented under the distinct historical-safe name
`final_state_anchored_loao_v1_with_provenance_coalition_interaction`.
Components are formed only among the at-most-four already selected, fully
scored singleton actions for one session decision and the current-QA channel.
Edges require either nonempty action-provenance overlap or the same nonempty
concrete pre-decision target index. Connected components are deterministic and
transitive; singleton components are untouched.

For each multi-action component, canonical full replay from the exact pre-state
must reproduce the sealed online bank. The multi-action omission is also
replayed from that exact pre-state and must be deterministic and executor-valid,
but it is a counterfactual and is not required to equal the online bank. Cache
keys bind the complete trace identity/hash, sorted action indices, QA channel,
and exact QA indices.

The detached statistic is `h_C = m_C - sum_i(m_i)`, followed by the symmetric
routing heuristic `m_i* = m_i + h_C / |C|`, without post-adjustment clipping.
This measures provenance-restricted joint-vs-singleton nonadditivity. Its sign
is not interpreted as complementarity under the omission convention, and it is
not claimed to be a pure causal interaction or Shapley value. Only the adjusted
component score sum is conserved to `m_C`; the retained Round-09 router
separately conserves policy-advantage mass per segment and trajectory.

The singleton budget remains four scorer calls and 16 answer-QAs per rollout.
Coalitions have a separate cap of two unique component scorer calls and 16
answer-QAs per rollout, for a worst case of six scorer calls and 32 answer-QA
evaluations total. A component that cannot fit fully in the coalition QA budget
uses exact Round-09 singleton scores for the entire component. No partial
adjustment is permitted. Structural replay, alignment, cache, or nonfinite
failures are not budget fallbacks and fail the optimizer-step contract.

Before every optimizer update, the global activation receipt requires an
effective component and trajectory, plus an actual final routed action-weight
difference from an independently routed exact Round-09 baseline greater than
`1e-6`. It also requires identical structural `None` masks, exact off-support
zeros, component conservation, segment/trajectory conservation within `1e-4`,
token-mass conservation, zero trace-processing failures, stop-gradient
metadata, and finite gradient norms. Failure aborts before the update; there is
no silent whole-step Round-09 fallback. Directional support and routed weights
may change even though structural masks are identical.

The formal launcher forwards the separate
`LOAO_MAX_COALITION_ANSWER_QA_CALLS_PER_ROLLOUT=16` contract end-to-end and
retains 32-of-32 vLLM adapter synchronization after every optimizer update,
including the final step-10 adapter SHA receipt.
