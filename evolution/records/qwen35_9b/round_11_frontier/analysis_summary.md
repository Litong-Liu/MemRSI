# Frontier Round 11 analysis

## Decision

Round 11 attempted global optimizer step 1 from the retained Round-09
frontier, but its required pre-update activation contract failed. The run
aborted before `optimizer.step()` (`optimizer_step_applied=false`, completed
global step `0`), so no Round-11 candidate checkpoint exists and no formal
evaluation was run. Round 11 is **rejected** and is not eligible to become a
parent. Round 09 remains the sole frontier and the only valid policy
initializer and KL reference for Round 12.

- Training attempt:
  `frontier_r9_provenance_coalition_interaction_exact10_20261027T165657Z`
- Activation receipt:
  `artifacts/learning_harness_evolution_qwen_v1/round_11_frontier/runs/frontier_r9_provenance_coalition_interaction_exact10_20261027T165657Z/runtime/training/loao_activation_gate_failure.json`
- Receipt SHA-256:
  `0c5e3bc749e8c3b2fe64f73b8ef0e76647858395d9355c700323c1b44e4b7d09`
- Status: `ABORTED_BEFORE_OPTIMIZER_STEP`
- Attempted / completed global step: `1` / `0`
- Optimizer step applied: `false`

The raw run and receipt are preserved unchanged.

## Exact activation result

The only failed check was
`coalition_final_routed_weight_changed_vs_round09`. The contract required an
actual final routed-weight difference strictly greater than `1e-6`; the
observed maximum was `1.3322676295501878e-15`. Consequently, zero action
weights and zero trajectories differed from exact Round 09 after final
routing.

| activation quantity | receipt value |
|---|---:|
| groups / active groups | 8 / 8 |
| active-group fraction | 1.0 |
| total / scored / routed actions | 345 / 173 / 173 |
| scored and routed action fraction | 0.5014492753623189 |
| credit pairs | 173 |
| admitted / reconstructed / online-matched traces | 50 / 50 / 50 |
| trace-processing failures | 0 |
| support-confined evaluated / eligible / effective segments | 53 / 20 / 18 |
| support-confined effective trajectories | 18 |
| coalition effective components / trajectories | 43 / 43 |
| coalition changed action weights / trajectories vs R9 | 0 / 0 |
| maximum final routed-weight difference vs R9 | 1.3322676295501878e-15 |
| required exclusive difference threshold | 1e-6 |
| coalition scorer / answer-QA calls | 44 / 177 |
| coalition budget rollouts | 64 |
| fallback actions | 0 |
| reward mean across groups | 0.557045928350438 |
| KL per token across groups | 0.0001809561816424013 |
| policy-gradient absolute advantage mass | 37.326709143817425 |
| gradient norm (all eight policy ranks) | 0.15997172892093658 |
| maximum token-mass residual | 1.1102230246251565e-16 |
| maximum component-score residual | 1.1102230246251565e-16 |
| maximum candidate segment-mass residual | 4.440892098500626e-16 |
| maximum R9 segment-mass residual | 2.220446049250313e-16 |
| maximum R9 hard-zero-mask residual | 0.0 |

All other receipt checks passed: group/action/credit activation, trace
reconstruction, finite gradients, token-mass conservation, Round-09 mask and
off-support-zero equality, stop-gradient metadata, component/candidate/R9 mass
conservation, and scorer and answer-QA budgets.

## Failure cause

The coalition mechanism was active at the adjusted-score level: 43 components
from 43 trajectories exceeded its score-level effectiveness epsilon. In this
attempted step-1 batch, however, those symmetric component adjustments did not
survive the retained exact-R9 router. Its final policy weights were identical
to the exact-R9 baseline up to floating-point noise. The pre-update gate
therefore failed closed exactly as designed.

This is a mechanism-activation failure, not a replay, alignment, budget,
finite-gradient, mass-conservation, or synchronization failure. Because the
optimizer was never called, there is no partially trained Round-11 policy to
retain or evaluate.

## Disposition and next round

Round 11 is rejected before training and formal evaluation. It must not be
used as a parent. Round 12 must initialize from and regularize against retained
Round 09. The Round-11 run may be used only as diagnostic evidence that a
future coalition-credit proposal must induce a final routed-weight change that
survives the retained router; the frozen reward and formal evaluation harness
remain unchanged, and the learning-rate cap remains `1e-6`.
