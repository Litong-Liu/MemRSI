# Frontier Round 06 analysis

## Decision

Round 06 completed exactly ten optimizer steps from the retained Round-04
frontier and was evaluated with the unchanged 426-example MemGallery formal
harness. It is **retained** because the primary Llama-3.3 judge mean improved
from `0.8697183098591549` to `0.8720657276995305`. Round 06 is now the sole
frontier and is the policy initializer, round-local KL reference, and
diagnostic parent for the next evolution round.

- Training run:
  `frontier_r4_adaptive_boundaries_loao_exact10_20261027T060400Z`
- Parent and KL reference: Round-04 frontier, adapter SHA-256
  `e0c282cad3e66b8d8127475591316b46c16251c130e4db0e6a341e6fdb8f6eb2`
- Candidate adapter SHA-256:
  `5e7512413c66cd0e5d9c8243adb770fa7519793e6b5bcea27074c90d42d2a413`
- Learning rate: `1e-6`
- Fixed schedule SHA-256:
  `f04965840a4e4c6c6867c43799958c5695fb32b7031d826bdc955443a19641cd`
- Reused parent-bound exact-80 prefix SHA-256:
  `b1cebc3473986638fb3b3e5e755d7fb9d678e6e4d55abd6e213204a8519d8691`

## Scientific modification

The Qwen proposer diagnosed a mismatch between a single global routing pool
and sparse state-changing actions. Round 06 keeps the final-session detached
trajectory advantage as the sole utility target, but places deterministic
temporal boundaries after completed UPDATE and DELETE operations. If a
trajectory has multiple active segments, its fixed advantage mass is divided
equally across those segments and the retained Round-04 directional LOAO rule
routes each segment's share among measured action-token spans. Empty segments
and unscored actions remain masked. Per-segment and whole-trajectory advantage
mass are both conserved.

This is a credit-routing change only. It adds no policy rollout, answer,
scorer, or counterfactual call; evidence-priority counterfactual selection,
reward, session-level policy generation, optimizer, and inference harness all
remain unchanged. The rejected Round-05 operation-priority selector was not
reused.

## Ten-step training diagnostics

- Topology: 56 H200 GPUs: 32 rollout, 8 policy DDP, 8 BF16 scorer, and 8 GME.
- Per step: 8 GRPO groups x 8 trajectories; 640 trajectories total.
- Mean scheduled-batch reward / QA F1: `0.5502728` / `0.5958957`.
- Mean KL per token: `0.0001862044`.
- Mean gradient norm: `0.1480516`.
- Activation gates: 10/10 steps passed; 80/80 groups active.
- Counterfactual pairs: 1,700; trace-processing failures: 0.
- Maximum credit-conservation residual: `2.22e-16`.
- Applied operations: 5,831 ADD, 28 UPDATE, 6 DELETE, and 2 NOOP.
- Adaptive router: 498 logical segments, 493 active segments, 23
  state-modifying boundaries, and 21 trajectories containing a
  state-modifying operation.
- Seven of 640 trajectories had multiple active segments. Five
  state-modifying actions were scored and four received nonzero routed credit.

All 32 vLLM rollout workers acknowledged the latest adapter after every
optimizer update, so rollout generation remained on-policy. The adaptive
change activated sparsely and did not destabilize the retained estimator.

## Frozen formal evaluation

The formal run rebuilt all four test-conversation banks, used GME cosine
Top-10 retrieval with merged original-round evidence, generated all 426
answers with the frozen Qwen3.5-9B thinking answer setting, and applied the
frozen Llama-3.3 rubric/cache.

| metric | Round 04 frontier | Round 06 candidate | delta |
|---|---:|---:|---:|
| Llama judge mean | 0.8697183 | **0.8720657** | **+0.0023474** |
| rounded judge (`score >= 0.5`) | 0.9178404 | **0.9201878** | **+0.0023474** |
| token F1 | 0.6899087 | **0.7089029** | **+0.0189942** |
| exact match | 0.5070423 | **0.5234742** | **+0.0164319** |

All four reported metrics improved. Under the predeclared strict primary
ordering, Round 06 is retained.

## Diagnosis for the next proposal

Sparse operation-triggered segmentation improved held-out semantic quality
without increasing inference or training-call budgets, supporting temporal
credit boundaries as a useful direction. The main remaining limitation is
coverage: only seven trajectories exercised multiple active segments and only
five state-modifying actions were scored. The next Qwen proposal must start
from Round 06 and make one bounded, executable temporal-granularity or
credit-assignment refinement that preserves final-utility anchoring and exact
mass conservation. It must not alter the frozen formal answer/retrieval
harness, repeat the rejected Round-05 operation-priority selection, or raise
the learning rate above `1e-6`.

