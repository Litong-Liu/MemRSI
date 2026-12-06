# Frontier Round 08 analysis

## Decision

Round 08 completed exactly ten optimizer steps from retained Round 06 and was
evaluated with the unchanged 426-example MemGallery harness. It is **rejected**
because judge mean `0.8673708920187794` did not strictly exceed the Round-06
frontier value `0.8720657276995305`. Rounded judge accuracy tied the frontier,
but the predeclared primary metric is direct mean. Round 06 remains the sole
frontier and the Round-08 checkpoint is never a parent.

- Training run:
  `frontier_r6_confidence_aware_shrinkage_exact10_20261027T094251Z`
- Parent and KL reference: Round-06 adapter SHA-256
  `5e7512413c66cd0e5d9c8243adb770fa7519793e6b5bcea27074c90d42d2a413`
- Rejected candidate adapter SHA-256:
  `33f73962b75632fb6786e5eb5b58a2862d15f0c3832d24961fe108bc4782bdad`
- Learning rate: `1e-6`
- Fixed schedule SHA-256:
  `f04965840a4e4c6c6867c43799958c5695fb32b7031d826bdc955443a19641cd`
- R6-bound exact-80 prefix SHA-256:
  `4e2b3f62743f3b5483d140ad47bce5eda4f1a31de8e9bec24f917d06c6be0162`

## Scientific modification

Round 08 retained Round 06's final-session utility anchor, UPDATE/DELETE
boundaries, and equal advantage mass over active segments. Within every active
segment it mixed the directional LOAO routing `w_i` with the uniform conserved
baseline `A_s/n` using fixed confidence `c=n/(n+4)`:

`w'_i = (1-c) A_s/n + c w_i`.

The change applied to ordinary single-segment trajectories as well as
multi-segment trajectories. It added no rollout, answer, scorer, GME, or
counterfactual call and left the formal inference harness unchanged.

## Ten-step training diagnostics

- Topology: 56 H200 GPUs: 32 rollout, 8 policy DDP, 8 BF16 scorer, and 8 GME.
- Per step: 8 GRPO groups x 8 trajectories; 640 trajectories total.
- Mean scheduled reward / QA F1: `0.5510750` / `0.5960265`.
- Mean KL per token: `0.0001901770`; mean gradient norm: `0.1308807`.
- Activation gates: 10/10 steps passed; 80/80 groups active; zero-variance
  groups: 0.
- Counterfactual pairs: 1,750; trace-processing failures: 0.
- Maximum trajectory/segment conservation residual: `4.44e-16`.
- The formula was evaluated on 520 active segments and produced non-zero
  shrinkage in 329 segments from 329 trajectories.
- Mean within-segment credit dispersion changed from `0.1493339` to
  `0.0746669`.
- Nine trajectories had multiple active segments and 42 state-changing
  boundaries were observed.

The intended broad activation and variance reduction were both achieved. All
32 vLLM workers acknowledged every optimizer update, so the result is not
explained by an inactive implementation, stale policy, or broken conservation.

## Frozen formal evaluation

| metric | Round 06 frontier | Round 08 candidate | delta |
|---|---:|---:|---:|
| Llama judge mean | **0.8720657** | 0.8673709 | -0.0046948 |
| rounded judge (`score >= 0.5`) | 0.9201878 | **0.9201878** | 0.0000000 |
| token F1 | **0.7089029** | 0.6961975 | -0.0127054 |
| exact match | **0.5234742** | 0.5117371 | -0.0117371 |

The candidate substantially recovered from Round 07's judge `0.8356808` and
improved over Round 06 in AR, CD, KR, MR, and TR. The remaining losses were
concentrated in FR, TTL, VR, and VS. In particular, VR token F1 fell by
`0.07087`, while FR judge fell by `0.05435`.

## Diagnosis for the next proposal

Broadly halving LOAO dispersion is much safer than Round-07 density weighting,
but a uniform baseline gives nonzero same-sign credit to scored actions that
Round 06's directional support deliberately routed to zero. The category
pattern is consistent with this loss of action discrimination, especially for
fine-grained and visual retrieval, although this mechanism is a diagnosis and
not a proven causal fact.

Round 09 must restart from retained Round 06. It should propose one bounded
credit-assignment or temporal-granularity mechanism that preserves or improves
directional causal discrimination rather than repeating uniform-all-action
shrinkage, segment-density weighting, operation-label priority, or fixed
five-turn chunks. It may use existing counterfactual signs, support, coverage,
or another already measured signal, but must specify one exact algorithm,
remain anchored to final utility, keep unscored actions masked, and keep the
learning rate at or below `1e-6`.
