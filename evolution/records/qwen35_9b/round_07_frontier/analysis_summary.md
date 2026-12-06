# Frontier Round 07 analysis

## Decision

Round 07 completed exactly ten optimizer steps from the retained Round-06
frontier and was evaluated with the unchanged 426-example MemGallery formal
harness. It is **rejected** because the primary Llama-3.3 judge mean decreased
from `0.8720657276995305` to `0.8356807511737089`. Round 06 remains the sole
frontier and must remain the policy initializer, round-local KL reference, and
diagnostic parent for Round 08. The Round-07 candidate is never a parent.

- Training run:
  `frontier_r6_density_aware_adaptive_boundaries_loao_exact10_20261027T074758Z`
- Parent and KL reference: Round-06 frontier, adapter SHA-256
  `5e7512413c66cd0e5d9c8243adb770fa7519793e6b5bcea27074c90d42d2a413`
- Rejected candidate adapter SHA-256:
  `4a3ad0f79182199afab218288bcdbac229d5d5750dbbe7f9880c5037a8a3a000`
- Learning rate: `1e-6`
- Fixed schedule SHA-256:
  `f04965840a4e4c6c6867c43799958c5695fb32b7031d826bdc955443a19641cd`
- R6-bound exact-80 prefix SHA-256:
  `9c4dad6bf8662182b510e0185bdf12e914f09f86d07f69169cf41c327798fd89`

## Scientific modification

Round 07 retained Round 06's UPDATE/DELETE temporal boundaries and directional
within-segment LOAO routing, but changed the allocation of a trajectory's
fixed detached advantage mass across active segments. Instead of equal mass
per active segment, each active segment received mass proportional to its
number of scored action spans. Unscored actions remained masked and both
segment-level and trajectory-level mass conservation were enforced.

This was a credit-routing change only. It added no rollout, answer, scorer, or
counterfactual call and did not change reward, manager generation, optimizer,
or the frozen inference harness.

## Ten-step training diagnostics

- Topology: 56 H200 GPUs: 32 rollout, 8 policy DDP, 8 BF16 scorer, and 8 GME.
- Per step: 8 GRPO groups x 8 trajectories; 640 trajectories total.
- Mean scheduled-batch reward / QA F1: `0.5525445` / `0.5968720`.
- Mean KL per token: `0.0001894690`; mean gradient norm: `0.1505310`.
- Activation gates: 10/10 steps passed; 80/80 groups active; zero-variance
  groups: 0.
- Counterfactual pairs: 1,748; trace-processing failures: 0.
- Maximum whole-trajectory and segment conservation residual: `2.22e-16`.
- Applied operations: 5,693 ADD, 54 UPDATE, and 3 DELETE.
- Adaptive router: 520 logical segments, 516 active segments, 41
  state-modifying boundaries, and seven multi-segment trajectories.
- Sixteen state-modifying actions were scored, but only six received nonzero
  routed credit.

The density rule did activate: observed multi-segment trajectories received
non-uniform allocations such as `0.25/0.75`. Nevertheless, only 7/640
trajectories could differ from Round 06 under this rule. All 32 vLLM rollout
workers acknowledged every optimizer update, so policy staleness is not an
explanation for the regression.

## Frozen formal evaluation

The run rebuilt all four test-conversation banks, used GME cosine Top-10 with
merged original-round evidence, generated all 426 answers with the frozen
Qwen3.5-9B thinking answer setting, and applied the frozen Llama-3.3 rubric.

| metric | Round 06 frontier | Round 07 candidate | delta |
|---|---:|---:|---:|
| Llama judge mean | **0.8720657** | 0.8356808 | -0.0363850 |
| rounded judge (`score >= 0.5`) | **0.9201878** | 0.8802817 | -0.0399061 |
| token F1 | **0.7089029** | 0.6748682 | -0.0340347 |
| exact match | **0.5234742** | 0.4906103 | -0.0328638 |

AR, CD, and MR improved, but broad TTL and visual-retrieval regressions
dominated: TTL judge/F1 changed by `-0.08784/-0.07818`, and VR by
`-0.07212/-0.08986`. The strict primary retention rule therefore rejects the
candidate.

## Diagnosis for the next proposal

The scheduled training reward and F1 were almost unchanged from Round 06 even
though held-out quality fell substantially. Thus scheduled-batch reward is not
a reliable promotion proxy, and another density reweighting of the same seven
multi-segment trajectories is not justified. The failure is also not caused
by broken conservation, stale rollout weights, zero-variance groups, or an
inactive implementation.

Round 08 must start again from retained Round 06. It should propose one bounded
temporal-granularity or action-credit mechanism that has materially broader
and explicitly logged activation than Round 07 while remaining anchored to
final-session utility. It must not repeat proportional segment-density mass,
dense fixed five-turn chunking, or operation-identity oversampling. Favor a
conservative mechanism that can suppress misleading action gradients or
improve causal discrimination without changing the reward or frozen formal
answer/retrieval harness. Learning rate must remain at or below `1e-6`.

