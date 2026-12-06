# Frontier Round 09 analysis

## Decision

Round 09 completed exactly ten optimizer steps from retained Round 06 and was
evaluated with the unchanged 426-example MemGallery harness. It is **retained**
because judge mean `0.8802816901408451` strictly exceeded the Round-06 frontier
value `0.8720657276995305`. Round 09 is now the sole frontier and the only valid
parent for Round 10.

- Training run:
  `frontier_r6_support_confined_variance_control_exact10_20261027T120134Z`
- Parent and round-local KL reference: Round-06 adapter SHA-256
  `5e7512413c66cd0e5d9c8243adb770fa7519793e6b5bcea27074c90d42d2a413`
- Retained adapter SHA-256:
  `fd457dadafce39f1ec2add8b692800b20fc2fd085bad19b5e9693476459892e8`
- Learning rate: `1e-6`
- Fixed schedule SHA-256:
  `f04965840a4e4c6c6867c43799958c5695fb32b7031d826bdc955443a19641cd`
- R6-bound exact-80 prefix SHA-256:
  `3cf5f817779cafa18a61336a942cb0b57ed2c48a702534588b4d805b03fe820b`

## Scientific modification

Round 09 retained Round 06's final-session utility anchor, UPDATE/DELETE
boundaries, equal mass over active segments, and sign-matched directional
support. Within an eligible support set `D`, it used
`c = 1 / (1 + pstdev(raw_marginals_D))` and redistributed the conserved segment
advantage between a support-uniform baseline and Round-06 directional weights:

`w'_i = A_s [(1-c)/|D| + c d_i/sum_D(d)]` for `i in D`, and `w'_i = 0`
outside `D`.

The mechanism is parameter free, leaves unscored and opposite-sign actions at
hard zero, conserves segment and trajectory advantage mass, and adds no rollout,
answer, scorer, GME, or counterfactual call.

## Ten-step training diagnostics

- Topology: 56 H200 GPUs: 32 rollout, 8 policy DDP, 8 BF16 scorer, and 8 GME.
- Per step: 8 GRPO groups x 8 trajectories; 640 trajectories total.
- Mean scheduled reward / QA F1: `0.5522391` / `0.5955298`.
- Mean KL per token: `0.0001867667`; mean gradient norm: `0.1749381`.
- Activation gates: 10/10 steps passed; zero-variance groups: 0.
- The mechanism evaluated 497 segments, found 169 eligible segments, and
  changed weights in 155 segments from 155 trajectories.
- Maximum hard-zero-mask residual: exactly `0.0`.
- All 32 vLLM workers acknowledged every optimizer update (`ACK_32_OF_32`).

The intended support preservation, bounded variance control, and actual policy
activation were all achieved. There is no evidence of stale rollout policy,
inactive routing, lost advantage mass, or a broken zero mask.

## Frozen formal evaluation

| metric | Round 06 frontier | Round 09 candidate | delta |
|---|---:|---:|---:|
| Llama judge mean | 0.8720657 | **0.8802817** | +0.0082160 |
| rounded judge (`score >= 0.5`) | 0.9201878 | **0.9272300** | +0.0070423 |
| token F1 | 0.7089029 | **0.7241141** | +0.0152112 |
| exact match | 0.5234742 | **0.5610329** | +0.0375587 |

The largest judge gains were CD, KR, MR, and TR; TTL also improved. Remaining
losses versus Round 06 were concentrated in FR and VR, with a smaller AR drop.
The formal gain across all four aggregate metrics supports the proposal's
causal hypothesis more strongly than training reward alone.

## Diagnosis for the next proposal

Support-confined smoothing is a valid improvement, but the remaining failures
are concentrated in fine-grained and visual retrieval categories. Round 10 must
start from retained Round 09 for both policy initialization and the round-local
KL reference. Its Qwen proposer should use this report plus the full prior-round
record to emit one bounded, implementable learning-harness change. It should
prefer a genuinely new temporal-granularity or credit-assignment mechanism that
can improve information attribution without relaxing the hard support mask,
changing the frozen reward/evaluation harness, adding uncontrolled model calls,
or increasing the learning rate above `1e-6`.
