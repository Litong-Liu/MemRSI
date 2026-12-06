# Frontier Round 10 analysis

## Decision

Round 10 completed exactly ten optimizer steps from retained Round 09 and was
evaluated on the unchanged 426-example MemGallery formal harness. It is
**rejected** because judge mean `0.8509389671361502` did not strictly exceed the
Round-09 frontier value `0.8802816901408451`. Round 09 remains the sole frontier
and the only valid policy initializer and KL reference for Round 11.

- Training run:
  `frontier_r9_per_qa_sign_coherence_exact10_20261027T143245Z`
- Parent and round-local KL reference: Round-09 adapter SHA-256
  `fd457dadafce39f1ec2add8b692800b20fc2fd085bad19b5e9693476459892e8`
- Rejected candidate adapter SHA-256:
  `48396c051f76984e1b1ceb296096cfd35662dfe53995b886ee904e613cb76223`
- Learning rate: `1e-6`
- Fixed schedule SHA-256:
  `f04965840a4e4c6c6867c43799958c5695fb32b7031d826bdc955443a19641cd`
- R9-bound exact-80 prefix SHA-256:
  `21269c5d7a97f25f451f06178fc4375463459eb96a5723a47d9472c76a146e4d`

## Scientific modification

Round 10 retained every Round-09 temporal boundary, hard directional support,
and variance-control path. For action `i`, it computed a per-QA sign-coherence
statistic

`rho_i = abs(sum_q(delta_iq)) / sum_q(abs(delta_iq))`,

with zero denominator mapped to zero. Only the normalized directional term of
an eligible Round-09 support was reweighted from `d_i` to `d_i * rho_i`; a zero
weighted denominator fell back to the exact Round-09 weights. The mechanism
added no policy rollout, answer, scorer, GME, or counterfactual call.

## Ten-step training diagnostics

- Topology: 56 H200 GPUs: 32 rollout, 8 policy DDP, 8 BF16 scorer, and 8 GME.
- Per step: 8 GRPO groups x 8 trajectories; 640 trajectories total.
- Mean scheduled reward / QA F1: `0.5449461` / `0.5917626`.
- Mean KL per token: `0.0001975586`; mean gradient norm: `0.1645480`.
- Activation gates: 10/10 steps passed; zero-variance groups: 0.
- The mechanism evaluated 490 segments, found 190 eligible segments, and
  changed 88 segments from 88 trajectories relative to exact Round 09.
- Across 1,655 scored actions, 690 had non-unity coherence and 394 segments
  contained at least one non-unity value.
- Maximum hard-zero-mask residual: exactly `0.0`; maximum token-mass residual:
  `2.220446049250313e-16`; trace-processing failures: 0.
- All 32 vLLM workers acknowledged every optimizer update, including the final
  step-10 adapter SHA (`ACK_32_OF_32`).

The modification was active and numerically valid. The rejection is therefore
scientific rather than operational: it changed the policy in the intended way,
but the direction did not generalize.

## Frozen formal evaluation

| metric | Round 09 frontier | Round 10 candidate | delta |
|---|---:|---:|---:|
| Llama judge mean | **0.8802817** | 0.8509390 | -0.0293427 |
| rounded judge (`score >= 0.5`) | **0.9272300** | 0.8943662 | -0.0328638 |
| token F1 | **0.7241141** | 0.7026227 | -0.0214914 |
| exact match | **0.5610329** | 0.5375587 | -0.0234742 |

AR improved in both judge and F1, and KR judge was unchanged, but these gains
were outweighed by losses in VR, TTL, FR, CD, TR, MR, and VS. The largest judge
loss was CD (`-0.14286`, only seven examples), followed by VR (`-0.08654`), TR
(`-0.05556`), FR (`-0.03804`), and TTL (`-0.03378`).
Training reward and F1 were also slightly below the Round-09 ten-step means
(`0.5522391` and `0.5955298`), while KL was slightly higher.

## Diagnosis for the next proposal

The sign-coherence statistic is scale invariant and measures agreement, not
causal impact or reliability. It can assign zero to sparse/all-zero QA evidence
and one to a single nonzero QA, so multiplying the directional term by `rho`
can suppress useful actions without establishing that the remaining action is a
better causal target. Its strongest formal losses in visual retrieval and
long-horizon temporal categories are consistent with over-pruning complementary
evidence.

Round 11 must use this failed run only as diagnosis. It must initialize and
regularize from retained Round 09, not from the rejected Round-10 checkpoint.
The Qwen proposer should emit one bounded learning-harness change, preferably a
mixed temporal-granularity or action-credit mechanism that preserves useful
complementary support rather than multiplying Round-09 credit by an uncalibrated
reliability proxy. The reward and formal evaluation harness remain frozen, and
the learning rate must remain at or below `1e-6`.
