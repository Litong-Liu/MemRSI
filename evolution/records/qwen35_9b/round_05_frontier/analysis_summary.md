# Round 05 analysis summary

## Candidate and controlled change

Round 05 starts both the policy and the round-local KL reference from the
retained Round-04 frontier. It keeps session granularity, the final-state
anchored LOAO router, reward, answer scorer, four-ablation cap, sixteen-QA cap,
training schedule, and frozen formal inference harness unchanged. The only
learning-harness change is deterministic counterfactual allocation:
UPDATE/DELETE candidates receive the existing action budget before ADD, while
the original evidence-priority order is preserved within each stratum.

The learning rate is `1e-6`, lower than Round 04 and equal to the retained
frontier cap. Exact-80 prefixes were greedily rebuilt from the Round-04 policy
using vLLM and sealed as
`b1cebc3473986638fb3b3e5e755d7fb9d678e6e4d55abd6e213204a8519d8691`.

## Ten-step training result

- Status: complete, exactly 10 optimizer steps.
- Topology: 56 H200 GPUs (32 rollout, 8 policy DDP, 8 BF16 scorer, 8 GME).
- Per step: 8 GRPO groups x 8 sampled trajectories = 64 trajectories.
- Checkpoint SHA-256:
  `2a56d6ca6cfc2f08375545e1e3709d204818e805179563f7dbd51fef2a3651dd`.
- Mean reward / F1: `0.5482971` / `0.5905498`.
- Mean KL per token: `0.0002062672`.
- Mean gradient norm: `0.1610161`.
- Activation gates: 10/10 steps passed; 80/80 groups active.
- Counterfactual pairs: 1,756.
- Trace-processing failures: 0.
- Maximum conservation residual: `2.22e-16`.

All vLLM rollout workers acknowledged the latest adapter after every optimizer
update, so the sampled policy remained on-policy.

## Operation-priority activation

Across the 640 training trajectories, the manager applied 5,632 ADD, 46 UPDATE,
and 2 DELETE operations. Label-free counterfactual eligibility admitted 3,305
ADD and 26 UPDATE actions. Every eligible UPDATE received the bounded action
budget and was actually scored (26/26); 15 UPDATE marginals were nonzero.
No eligible state-modifying action was skipped while an ADD occupied the
action-budget boundary. The observed distributions were:

| stage | ADD | UPDATE |
|---|---:|---:|
| eligible | 3,305 | 26 |
| action-budget selected | 1,929 | 26 |
| actually scored after QA cap | 1,730 | 26 |
| nonzero marginal | 1,283 | 15 |

The two DELETE actions lacked the required provenance-linked eligibility and
were therefore not counterfactually scored. This is expected under the frozen
label-free eligibility contract and is not selection starvation.

## Interpretation before formal evaluation

The proposal achieved its intended mechanistic effect at zero extra rollout or
scorer-call budget: rare eligible state modifications were no longer displaced
by abundant ADD candidates. Training stayed numerically stable and conserved
trajectory advantage mass. Training reward/F1 varies by fixed episode schedule
and is not a frontier-selection metric; promotion is determined only by the
frozen 426-example MemGallery judge mean against Round 04 (`0.8697183`). The
formal evaluation subsequently rejected the candidate.

## Frozen formal result and disposition

| metric | Round 04 frontier | Round 05 candidate | delta |
|---|---:|---:|---:|
| Llama judge mean | 0.8697183 | 0.8532864 | -0.0164319 |
| rounded judge (`score >= 0.5`) | 0.9178404 | 0.9037559 | -0.0140845 |
| token F1 | 0.6899087 | 0.6748233 | -0.0150854 |
| exact match | 0.5070423 | 0.4976526 | -0.0093897 |

The primary metric regressed, so Round 05 is rejected and Round 04 remains the
sole frontier. The result suggests that deterministic oversampling of rare
state-modifying actions changes what is measured but does not by itself
provide a reliable utility signal: only 15 UPDATE marginals were nonzero, and
rare-operation identity is not evidence that an action should receive more
final-utility mass. The next round must restart from Round 04 and must not
continue from this rejected policy.
