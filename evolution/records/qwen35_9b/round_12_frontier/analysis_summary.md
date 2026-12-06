# Frontier Round 12 analysis

## Decision

Round 12 completed exactly ten optimizer steps from the retained Round-09
frontier and passed every runtime activation, conservation, and 32-worker
on-policy synchronization check. It is nevertheless **rejected** by the
predeclared frozen formal metric. The Llama-3.3 judge mean fell from
`0.8802816901408451` to `0.8573943661971831` (`-0.022887323943661997`).
Round 09 remains the sole frontier. Per the user stop instruction, there is no
Round 13 proposal or training run.

- Training run: `frontier_r9_ordered_prefix_deletion_path_exact10_20261027T175443Z`
- Parent/KL reference: Round-09 adapter SHA-256
  `fd457dadafce39f1ec2add8b692800b20fc2fd085bad19b5e9693476459892e8`
- Candidate adapter SHA-256:
  `bc59cf8a2ad0b50678dc3c3d0e5dd85aa04325a5c625c63d556ed6f51d8c68c1`
- Learning rate: `1e-6`
- Topology: 56 H200s (32 rollout, 8 policy DDP, 8 BF16 scorer, 8 GME)
- Workload: 10 steps, 8 groups per step, 8 rollouts per group

## Scientific modification and activation

The candidate retained Round 09's session-level final-utility anchor,
UPDATE/DELETE boundaries, support-confined variance control, hard masks, and
mass conservation. For provenance-connected multi-action components, it
replaced singleton action scores with deterministic ordered-prefix omission
path increments. This mechanism was not a no-op: all ten steps passed the
activation gate; the final step alone created 190 credit pairs and changed 68
action weights on 27 trajectories versus the independently routed Round-09
baseline. Maximum telescoping residual was `5.55e-17`.

The rejection therefore supplies a useful negative result: producing more
action-specific counterfactual contrast is not sufficient. An order-dependent
path attribution can be internally valid and active while routing gradients
away from memory decisions that improve final answer utility.

## Ten-step training diagnostics

| Step | Reward | QA F1 | KL/token | Grad norm |
|---:|---:|---:|---:|---:|
| 1 | 0.558956 | 0.600130 | 0.00017804 | 0.12618 |
| 2 | 0.547076 | 0.579887 | 0.00019791 | 0.18554 |
| 3 | 0.488948 | 0.546516 | 0.00020122 | 0.16587 |
| 4 | 0.570114 | 0.611962 | 0.00018564 | 0.19997 |
| 5 | 0.622674 | 0.666122 | 0.00017484 | 0.14993 |
| 6 | 0.579291 | 0.633239 | 0.00019437 | 0.14808 |
| 7 | 0.510741 | 0.543807 | 0.00020160 | 0.15051 |
| 8 | 0.638378 | 0.673799 | 0.00018841 | 0.15481 |
| 9 | 0.567144 | 0.627374 | 0.00019922 | 0.19962 |
| 10 | 0.421979 | 0.485197 | 0.00021324 | 0.18954 |

The scheduled episodes differ by step, so these rows are diagnostics rather
than a fixed-set learning curve.

## Frozen formal evaluation

| Metric | Round 09 frontier | Round 12 candidate | Delta |
|---|---:|---:|---:|
| Llama judge mean | **0.880282** | 0.857394 | -0.022887 |
| Rounded judge (`score >= 0.5`) | **0.927230** | 0.906103 | -0.021127 |
| Token F1 | **0.724114** | 0.701493 | -0.022621 |
| Exact match | **0.561033** | 0.532864 | -0.028169 |

Coverage was 426/426 with the frozen manager-max non-thinking construction,
GME Top-10 retrieval, original-round evidence, Qwen3.5-9B thinking answer, and
frozen Llama-3.3 judge. The judge used 311 cache hits and 115 new calls.

## Transfer decision

Only retained, positive frontier mechanisms are transferred to Qwen 27B in
causal order: Round 02 trace-native LOAO, Round 04 final-state anchoring, Round
06 adaptive state-change boundaries, and Round 09 support-confined variance
control. Round 12 is excluded from the 27B transfer sequence.
