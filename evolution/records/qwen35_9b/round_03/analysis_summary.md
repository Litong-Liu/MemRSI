# Round 03 Analysis Summary

## Outcome

Round 03 completed exactly ten optimizer steps from the same sealed
initializer, exact-80 episode schedule, prefix cache, reward, and seed as Round
02.  It changed only the learning harness: each session was split into
contiguous stateful five-turn chunks and trace-native LOAO was evaluated at the
corresponding post-chunk state.  The formal frozen MemGallery evaluation also
completed.  Although the internal credit diagnostics improved, the formal
result regressed, so Round 03 is not retained as the performance frontier.

Run:
`artifacts/learning_harness_evolution_qwen_v1/round_03/runs/chunked_loao_exact10_20261025T234203Z`

Final adapter SHA-256:
`23b55ff6816247e9e692350fd94a642ee5e972afa73514817c59020c7dd3ed0b`

## Controlled configuration

- Initial and reference adapter: `MemWorld-manager-sft-grpo-mg`, SHA prefix
  `6b8418b3`.
- Optimizer: AdamW, learning rate `1e-5`; KL beta `0.03`.
- Sampling: `G=8`, temperature `1.0`, top-p `1.0`.
- Schedule: 8 session groups / 64 trajectories per optimizer step, 10 steps.
- Temporal unit: stateful contiguous five-turn chunks; 2,280 policy decisions
  over 640 trajectories.
- Credit: provenance-filtered trace-native LOAO, at most four omissions per
  rollout and 16 answer-QA calls per rollout per chunk.
- Execution: 8-rank DDP policy, 32 TP1 vLLM rollout servers, 8 BF16 fixed
  answer/reward scorers, and 8 GME sidecars.  The updated adapter was ACKed by
  all 32 rollout servers after every optimizer step.
- Prefix and cross-session reuse: the same sealed exact-80 prefix bank (SHA
  `6b657348...`) was reused.  Sequential chunks within a trajectory shared the
  exact evolving memory state; no optimizer update occurred between chunks.

## Aggregate diagnostics

| Diagnostic | Round 02 session-only | Round 03 five-turn chunks |
|---|---:|---:|
| Active groups | 58/80 (72.5%) | 68/80 (85.0%) |
| Locally scored actions | 1,692/4,821 (35.10%) | 4,061/8,572 (47.38%) |
| Trace-admitted decisions | 494 | 1,962 |
| Trace-processing failures | 0 | 0 |
| Mean training reward | 0.54137 | 0.56300 |
| Mean training macro F1 | 0.58794 | 0.59434 |
| Mean KL/token | 0.000958 | 0.001353 |

Chunking therefore increased active-group coverage by 12.5 absolute points,
weighted scored-action coverage by 12.28 points, and trace-admitted decisions
by 3.97x.  The intended temporal-granularity mechanism activated without
trace reconstruction failures.

## Step diagnostics

| Step | Reward | F1 | KL/token | Grad norm | Active groups | Scored actions | Coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | .5528 | .5846 | .000168 | .0714 | 7/8 | 416/840 | 49.52% |
| 2 | .5384 | .5511 | .000290 | .0664 | 8/8 | 542/969 | 55.93% |
| 3 | .5413 | .5785 | .000519 | .0687 | 6/8 | 415/919 | 45.16% |
| 4 | .5415 | .5724 | .000760 | .0675 | 7/8 | 464/1,102 | 42.11% |
| 5 | .6043 | .6436 | .001176 | .0751 | 8/8 | 385/807 | 47.71% |
| 6 | .6054 | .6375 | .001443 | .0735 | 7/8 | 358/810 | 44.20% |
| 7 | .5285 | .5504 | .001621 | .0563 | 5/8 | 369/895 | 41.23% |
| 8 | .6440 | .6656 | .002447 | .0575 | 7/8 | 432/808 | 53.47% |
| 9 | .6194 | .6630 | .002356 | .0654 | 7/8 | 343/705 | 48.65% |
| 10 | .4544 | .4966 | .002747 | .0655 | 6/8 | 337/717 | 47.00% |

All ten activation gates passed.  Aggregate absolute action-advantage mass was
2,663.40 and maximum token-mass conservation residual was `4.44e-16`.

## Frozen formal evaluation and retention decision

| Checkpoint | Judge mean | Rounded judge | Token F1 | Exact match |
|---|---:|---:|---:|---:|
| Same initializer | .85387 | .91080 | .67573 | .47887 |
| Round 02 session LOAO | **.85915** | **.91549** | **.68889** | **.50939** |
| Round 03 five-turn chunks | .84155 | .88967 | .66994 | .47887 |

Round 03 is therefore rejected as the formal frontier.  Round 04 still uses
the same initializer and controlled schedule (rather than initializing from a
previous evolved adapter), and its retention gate is recovery to or beyond the
Round 02 formal metrics.

## Remaining learning-harness bottleneck

The temporal intervention worked, but 52.62% of emitted actions still receive
no local counterfactual credit.  Unscored actions are intentionally masked, so
they contribute no policy-gradient signal even when their trajectory reward
varies.  Twelve of 80 groups also remained inactive.  The current estimator
spends substantially more fixed-scorer work (up to four omissions and 16 QA
calls independently at every chunk) and creates rank stragglers, yet it throws
away the global GRPO signal for actions that cannot be provenance-linked or
selected within the omission budget.

The next evolution should primarily improve credit assignment under this
missing-local-credit regime, while retaining the validated stateful chunk
rollout.  A useful proposal could combine local LOAO evidence with a rigorously
defined lower-cost fallback or shrinkage/control-variate signal for unscored
actions, or otherwise improve which actions receive counterfactual credit.
It must preserve on-policy semantics, keep the reward and formal inference
harness frozen, and remain simple enough to explain as one causal scientific
change.  It should not merely increase every counterfactual budget, because
cost and straggler growth are already visible.
