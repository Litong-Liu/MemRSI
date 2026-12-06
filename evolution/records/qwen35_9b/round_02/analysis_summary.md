# Round 02 learning-harness analysis

## Run identity

- Scientific change: trace-native leave-one-action-out (LOAO) action credit.
- Successful run: `action_loao_exact10_20261025T205423Z`.
- Initializer: `MemWorld-manager-sft-grpo-mg`, adapter SHA-256
  `6b8418b3e68134148e8fff1f9a26fd1608ad37db476451546c12398ccbc72bb5`.
- Final checkpoint: `runtime/training/step-10-final`, adapter SHA-256
  `bef04d38b383c3ed380fa43f10998ca6d18102d4292c7fce7fd963eedd1004c8`.
- Fixed schedule SHA-256:
  `f04965840a4e4c6c6867c43799958c5695fb32b7031d826bdc955443a19641cd`.
- Fixed exact-80 prefix cache SHA-256:
  `6b6573485239d1568c8f287d7256e95d7b7c010dbb43959299bdce2ad0107736`.
- Workload: 10 optimizer steps, 8 G=8 groups per step, 640 on-policy
  trajectories total. Rollout used 32 continuously batched TP1 vLLM servers;
  policy training, BF16 reward scoring, and GME each used eight H200s.

An earlier attempt reached five complete steps and then lost a Slurm
job-container namespace during adapter synchronization. It was discarded and
the experiment was restarted from the initializer because no per-step optimizer
state existed. The results below are only from the clean ten-step restart.

## Per-step observations

| Step | Reward | QA F1 | KL/token | Grad norm | Active groups | Scored actions | Trunc. |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5696 | 0.6127 | 0.000168 | 0.1029 | 7/8 | 182/479 | 0.125 |
| 2 | 0.5110 | 0.5499 | 0.000261 | 0.1316 | 8/8 | 176/445 | 0.203 |
| 3 | 0.4832 | 0.5369 | 0.000374 | 0.0855 | 5/8 | 186/551 | 0.094 |
| 4 | 0.5667 | 0.6125 | 0.000525 | 0.0891 | 5/8 | 153/539 | 0.188 |
| 5 | 0.5733 | 0.6084 | 0.000808 | 0.0772 | 6/8 | 185/504 | 0.063 |
| 6 | 0.5848 | 0.6344 | 0.001055 | 0.1734 | 5/8 | 164/482 | 0.125 |
| 7 | 0.4908 | 0.5308 | 0.001216 | 0.0981 | 5/8 | 151/508 | 0.172 |
| 8 | 0.6334 | 0.6823 | 0.001282 | 0.0822 | 4/8 | 134/407 | 0.234 |
| 9 | 0.5480 | 0.6081 | 0.001650 | 0.0758 | 5/8 | 172/464 | 0.109 |
| 10 | 0.4529 | 0.5034 | 0.002241 | 0.1045 | 8/8 | 189/442 | 0.078 |

These steps contain different scheduled episodes, so differences in raw reward
or F1 across rows are not a learning curve on a fixed evaluation set.

## Aggregate diagnosis

- All ten atomic activation gates passed and all ten optimizer steps completed.
- Reward mean was 0.5414 and QA micro-F1 mean was 0.5879 across training steps.
- Zero-variance groups: 0/80. Active LOAO groups: 58/80 (72.5%).
- Scored actions: 1,692/4,821 (35.10%). All 494 admitted rollout traces
  reconstructed exactly; trace-processing failures after admission were zero.
- Policy-gradient absolute advantage mass was non-zero in every step. Gradient
  norms stayed finite. KL/token increased smoothly from 0.000168 to 0.002241.
- Mean trajectory truncation fraction was 13.91%; no completion hit the configured
  8,192-token generation ceiling. The exclusion categories were 89 truncated,
  53 strict-schema/metadata-invalid, and four deduplicated rollouts.
- Applied operation counts were ADD 6,272, UPDATE 29, DELETE 3, and NOOP 2.
  ADD therefore accounts for 99.46% of observed operations. This is a measured
  behavioral imbalance, not evidence by itself that UPDATE or DELETE should be
  synthetically rewarded.
- Exact LOAO added 1,692 scorer calls and 5,369 QA calls. Their cumulative time
  across the eight parallel ranks was 1,622.5 seconds.

## Interpretation for the next evolution round

Round 02 repaired the missing fine-grained credit channel: action advantages
are finite, non-zero, causally grounded in exact executor replay, and routed to
the corresponding raw token spans. Its remaining limitations are coverage and
temporal granularity. A whole session is still the only rollout unit, while only
about one third of actions receive local credit and approximately one seventh of
trajectories are excluded before counterfactual scoring. The next proposal
should therefore prioritize one bounded mixed-granularity mechanism (session
plus chunks, or an evidence-supported equivalent) while retaining the validated
trace-native LOAO estimator. It must keep the manager prompt/action schema,
executor, reward definition, data/order/seed, initializer, prefix state,
answer/retrieval harness, and formal evaluation fixed.

## Frozen formal evaluation

The final checkpoint was evaluated with the unchanged evidence-aware
MemGallery harness on all 426 QA examples.  Against the matched initializer,
Round 02 improved every reported metric:

| Checkpoint | Judge mean | Rounded judge | Token F1 | Exact match |
|---|---:|---:|---:|---:|
| Initializer | 0.8539 | 0.9108 | 0.6757 | 0.4789 |
| Round 02 | 0.8592 | 0.9155 | 0.6889 | 0.5094 |
| Absolute delta | +0.0053 | +0.0047 | +0.0132 | +0.0305 |

This evaluation is the retained Round-02 frontier.  It is not used to alter
Round-03 data, episode order, reward, or inference settings.
