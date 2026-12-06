# Frontier Round 13 pre-proposal analysis

## Lineage and decision state

The evolution loop resumes after the historical user-requested stop.  Round 09
remains the sole retained 9B frontier.  Round 10 and Round 12 completed but
failed the frozen formal judge metric; Round 11 failed its pre-update
effectiveness gate and produced no checkpoint.  Round 13 must therefore
initialize both policy and its round-local KL reference from the exact Round-09
adapter SHA-256
`fd457dadafce39f1ec2add8b692800b20fc2fd085bad19b5e9693476459892e8`.

Round-09 frozen MemGallery metrics are judge mean `0.8802816901408451`, rounded
judge `0.9272300469483568`, token F1 `0.7241140795110435`, and exact match
`0.5610328638497653`.  Its out-of-domain judge means are `0.6973300970873786`
on MemEyes and `0.7186967632027257` on LoCoMo.

## Measured Round-09 training behavior

The retained run completed 80 groups / 640 trajectories and ten optimizer
steps with no zero-variance group and no trace-processing failure.  Aggregate
scheduled reward was `0.5522390775608476`, QA F1 was `0.595529770231243`, mean
KL/token was `0.00018676674638812296`, and maximum gradient norm was
`0.3459972143173218`.

The policy and counterfactual channel are highly ADD-dominated:

| Diagnostic | ADD | UPDATE | DELETE | NOOP |
|---|---:|---:|---:|---:|
| Applied operations | 5,702 | 44 | 10 | 5 |
| Counterfactual-eligible operations | 3,262 | 23 | 2 | -- |
| Budget-selected operations | 1,885 | 5 | 2 | -- |
| Successfully scored operations | 1,670 | 5 | 2 | -- |
| Nonzero-marginal operations | 1,237 | 2 | 2 | -- |

Across trace-admitted trajectories, 1,677 of 4,531 actions received scored and
routed credit.  Adaptive temporal segmentation produced 508 logical segments,
497 active segments, only 40 UPDATE/DELETE state boundaries, and only 28
trajectories containing a state-modifying action.  Routing used directional
credit on 309 trajectories, uniform-small-set routing on 182, uniform ties on
6, and zero-advantage routing on none.  Support-confined variance control was
eligible on 169 segments and changed weights on 155.  Reported mean truncation
fraction was `0.1203125`, while max-new-token-hit fraction was only
`0.0046875`; this is a diagnostic, not proof that output length is causal.

These counts establish signal sparsity and operation skew, but they do not
justify naive operation-priority weighting: Round 05 explicitly prioritized
UPDATE/DELETE and reduced formal judge mean by `0.016431924882629`.

## Formal category evidence

Relative to Round 06, Round 09 improved the largest TTL category by
`+0.011261` judge / `+0.086991` F1 and improved MR, KR, TR, and CD.  It reduced
FR judge by `0.027174`, VR judge by `0.024038`, and AR F1 by `0.061936`; VS was
flat in judge.  Current Round-09 judge means are lowest on MR (`0.824324`), VR
(`0.826923`), KR (`0.833333`), and FR (`0.842391`).  Category differences are
diagnostic only: the proposal may not use evaluation labels during training or
change the fixed data schedule.

## Negative evidence that must not be repeated

- Round 03 fixed five-turn chunks lost `0.010563` judge versus its parent.
- Round 05 operation-label priority lost `0.016432`.
- Round 07 density-aware segment mass lost `0.036385`.
- Round 08 global confidence shrinkage lost `0.004695`.
- Round 10 per-QA sign coherence lost `0.029343`.
- Round 11 coalition interaction was in the downstream router's translation
  null space and was stopped before its first optimizer update.
- Round 12 ordered-prefix deletion-path attribution was active and conserved
  mass, but lost `0.022887` judge and all secondary formal metrics.

## Cross-scale evidence

Sequential transfer to Qwen3.8-27B showed that adaptive UPDATE/DELETE
boundaries (R6) were the only mechanism to improve the global MemGallery
frontier: judge rose from `0.854460` to `0.858568`, F1 from `0.692640` to
`0.699946`, and EM from `0.516432` to `0.523474`.  Adding R9 variance control
then reduced MemGallery judge to `0.851526`, although it gave a small LoCoMo
judge gain.  This supports temporal state-transition structure as the more
robust direction and warns that scheduled reward or mechanism activation alone
cannot select a frontier.

## Round-13 scientific target

The proposer should make one coherent, bounded change to temporal granularity,
credit assignment, or their joint estimator.  A meaningful mixed
trunk/branch, state-transition chunk, or action-level GRPO strategy is in
scope; coordinated edits are allowed when they implement one causal idea.
The proposal should be substantial enough to test a research hypothesis, not
a cosmetic threshold tweak, but must remain implementable for an exact
ten-step run.  It must explicitly account for additional policy rollout and
answer-scorer cost.

Reward, data, schedule, manager prompt/action schema, executor semantics,
model, answer scorer, GME, inference/retrieval/answer-read harness, and formal
evaluation remain frozen.  The candidate uses LR `1e-6`, 8 groups x 8
trajectories, synchronized vLLM rollout workers, 56 H200 GPUs, and strict
pre-update activation/conservation/on-policy gates.  Promotion requires judge
mean strictly above `0.8802816901408451`; otherwise the next proposal returns
to Round 09.
