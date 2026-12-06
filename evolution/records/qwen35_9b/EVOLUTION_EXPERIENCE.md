# Learning-harness evolution: retained experience

This report freezes the outcome of the Qwen3.5-9B MemGallery evolution after
Round 13.  No Round 14 is proposed or launched.  The primary frontier rule is
the frozen full-set Llama-3.3 judge mean; lexical metrics are reported as
diagnostics and never replace that rule.

## Frontier history

| Candidate | Parent | Learning-harness change | Judge mean | Delta | Decision |
|---|---:|---|---:|---:|---|
| Initializer | -- | SFT then GRPO manager | 0.853873 | -- | starting point |
| R2 | initializer | exact trace-native leave-one-action-out credit | 0.859155 | +0.005282 | retain |
| R3 | R2 | stateful five-turn chunks | 0.848592 | -0.010563 | reject |
| R4 | R2 | final-utility-anchored, mass-conserving LOAO | 0.869718 | +0.010563 | retain |
| R5 | R4 | operation-priority routing | 0.853286 | -0.016432 | reject |
| R6 | R4 | adaptive UPDATE/DELETE state-change boundaries | 0.872066 | +0.002347 | retain |
| R7 | R6 | density-aware routing | 0.835681 | -0.036385 | reject |
| R8 | R6 | global confidence shrinkage | 0.867371 | -0.004695 | reject |
| R9 | R6 | support-confined variance control with hard zeros | **0.880282** | **+0.008216** | **retain** |
| R10 | R9 | per-QA sign-coherence routing | 0.850939 | -0.029343 | reject |
| R11 | R9 | provenance coalition interaction | -- | -- | reject before optimizer; no effective weight change |
| R12 | R9 | ordered-prefix deletion-path attribution | 0.857394 | -0.022887 | reject |
| R13 | R9 | state-transition-aligned 50/50 trunk/branch routing | 0.872066 | -0.008216 | reject |

The retained causal chain is therefore **initializer -> R2 -> R4 -> R6 ->
R9**.  Its net judge gain on the identical 426-example formal harness is
`+0.026408` (0.853873 to 0.880282).  R9 also reaches rounded judge 0.927230,
token F1 0.724114, and exact match 0.561033.

## What the evolution established

1. Exact executor-trace replay is a useful foundation.  R2 introduced a real
   action-level credit channel without changing the manager action schema,
   environment, reward, data order, or inference harness.
2. Local counterfactual credit must remain anchored to final answer utility.
   R4's mass-conserving anchor produced the largest retained single-round gain;
   unanchored five-turn chunking in R3 improved lexical overlap but reduced the
   semantic judge score.
3. Temporal boundaries help when they correspond to actual state transitions.
   R6 only splits at completed UPDATE/DELETE changes and yielded a smaller but
   positive gain.  Merely creating more local decisions is not sufficient.
4. Variance control must preserve causal support.  R9 shrinks only inside
   sign-matched directional support and keeps off-support actions exactly zero.
   Global confidence shrinkage (R8) and density/operation heuristics (R5/R7)
   routed gradients less effectively.
5. More expensive counterfactual structure is not automatically better.  R11
   was a measured no-op and was stopped before an optimizer update.  R12 was
   active, conservative, and numerically valid, yet harmed every formal metric.
   Activation and conservation checks are necessary engineering gates, not
   evidence of downstream utility.
6. Frontier selection must use a fixed full evaluation.  Per-step reward and QA
   F1 use different scheduled episodes and are diagnostics rather than a fixed
   learning curve.
7. Structurally eligible credit transformations can be mathematical fixed
   points.  R13 was effective on four of ten optimizer steps; one additional
   step had an eligible UPDATE/DELETE segment whose specified 50/50 route was
   exactly equal to R9.  Treating exact equality as identity is correct, while
   nonzero sub-threshold changes still fail closed.  Sparse, valid activation
   nevertheless did not guarantee better full-set utility.

## Frozen transfer policy

Only retained positive mechanisms are eligible for cross-backbone transfer.
The completed Qwen3.8-27B experiment applied R2, R4, R6, and R9 in that causal
order, starting from the better SFT-to-RL checkpoint under the same frozen
formal answer/judge harness.  Each stage used ten optimizer steps, learning rate
`1e-6`, eight groups per step, eight rollouts per group, an initializer-local
KL reference, synchronized vLLM policy rollouts, the fixed BF16 Qwen3.5-9B
reward scorer, and unchanged GME services.  Rejected R3/R5/R7/R8/R10/R11/R12
mechanisms were not transferred.  R13 is also excluded after its formal
rejection.

| Qwen3.8-27B stage | MemGallery judge | Delta vs. initial RL checkpoint |
|---|---:|---:|
| Selected SFT-to-RL initializer | 0.854460 | -- |
| after R2 | 0.853873 | -0.000587 |
| after R4 | 0.849178 | -0.005282 |
| after R6 | **0.858568** | **+0.004108** |
| after R9 | 0.851526 | -0.002934 |

The transfer is therefore not monotonically improving at every intermediate
stage, but R6 establishes a higher 27B global frontier.  That checkpoint also
scores 0.689320 on MemEyes and 0.598382 on LoCoMo.  The subsequent R9 stage is
not the global parent, although it is retained as a LoCoMo-specific endpoint
(0.604344).  Re-running this already completed sequence would duplicate the
same frozen stages rather than add evidence.

## Cross-dataset evaluation

R9 and the rejected R12 and R13 candidates were evaluated on MemEyes and LoCoMo
with frozen manager-max construction, dataset-specific GME retrieval, the
evidence-aware Qwen3.5-9B answer agent, and the frozen Llama-3.3 judge.  All
six runs passed complete coverage and artifact-integrity checks.

| Dataset | Checkpoint | Judge mean | Rounded judge | Token F1 | Exact match | MCQ |
|---|---|---:|---:|---:|---:|---:|
| MemEyes | R9 frontier | 0.697330 | 0.710680 | 0.486431 | 0.598058 | 0.731796 |
| MemEyes | R12 rejected | 0.685922 | 0.695146 | 0.481518 | 0.592233 | 0.726942 |
| MemEyes | R13 rejected | **0.707039** | **0.716505** | **0.488648** | **0.602913** | **0.740291** |
| LoCoMo | R9 frontier | **0.718697** | **0.806644** | 0.387269 | 0.201022 | -- |
| LoCoMo | R12 rejected | 0.715928 | 0.803237 | **0.388856** | **0.207836** | -- |
| LoCoMo | R13 rejected | 0.711244 | 0.804089 | 0.382343 | 0.201874 | -- |

R12 loses `0.011408` judge mean on MemEyes and `0.002768` on LoCoMo.
LoCoMo provides the useful counterexample to selecting on surface overlap:
R12 is slightly better on F1 and exact match there, but worse on both direct
and rounded semantic judge metrics.  The out-of-domain results therefore
support the same R9 frontier decision as MemGallery rather than exposing a
hidden R12 transfer benefit.

R13 exposes a different and useful generalization pattern.  Relative to R9 it
improves every reported MemEyes metric (judge +0.009709, rounded judge
+0.005825, F1 +0.002218, exact match +0.004854, and MCQ +0.008495), but loses
judge on both MemGallery (-0.008216) and LoCoMo (-0.007453).  Its
state-transition trunk/branch bias is therefore potentially useful for the
visual personal-memory distribution, but it is not a global frontier under the
pre-registered MemGallery selection rule.  The correct conclusion is a
dataset-specific tradeoff, not continued self-evolution.

Four MemEyes questions received nine rather than ten round groups because the
frozen Top-30 candidate set contained only nine grouped source-round units.
The validator records these saturation cases and verifies exact agreement
between ranking and answer augmentation; it does not retrieve rank 31 or alter
the frozen Top-30 setting.
