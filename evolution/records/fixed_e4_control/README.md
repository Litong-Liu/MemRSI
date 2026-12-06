# Fixed E4 from SFT control

This control asks whether the final 9B E4 learning harness can be moved to the
start of RL training instead of being reached through recursive harness
evolution.

The policy and KL reference both start from the MemRSI-Warmup (SFT) adapter.  The manager, reward scorer, episode
pool, seed, group size, rollout count, and inference/evaluation pipeline remain
frozen.  The only scientific intervention in stage 1 is replacing the original
session-shared GRPO credit with the cumulative E4 estimator:

`final_state_anchored_loao_v1_with_support_confined_variance_control`.

The control runs continuously for 104 optimizer steps without proposal or
harness changes.  The train set is deterministically resampled every ten steps,
and each ten-step prefix epoch rebuilds and seals its greedy prefix bank from
the latest policy synchronized to all 32 vLLM rollout workers.  This preserves
the evolving manager state while holding E4 itself fixed.

Only cumulative steps 32, 64, and 104 are checkpointed and formally evaluated;
all other steps retain training metrics but no model checkpoint.  Step 64
matches the optimizer-step budget of the released SFT-to-GRPO parent, and step
104 matches that parent plus the four retained ten-step evolution stages.
Formal evaluation uses the repository default Top-10 evidence-aware read path
and frozen Llama-3.3 judge.

The learning rate is `1e-5`, matching the original SFT-start GRPO control.  It
is intentionally not copied from the mature-frontier E4 round (`1e-6`), because
doing so would confound the harness comparison with a tenfold smaller initial
optimizer step.
