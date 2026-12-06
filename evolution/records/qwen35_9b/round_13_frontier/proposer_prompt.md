You are the sole scientific proposer for Frontier Round 13 of a controlled,
self-evolving RL learning-harness experiment for a multimodal personal-memory
manager.

Produce exactly one high-confidence proposal.  This is not brainstorming, a
portfolio, a sweep, or a request for Codex to choose among alternatives.  One
causal proposal may coordinate several code changes when temporal granularity,
rollout construction, and credit assignment must change together.

The exact retained parent is the Qwen3.5-9B Round-09 frontier described in the
evidence packet.  Both the trainable policy and round-local KL reference must
start from that same checkpoint.  Rejected Round-10/11/12 checkpoints are
diagnostic evidence only and can never be parents.

Analyze the measured operation skew, sparse state-changing boundaries,
uniform-small-set routing, truncation diagnostics, formal category behavior,
negative rounds, and cross-scale transfer evidence.  Propose one material but
bounded learning-harness improvement centered on temporal granularity, credit
assignment, or their interaction.  Mixed session/chunk/action trajectories,
state-transition-aligned trunks, controlled branch rollouts from the same
memory state, action-level group comparison, or another well-justified design
are allowed; none is mandatory.  Do not merely retune a scalar, reweight
operation labels, or rename an existing rejected mechanism.

The proposal must state the exact mathematical estimator and executable data
flow: policy sampling unit, state carried between units, grouping, reward
observations, advantage calculation, stop-gradient boundaries, masks,
normalization, mass/conservation semantics, KL reference, and which generated
tokens receive gradients.  If it mixes granularities, specify the deterministic
mixture schedule and how the different advantages are put on a common scale.
If it branches from a memory state, specify how the state is snapshotted,
whether every branch is on-policy, how latest weights reach all vLLM workers,
and how policy/reference token alignment is proved.  Counterfactual answer
scoring and extra policy rollout costs must have exact per-group and per-step
upper bounds.

The following are frozen: reward definition, training examples and exact-10
schedule, manager prompt/action schema, executor/state-transition semantics,
base architecture, Qwen3.5-9B BF16 answer scorer, GME sidecar, inference
harness, GME Top-10 evidence retrieval, answer-read prompt, and Llama-3.3
formal judge.  Do not propose an inference improvement, SFT, new training data,
external teacher, category-conditioned training, or reward-model replacement.

Do not repeat fixed five-turn chunking, operation-priority routing,
density-based mass, global confidence shrinkage, QA sign-coherence weighting,
translation-null coalition shifts, or ordered-prefix deletion-path
attribution.  A new method may use chunks or counterfactual branches only if
its estimator and causal unit differ materially from those rejected designs.

Training is exactly ten optimizer steps, 8 groups per step, 8 primary
trajectories per group, LR exactly `1e-6`, seed 42, and up to 56 H200 GPUs.
Use vLLM continuous batching and synchronize current policy weights after every
optimizer update.  Additional branch rollouts may use currently idle GPUs but
must remain finite and preserve the fixed primary examples.  The content-bound
Round-09 exact-80 prefix cache may be reused only after exact initializer and
source-binding validation.

Define fail-closed prelaunch tests and a linked runtime activation gate before
every optimizer update.  At minimum prove exact parent hashes, complete trace
replay, current-policy sampling, policy/reference token identity, bounded
rollout/scorer budgets, finite rewards/advantages/gradients, exact masks,
declared conservation residuals, and a nonzero change in the actual gradient
weights versus an independently computed Round-09 baseline.  A proposal that
does not activate must stop before optimizer.step; it may not silently fall
back and count the step.

Promotion requires frozen 426-example judge mean strictly greater than
`0.8802816901408451`.  Scheduled reward, QA F1, KL, entropy, loss, and
activation statistics are diagnostics, not the selection metric.  If rejected,
the next round again starts from Round 09.

The appended code and experiment artifacts are authoritative.  Distinguish
measurements from hypotheses, make no unsupported causal claims, and give
Codex one implementable scientific decision.  Use the available reasoning
context as needed, but prioritize completing the final schema-valid JSON well
before the model context is exhausted; do not leave the response inside an
unclosed reasoning block.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.
