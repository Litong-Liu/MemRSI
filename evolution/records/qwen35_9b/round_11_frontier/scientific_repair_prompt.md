You are repairing the sole Round-11 Qwen proposal after scientific validation.
This is not a second candidate, a portfolio, or a search. Return one final valid
proposal and no alternatives.

The first draft is invalid and must not be trained. Its hard per-QA sign gate is
an extreme version of rejected Round-10 sign-coherence suppression, contradicts
the explicit requirement to preserve complementary evidence, and cannot both
zero mixed-sign support weights and conserve segment mass without an exact
renormalization/fallback. It also reports the judge loss incorrectly as 29%
(the actual absolute loss is `0.0293427`), reuses the historical Round-09 mode
identifier, gates on the wrong Round-10 diagnostic, and introduces an
unrequested 50% fallback threshold.

Repair the sole causal proposal into a genuinely distinct, paper-interpretable
temporal-granularity or action-credit mechanism. Do not use per-QA agreement,
sign coherence, hard sign unanimity, or any scalar reliability proxy to
suppress Round-09 support. Do not repeat fixed chunks, scored-action-density
segment mass, operation-label priority, broad uniform shrinkage, or tune an old
formula. One causal proposal may require multiple coordinated code changes.

Use the retained Round-09 checkpoint for both initialization and KL reference;
Round 10 is diagnosis only. Preserve the frozen reward, manager semantics,
models, data, answer-read, retrieval, and formal evaluation. Use exactly ten
steps, 8 groups x 8 trajectories, LR at most `1e-6`, vLLM, and all-worker sync
after every update. If the mechanism needs extra branch rollouts or scorer
calls, bound and cost them exactly and reuse current infrastructure where
possible.

The final JSON must provide an executable mathematical definition: exact state
at which alternatives are formed, targets, temporal units, sampling count,
masks, normalization, stop-gradient points, mass/on-policy invariants,
deterministic edge paths, a new non-historical mode identifier, pre-step
activation compared against exact Round-09 behavior, logs, tests, and a
fail-closed gate. Do not claim measurements not present in the evidence. Formal
retention is judge mean strictly above `0.8802816901408451`; other metrics are
diagnostic and must not become additional promotion conditions.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The appended first draft, frontier analyses, protocol, and source are
authoritative. Output only the single repaired proposal.
