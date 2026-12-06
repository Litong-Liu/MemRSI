You are producing the one final scientifically valid Round-11 proposal. Two
mechanically valid drafts were rejected before training because they repeated
the failed Round-10 per-QA sign gate. They are not candidates and must not be
copied. This is the final repair, not a portfolio or search.

Develop exactly one bounded mechanism with this causal direction:
**provenance-connected coalition interaction credit**. The measured concern is
that singleton leave-one-action-out attribution can miss complementary memory
actions whose evidence should be retained jointly. The proposal must estimate
the interaction of small action coalitions rather than suppressing actions by
per-QA agreement.

Use the current singleton action counterfactuals as the base. Among the at most
four already selected, provenance-eligible actions in a rollout decision, form
deterministic connected components using only label-free executor/action
metadata: a nonempty overlap in action provenance IDs or the same concrete
pre-decision target memory index. Ignore singleton components. Score each
unique multi-action component by replaying the same canonical executor batch
from the same pre-state while omitting all component actions, on the union of
their provenance-eligible QAs. With at most four selected actions there can be
at most two disjoint multi-action components, so coalition scoring adds at most
two scorer calls per rollout and no policy/manager rollout.

For each multi-action component `C`, use the full-episode-normalized singleton
effects `m_i` and joint omission effect `m_C`. Define the detached interaction
residual `h_C = m_C - sum_{i in C} m_i` and adjusted score
`m_i_star = m_i + h_C / |C|`. This conserves the measured component effect:
`sum_C(m_i_star) = m_C`. Actions outside a fully scored multi-action component
retain exact singleton scores. Feed the adjusted score vector into the exact
retained Round-09 temporal segmentation, support-confined variance-control,
masks, and mass-conserving router. Do not use per-QA sign coherence,
reliability weighting, hard sign gates, or alter historical Round-09 code
semantics.

Specify a new mode identifier and an implementation-safe contract for
multi-action canonical replay, duplicate-coalition caching, QA-call budgeting,
alignment, fallback, stop-gradient metadata, and diagnostics. Fail closed on
malformed alignment/replay. If a coalition cannot be fully scored within the
fixed budget, use exact Round-09 singleton behavior for that entire component;
do not partially adjust it. Runtime activation before each optimizer update
must require at least one component with nonzero interaction adjustment and at
least one final routed weight differing from exact Round 09 by more than the
existing numerical epsilon, while preserving all hard masks and segment/
trajectory advantage mass.

Use retained Round 09 for policy initialization and KL reference, exactly ten
steps, 8 groups x 8 trajectories, LR at most `1e-6`, vLLM, and 32/32 rollout
sync after every optimizer update. Preserve reward, models, data, manager
semantics, answer-read, retrieval, and formal evaluation. The exact added cost
and QA budget must be stated. Promotion depends only on frozen 426-example
judge mean strictly above `0.8802816901408451`; all other metrics are
diagnostic.

Return one JSON object and no prose outside it, with exactly these top-level
keys:

`title`, `hypothesis`, `measured_bottleneck`, `algorithm`,
`temporal_granularity`, `credit_assignment`, `correctness_invariants`,
`implementation_plan`, `cli_contract`, `prelaunch_tests`,
`runtime_activation_gate`, `logging_contract`, `extra_cost`,
`ten_step_success_criteria`, `risks_and_guards`, `next_round_if_retained`.

The appended protocol, analyses, and current source are authoritative. Do not
invent measurements or introduce a second mechanism.
