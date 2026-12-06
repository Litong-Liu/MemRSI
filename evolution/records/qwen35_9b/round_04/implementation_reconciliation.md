# Round 04 Implementation Reconciliation

Qwen proposed one causal change: keep the Round 03 five-turn stateful chunks
and fill missing local LOAO action credit with the already available
group-centered GRPO signal.  The implementation preserves that proposal and
makes three correctness details explicit.

1. The existing `advantages[g]` is a group-centered **final trajectory/session
   reward** advantage, not a separately recomputed chunk reward.  It is routed
   to actions emitted by chunks of rollout `g`; the reward definition remains
   frozen.
2. `loao_group_fallback_v1` is a new explicit CLI value.  This avoids silently
   changing historical `loao_action_v1` semantics and makes the ablation fully
   reproducible.
3. If the local LOAO group gate fails, its numeric zero placeholders are not
   treated as causal observations: every strict action falls back.  If the gate
   passes, observed local advantages are preserved and only missing entries
   fall back.

Advantages are externally computed detached scalars, so the proposal's phrase
"no stop-gradient" requires no graph change.  The proposed gradient-mass
equality test is replaced by stronger auditable invariants: every strict action
is routed exactly once, local values are preserved, missing values map to the
correct rollout, projection conserves per-action mass, and no extra scorer call
is made.  Historical modes remain unchanged.

Formal retention is not inferred from training diagnostics.  Round 04 must
recover or exceed the Round 02 frozen MemGallery frontier.
