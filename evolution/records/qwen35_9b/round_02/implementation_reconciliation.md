# Qwen proposal implementation reconciliation

Qwen selected one scientific direction: activate provenance-filtered LOAO
action credit by removing the mismatch between the online accepted action batch
and the strict post-hoc counterfactual parser.

The literal suggestion to use the permissive parser again during replay is not
safe: parser recovery can change action cardinality or payloads, and the Round
01 logs also show full-bank mismatches. Codex therefore implements the same
causal proposal with executor-native semantics:

- capture an immutable ledger of the exact canonical actions applied online;
- replay the full ledger and each one-action omission from the same pre-state;
- require exact semantic equality between full replay and the online post-bank;
- use raw completion text only to prove exact action/token-span correspondence;
- mask invalid, truncated, fallback, deduplicated, or span-inexact actions;
- abort before the first optimizer mutation if the new credit channel is not
  active.

This is a code-level correctness refinement, not a second scientific proposal.
Manager/answer prompts, action schema, executor, reward, data, retrieval,
initializer, prefix cache, and evaluation remain frozen.
