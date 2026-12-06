# Round 06 implementation reconciliation

The Qwen-only proposer selected one scientific direction: replace one global
within-trajectory routing pool with sparse temporal segments that end when an
UPDATE or DELETE action completes. The generated proposal is preserved in the
artifact tree with SHA-256
`700d7e74f2afbd46148653d2c8ed9c4e4f874b0b6bc8d2f74fcfa88cf6fcc187`.

The proposal also said both that each segment should compute an intermediate
final-state advantage and that it introduces zero scorer calls. The current
reward is available only for the final session state, so those statements
cannot both hold. Codex resolves this implementation contradiction without a
new proposal or scientific search:

- The ordinary detached final-session group-centered advantage `A` remains the
  sole utility target.
- UPDATE and DELETE end the current segment; the boundary is taken from the
  canonical executor trace and is deterministic even if that action lacks a
  measured LOAO marginal.
- If a trajectory has `S` segments with at least one measured marginal, each
  active segment receives exactly `A / S` credit mass. Empty-measurement
  segments remain masked and receive no fabricated zero.
- The retained Round-04 directional LOAO router distributes `A / S` within
  each active segment. A trajectory with one active segment is exactly the
  Round-04 estimator.
- Segment conservation and whole-trajectory conservation are both checked at
  `1e-4`; consequently the total routed mass remains exactly `A`, rather than
  amplifying `A` once per segment.
- Candidate selection stays Round-04 evidence priority. The rejected Round-05
  UPDATE/DELETE-first counterfactual allocation is not reused.
- No policy rollout, answer, scorer, or counterfactual call is added. Reward,
  manager/executor semantics, prefix, optimizer, inference, and formal
  evaluation harnesses are unchanged.

This is the minimum executable form of Qwen's single adaptive-boundary
hypothesis. It introduces no boundary sweep, threshold, or second candidate.
