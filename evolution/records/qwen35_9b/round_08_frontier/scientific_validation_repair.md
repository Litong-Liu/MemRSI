# Round 08 scientific validation repair

The first mechanically valid JSON is the sole Round-08 proposal and must be
repaired in place rather than replaced by a second candidate. Its causal
hypothesis is retained: unreliable fine-grained counterfactual evidence
should be conservatively shrunk while preserving the final-session utility
anchor and exact credit mass.

The submitted formula is scientifically invalid for two concrete reasons:

1. Relative to linear mass `n_s / sum(n)`, mass proportional to `sqrt(n_s)`
   gives *more*, not less, relative weight to sparse segments. This contradicts
   the stated variance-reduction hypothesis.
2. Any allocation that only changes mass between multiple adaptive segments
   can differ from Round 06 on only the observed 7/640 multi-segment
   trajectories. It therefore violates the prompt's requirement for broader,
   explicitly measurable activation and repeats the rejected Round-07 design
   family.

Repair the same confidence-aware-shrinkage hypothesis into one exact estimator
that operates on every trajectory with admitted scored actions, including the
ordinary one-active-segment case. A valid realization may conservatively
shrink directional LOAO *deviations* toward a deterministic within-routing-unit
baseline using a confidence statistic already present in the trace (for
example measured counterfactual coverage), provided Qwen chooses and specifies
one formula rather than offering alternatives. The repaired estimator must:

- retain Round-06 UPDATE/DELETE boundaries and equal mass across active
  segments;
- preserve the detached final-session advantage as the sole utility target;
- preserve exact per-segment and per-trajectory credit-mass conservation;
- keep unscored actions masked;
- introduce no extra rollout, answer, scorer, or counterfactual calls;
- be operationally different from Round-07 segment-density weighting;
- log its confidence and pre/post-shrinkage dispersion so activation can be
  measured across all admitted trajectories;
- define deterministic edge cases and fail-closed gates;
- retain all frozen training and formal-evaluation controls.

Do not propose a portfolio, exponent sweep, new reward, inference-harness
change, operation-label priority, or fixed temporal chunks. Return the same
required single JSON schema with corrected hypothesis, algorithm, equations,
tests, gates, and logging.
