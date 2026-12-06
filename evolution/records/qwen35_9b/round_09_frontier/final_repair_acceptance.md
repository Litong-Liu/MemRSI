# Final acceptance constraint for the same Round-09 proposal

This text is deliberately last in the evidence packet. Do not copy the
original threshold-only JSON: it has failed scientific validation twice.

The selected hypothesis is **support-preserving variance control**. The final
JSON is accepted only if the proposed estimator is operationally different
from retained Round 06 and rejected Round 08:

- Let Round 06 first compute its sign-matched directional support for an active
  segment. Every action outside that exact support must retain weight zero.
- Perform the variance-control redistribution only among actions inside that
  support. A uniform reference, if used, must be uniform over the support, not
  over all scored actions.
- Give one exact, parameter-free formula for the redistribution. Derive any
  mixing coefficient deterministically from the observed support itself; do
  not introduce a threshold, sweep, temperature, exponent, or free constant.
- The redistributed weights must sum exactly to the detached segment advantage
  and retain its sign. Small-set, tied/empty-support, zero-advantage, and
  unscored-action behavior must be deterministic.
- The rule must differ from Round 06 on ordinary directional single-segment
  trajectories with at least two supported actions. Log the exact number of
  changed segments/trajectories and pre/post within-support dispersion; require
  non-zero activation before optimizer updates.

Return the required single JSON object. Any algorithm whose scientific change
is `S > 1e-4`, another threshold, or uniform mass over all scored actions is
invalid and must not be repeated.
