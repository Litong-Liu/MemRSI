# Round-09 measured credit diagnostics for final Round-10 proposal

These counts are computed from all eight rank logs and all ten optimizer steps
of the retained Round-09 training run.

- Support-confined segments evaluated: 497.
- Active-segment scored-action counts: 1 -> 33, 2 -> 63, 3 -> 86, 4 -> 315.
- Segments with more than four scored actions: 0.
- Directional-support sizes: 0 -> 188, 1 -> 140, 2 -> 103, 3 -> 66.
- Eligible support-size >=2 segments: 169; weights effectively changed in 155.
- Logged action counterfactual pairs: 1,677.
- Pair difference signs: 868 positive, 373 negative, 436 exactly zero.
- Operation distribution: 1,670 ADD, 5 UPDATE, 2 DELETE.
- Scored eligible-QA counts per selected action:
  `{1:445, 2:398, 3:298, 4:223, 5:128, 6:59, 7:29, 8:13,
  9:12, 10:8, 11:23, 12:1, 13:6, 14:3, 15:1, 16:30}`.
- Mean absolute scalar difference is 0.0580935; maximum is 1.0.
- Zero-variance GRPO groups: 0; all ten policy activation gates passed.

The current scorer already materializes `full_values` and
`counterfactual_values` for every eligible QA when computing one selected
action's scalar `episode_difference`, then discards the per-QA delta vector.
Exposing that already-computed vector adds no model or scorer call. Any proposal
may use this fact, but must not claim that per-QA sign inconsistency itself was
already measured because old logs retained only the scalar aggregate.

The final proposal must have a deterministic high-coverage activation path on
this observed distribution. It cannot rely on fixed windows larger than the
existing four-ablation budget, the seven observed UPDATE/DELETE pairs, or only
the rare multi-segment subset.
