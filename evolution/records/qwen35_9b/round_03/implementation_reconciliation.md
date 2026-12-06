# Round 03 implementation reconciliation

Qwen proposed bounded five-turn manager decisions plus the retained
trace-native LOAO estimator.  Two literal details were reconciled to preserve
the causal task rather than introduce a second proposal.

1. Chunks are sequential decisions inside each G=8 trajectory.  Each chunk
   receives the exact bank produced by the preceding chunk.  Reinitializing
   every chunk from the pre-session prefix would erase manager state and would
   not be a valid temporal-granularity experiment.
2. The frozen full-session QA/behavior reward remains unchanged and is logged
   at the end of each trajectory.  For gradient-bearing action credit, a LOAO
   intervention compares the complete and omitted-action banks at the same
   post-chunk temporal boundary.  This prevents an early action from being
   compared against a later final-session state.

All action advantages across all chunks and all eight trajectories in a group
are centered together.  A fixed five-turn bound is used.  Dataset, exact-80
schedule, initializer, prefix cache, manager prompt, action schema, executor,
reward scorer, GME sidecar, learning rate, KL coefficient, sampling parameters,
and formal evaluation harness remain frozen.

The 32 TP1 vLLM workers serve every chunk group with a unique deterministic
seed and receipt.  The policy adapter is synchronized before the step and is
not changed between chunks; one optimizer update occurs only after every chunk
in the eight rank-local groups is complete.  Since chunk counts differ across
sessions/ranks, DDP suppresses intermediate collectives and performs the one
group-level all-reduce on each rank's final local backward pass.
