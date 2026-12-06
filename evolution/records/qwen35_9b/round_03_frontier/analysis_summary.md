# Frontier Round 03 analysis

## Decision

The corrected Round-03 candidate completed exactly ten optimizer steps from
the retained Round-02 frontier and was evaluated on the frozen 426-example
MemGallery formal harness.  It is **rejected**: the primary Llama-3.3 judge
mean regressed, even though both lexical metrics improved.  Round 02 remains
the only retained frontier, and no later round may initialize from this
Round-03 checkpoint.

- Training run: `frontier_r2_chunked_loao_exact10_20261026T222015Z`
- Parent and KL reference: Round-02 frontier, adapter SHA-256
  `bef04d38b383c3ed380fa43f10998ca6d18102d4292c7fce7fd963eedd1004c8`
- Candidate adapter SHA-256:
  `056f2c88075b4887bba4e105c5bd7fe8112a26d6ac83e9fc1e14eba0fe96256a`
- Learning rate: `2e-6`
- Fixed schedule SHA-256:
  `f04965840a4e4c6c6867c43799958c5695fb32b7031d826bdc955443a19641cd`

## Scientific modification

The candidate retained trace-native LOAO but replaced one session-level policy
decision with contiguous stateful five-turn chunks.  Chunks within a trajectory
shared the evolving memory state, all 64 trajectories for a step were sampled
from one synchronized policy version, and the updated adapter was acknowledged
by all 32 vLLM rollout servers before the next step.

## Training diagnostics

- Ten of ten optimizer steps and all ten atomic activation gates passed.
- Mean scheduled-batch reward was `0.56006`; mean QA F1 was `0.59742`.
- Zero-variance groups: `0/80`; locally active groups: `73/80` (91.25%).
- LOAO credit pairs: `4,185/8,181` strict actions (51.16%).
- Trace-admitted policy decisions: `1,948`; trace-processing failures: `0`.
- Absolute policy-gradient advantage mass: `2,690.29`.
- Mean KL/token was `0.000248`, rising smoothly from `0.000192` to
  `0.000362`; all gradient norms were finite.
- Weighted trajectory truncation was 7.37%; max-length hits were 0.044%.
- Applied operations were ADD 9,294, UPDATE 189, DELETE 9, and NOOP 46.
  The policy therefore remained strongly ADD-dominant despite denser temporal
  decisions and local credit.

Raw per-step reward and F1 are not a learning curve because every step consumes
different scheduled episodes.

## Frozen formal evaluation

The unchanged manager/answer harness rebuilt all four test-dialogue banks,
used GME cosine Top-10 retrieval with original-round evidence, generated all
426 answers with the frozen Qwen3.5-9B answer setting, and used the frozen
Llama-3.3 rubric/cache.  The judge made 124 new calls and reused 302 cached
judgments.

| Checkpoint | Judge mean | Rounded judge | Token F1 | Exact match |
|---|---:|---:|---:|---:|
| Round-02 frontier | **0.85915** | **0.91549** | 0.68889 | 0.50939 |
| Frontier Round-03 candidate | 0.84859 | 0.89671 | **0.69860** | **0.52113** |
| Candidate minus frontier | -0.01056 | -0.01878 | +0.00971 | +0.01174 |

The candidate improved surface-form recall but harmed the semantic primary
metric.  This is a real retention failure rather than an incomplete run or an
evaluation mismatch.

## Diagnosis for the next proposal

Fine-grained chunking increased local-credit coverage and lexical answer
overlap, but applying many more temporally local decisions did not improve the
manager's final semantic memory utility.  A next candidate should not simply
continue this checkpoint or increase counterfactual budgets.  It must start
again from Round 02 and make one bounded change that better anchors local
credit to session-level final utility, reduces noisy/redundant local updates,
or mixes temporal granularities without multiplying unconstrained policy
decisions.  The frozen reward, data/order, seed, manager-visible schema,
executor semantics, answer/retrieval harness, and formal evaluation remain
unchanged.  Learning rate stays positive, at most `2e-6`, and no greater than
the retained frontier candidate rate.

