# Frontier Round 04 analysis

## Decision

The Round-04 candidate completed exactly ten optimizer steps from the retained
Round-02 frontier and was evaluated with the frozen 426-example MemGallery
formal harness. It is **retained** because the primary Llama-3.3 judge mean
improved from `0.8591549295774648` to `0.8697183098591549`. Round 04 is now the
sole frontier and is the policy initializer, round-local KL reference, and
diagnostic parent for the next evolution round.

- Training run: `frontier_r2_final_state_anchored_loao_exact10_20261027T015807Z`
- Parent and KL reference: Round-02 frontier, adapter SHA-256
  `bef04d38b383c3ed380fa43f10998ca6d18102d4292c7fce7fd963eedd1004c8`
- Candidate adapter SHA-256:
  `e0c282cad3e66b8d8127475591316b46c16251c130e4db0e6a341e6fdb8f6eb2`
- Learning rate: `2e-6`
- Fixed schedule SHA-256:
  `f04965840a4e4c6c6867c43799958c5695fb32b7031d826bdc955443a19641cd`
- Reused Round-02-bound exact-80 prefix SHA-256:
  `085101874cafdc614d6db1241cb9f334b52171798536ffc0323670295e0cdea0`

## Scientific modification

The candidate retained one session-level policy decision per trajectory and
the bounded final-state exact-replay LOAO measurements. Instead of treating
the standardized LOAO marginals as independent advantages, it conserved the
ordinary group-centered final-session trajectory advantage as the total credit
mass. The LOAO marginals only routed that fixed signed mass among eligible raw
action-token spans. Unscored and invalid actions remained masked; trajectories
with too few scored actions or tied directional mass used an exact conserving
uniform route. This added no policy rollout or scorer call relative to Round
02.

## Training diagnostics

| Step | Reward | QA F1 | KL/token | Grad norm | Active groups | Scored actions | Active trajectories |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5595 | 0.6091 | 0.000175 | 0.1489 | 8/8 | 160/350 | 47/64 |
| 2 | 0.5149 | 0.5447 | 0.000190 | 0.1402 | 8/8 | 202/415 | 51/64 |
| 3 | 0.4813 | 0.5434 | 0.000212 | 0.1681 | 8/8 | 167/446 | 48/64 |
| 4 | 0.5392 | 0.5841 | 0.000194 | 0.1484 | 8/8 | 162/517 | 51/64 |
| 5 | 0.6053 | 0.6426 | 0.000214 | 0.1552 | 8/8 | 169/465 | 53/64 |
| 6 | 0.5933 | 0.6380 | 0.000213 | 0.1285 | 8/8 | 182/515 | 56/64 |
| 7 | 0.4942 | 0.5321 | 0.000233 | 0.1422 | 8/8 | 155/491 | 48/64 |
| 8 | 0.6420 | 0.6704 | 0.000227 | 0.1377 | 8/8 | 183/566 | 58/64 |
| 9 | 0.5647 | 0.6268 | 0.000244 | 0.1453 | 8/8 | 163/420 | 47/64 |
| 10 | 0.4468 | 0.4951 | 0.000244 | 0.1703 | 8/8 | 187/426 | 52/64 |

The scheduled episodes differ by step, so raw reward and QA F1 rows are not a
fixed-set learning curve.

- Ten of ten optimizer steps and all atomic activation gates passed.
- Mean scheduled-batch reward was `0.54411`; mean QA F1 was `0.58863`.
- Mean KL/token was `0.0002148`; all gradient norms were finite with mean
  `0.14847`.
- Zero-variance groups: `0/80`. All `80/80` groups had active routed credit.
- Active trajectories: `511/640` (79.84%). Of these, 320 used directional
  routing, 185 used the small-set conserving route, and six used the tied-mass
  conserving route. No active trajectory had zero advantage.
- Scored and routed actions: `1,730/4,611` (37.52%). Maximum observed
  conservation residual was `2.22e-16`, far below the `1e-4` contract.
- The scored counterfactual pairs were ADD 1,721 and UPDATE 9, with no scored
  DELETE or NOOP pair. Seven of the nine UPDATE difference scores were exactly
  zero, one was positive (`0.05139`), and two were negative (`-0.01626` and
  `-0.00913`). The run therefore establishes severe non-ADD undermeasurement,
  but does not establish that UPDATE or DELETE deserves a positive reward
  bonus.
- Weighted trajectory truncation was 12.50%; no completion hit the configured
  8,192-token generation ceiling.
- Applied operations were ADD 5,692, UPDATE 38, DELETE 2, and NOOP 2. ADD
  therefore remained dominant at 99.27%.
- The bounded diagnostics made 1,730 scorer calls and 5,503 answer-QA calls.
  Their cumulative time across the eight parallel ranks was 1,814.4 seconds.

## Frozen formal evaluation

The unchanged manager/answer harness rebuilt all four test-dialogue banks,
used GME cosine Top-10 retrieval with original-round evidence, generated all
426 answers with the frozen Qwen3.5-9B answer setting, and used the frozen
Llama-3.3 rubric/cache.

| Checkpoint | Judge mean | Rounded judge | Token F1 | Exact match |
|---|---:|---:|---:|---:|
| Round-02 frontier | 0.85915 | 0.91549 | 0.68889 | **0.50939** |
| Frontier Round-04 candidate | **0.86972** | **0.91784** | **0.68991** | 0.50704 |
| Candidate minus frontier | **+0.01056** | +0.00235 | +0.00102 | -0.00235 |

The primary semantic metric improved while token F1 also increased slightly.
The small exact-match regression does not overturn promotion under the
predeclared ordering metric.

## Diagnosis for the next proposal

Conserving final-session advantage and using local counterfactuals only as a
routing signal repaired the semantic regression seen with unconstrained
five-turn chunk decisions. The remaining bottlenecks are that only 37.52% of
strict actions receive a counterfactual measurement, about one fifth of
trajectories remain ineligible, and the policy is still almost entirely
ADD-dominant. The next Qwen proposal must start from Round 04, preserve final
utility anchoring, and make one bounded change in temporal granularity or
credit assignment. It must not repeat the rejected dense chunking recipe or
alter the formal answer/retrieval harness. Because this is now a second
frontier continuation, the next learning rate is fixed at `1e-6`.
