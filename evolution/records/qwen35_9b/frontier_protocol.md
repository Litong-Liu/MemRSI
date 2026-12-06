# Frontier-based learning-harness evolution

The evolution line keeps exactly one formally evaluated frontier. A new round
is diagnosed and proposed from that frontier, then starts both its policy and
round-local KL reference adapters from the frontier checkpoint. A candidate is
promoted only after the frozen 426-example formal evaluation; a rejected
candidate never becomes the parent of the next proposal or training run.

The primary ordering metric is frozen Llama judge mean. Rounded judge, token
F1, and exact match are reported as secondary diagnostics. The dataset,
exact-80 target key set, exact-10 schedule, reward, answer/retrieval harness,
seed, and inference harness remain unchanged across candidates. Prefix
contents are greedily rebuilt and hash-bound to a newly promoted parent
frontier; they may be reused only while that same frontier remains retained
after a rejected candidate.

Round 02 is the initial retained frontier:

- checkpoint: `round_02/.../step-10-final`
- adapter SHA-256: `bef04d38b383c3ed380fa43f10998ca6d18102d4292c7fce7fd963eedd1004c8`
- formal judge mean: `0.8591549295774648`
- rounded judge: `0.9154929577464789`
- token F1: `0.6888875688512158`
- exact match: `0.5093896713615024`

The earlier Round-03 and Round-04 runs that restarted from the original
initializer remain independent ablations and are not frontier evolution rounds.
The corrected frontier Round 03 reuses the valid Round-03 scientific proposal
(stateful five-turn chunks with trace-native LOAO), initializes from Round 02,
and uses a conservative learning rate of `2e-6` for ten optimizer steps.

Learning rates are positive, capped at `2e-6`, and non-increasing relative to
the parent frontier's candidate learning rate. A later round therefore cannot
silently restore the historical `1e-5`. The default remains `2e-6` for the
first ten-step continuation and should decay to `1e-6` when repeated accepted
continuations accumulate; any increase requires a separately declared
ablation and cannot enter the frontier path by default.

## Frontier Round 03 disposition

The corrected candidate completed ten steps from Round 02 with adapter SHA-256
`056f2c88075b4887bba4e105c5bd7fe8112a26d6ac83e9fc1e14eba0fe96256a`.
Its frozen 426-example result was judge mean `0.8485915492957746`, rounded
judge `0.8967136150234741`, token F1 `0.6985959456452334`, and exact match
`0.5211267605633803`.  Because the primary judge mean is below the Round-02
frontier value `0.8591549295774648`, the candidate is rejected.  Round 02
remains the frontier and is the initializer and diagnostic parent for the next
proposal; the rejected checkpoint is retained only as an auditable ablation.

## Frontier Round 04 disposition

Frontier Round 04 restarted from the retained Round-02 policy and round-local
KL reference and replaced unconstrained local advantages with session-level
final-state anchored action credit. The ordinary group-centered final-session
advantage is conserved as each trajectory's total action-credit mass; bounded
exact-replay LOAO marginals only route that mass among scored raw action spans.

The candidate completed ten steps with adapter SHA-256
`e0c282cad3e66b8d8127475591316b46c16251c130e4db0e6a341e6fdb8f6eb2`.
Its frozen result was judge mean `0.8697183098591549`, rounded judge
`0.9178403755868545`, token F1 `0.689908702484596`, and exact match
`0.5070422535211268`. The primary judge mean improved by
`0.010563380281690127`, so Round 04 is retained and replaces Round 02 as the
sole frontier.

The next candidate must initialize both policy and round-local KL reference
from the Round-04 checkpoint. Because a further accepted continuation now
accumulates on the frontier, its learning rate is fixed at `1e-6`. Prefixes
must be greedily rebuilt and hash-bound to Round 04 before training; the old
Round-02-bound prefix bank cannot be relabeled or silently reused.

## Frontier Round 05 disposition

Frontier Round 05 started from Round 04 and prioritized eligible UPDATE/DELETE
actions before ADD when allocating the unchanged four-action counterfactual
budget. The mechanism activated as intended: all 26 eligible UPDATE actions
were selected and scored, 15 had nonzero marginals, all ten activation gates
passed, and no extra rollout or scorer-call budget was introduced.

The candidate checkpoint SHA-256 is
`2a56d6ca6cfc2f08375545e1e3709d204818e805179563f7dbd51fef2a3651dd`.
Its frozen 426-example result was judge mean `0.8532863849765259`, rounded
judge `0.903755868544601`, token F1 `0.6748232527530312`, and exact match
`0.49765258215962443`. The judge mean is `0.016431924882629` below Round 04,
so the candidate is rejected. Operation-priority allocation is retained as an
auditable negative result, not as the next initializer.

Round 04 remains the sole frontier for Round 06. Both the policy and KL
reference must restart from Round 04 at learning rate at most `1e-6`. The
Round-05 exact-80 prefix cache is valid for reuse only if its Round-04
initializer binding and all prefix-affecting hashes remain exact; the rejected
Round-05 policy must never generate or parent Round-06 prefixes.
