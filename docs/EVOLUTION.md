# Recursive policy–harness evolution

Starting from the SC-GRPO manager (E0), each round of evolution

1. assembles a **diagnostic report** for the current frontier: per-step training statistics
   (reward, F1, KL, gradient norm, active groups, scored actions), operation counts, credit
   conservation residuals, per-category judge scores of the formal evaluation, and the outcomes of
   earlier rounds, together with the relevant trainer source files;
2. asks the **proposer** for exactly one revision of the harness, returned as a JSON object with
   the hypothesis, the measured bottleneck, the exact estimator, its invariants, tests, logging,
   and a runtime activation gate;
3. implements the revision as a new trainer mode with unit tests, then **trains** the frontier
   for a fixed budget of ten optimizer steps (8 groups × 8 rollouts each) with the revision;
4. runs the **formal evaluation** on Mem-Gallery (426 questions) and retains the revision only
   if the judge mean strictly improves on the frontier. A rejected candidate never becomes a
   parent; the learning rate never increases from parent to child.

## Proposer

`evolution/run_proposer.py` runs one proposal session with a local vLLM engine (BF16, greedy,
262,144-token context) on one GPU with at least 120 GiB free:

```bash
python evolution/run_proposer.py --code-root . --round 9 \
  --prompt evolution/records/qwen35_9b/round_09_frontier/proposer_prompt.md \
  --evidence protocol=evolution/records/qwen35_9b/frontier_protocol.md \
  --evidence frontier_state=evolution/records/qwen35_9b/frontier_state.json \
  --evidence trainer=benchmark/train_memr1/train_manager_grpo_episodes.py \
  --model models/Qwen3.5-9B --output-dir runs/proposer/round_09
```

Each `--evidence LABEL=PATH` is appended to the prompt between `### BEGIN LABEL` and
`### END LABEL` markers. The proposal must be a single JSON object with exactly the 16 keys listed in
the script; malformed replies get up to two repair turns. The output directory receives the
assembled prompt, the evidence manifest (sizes and SHA-256 of every file), every raw response, the
proposal, and a receipt.

## Retained revisions and rejected attempts

Every revision is a value of `--credit_assignment` in `benchmark/train_memr1/train_manager_grpo_episodes.py`;
the estimators live in `loao_action_credit.py`, `action_counterfactuals.py`, and
`action_difference_rewards.py`. Each round starts both the policy and its KL reference from its
parent.

| Paper | Records | `--credit_assignment` | Parent | LR | Judge |
|---|---|---|---|---|---:|
| E0 | – | `session` (SC-GRPO) | SFT | 1e-5 | 85.62 |
| E1 | `round_02` | `loao_action_v1` | E0 | 1e-5 | 85.92 |
| E2 | `round_04_frontier` | `final_state_anchored_loao_v1` | E1 | 2e-6 | 86.97 |
| E3 | `round_06_frontier` | `final_state_anchored_loao_v1_with_adaptive_boundaries` | E2 | 1e-6 | 87.21 |
| E4 | `round_09_frontier` | `final_state_anchored_loao_v1_with_support_confined_variance_control` | E3 | 1e-6 | 88.03 |
| A2 | `round_03` | `loao_action_v1`, `--granularity chunked_session --session_chunk_turns 5` | E0 | 1e-5 | 84.15 |
| A3 | `round_03_frontier` | as A2 | E1 | 2e-6 | 84.86 |
| A4 | `round_05_frontier` | `final_state_anchored_loao_v1_with_operation_priority` | E2 | 1e-6 | 85.33 |
| A5 | `round_07_frontier` | `final_state_anchored_loao_v1_with_density_aware_adaptive_boundaries` | E3 | 1e-6 | 83.57 |
| A6 | `round_08_frontier` | `final_state_anchored_loao_v1_with_confidence_aware_shrinkage` | E3 | 1e-6 | 86.74 |
| A7 | `round_10_frontier` | `final_state_anchored_loao_v1_with_per_qa_sign_coherence` | E4 | 1e-6 | 85.09 |
| A8 | `round_11_frontier` | `final_state_anchored_loao_v1_with_provenance_coalition_interaction` | E4 | 1e-6 | – |
| A9 | `round_12_frontier` | `fixed_order_canonical_ordered_prefix_omission_path_v3` | E4 | 1e-6 | 85.74 |
| A10 | `round_13_frontier` | `final_state_anchored_loao_v1_with_state_transition_trunk_branch` | E4 | 1e-6 | 87.21 |

A8 stopped at its activation gate before the first update. The trainer accumulated the modes round
by round; to reproduce one round bit for bit, use the trainer revision recorded in that round's
records.

What the retained modes compute, per transaction of a session rollout with group-normalized
advantage A:

- **E1** replays the executor from the same pre-session bank with one action left out (at most 4
  actions and 16 question re-answers per rollout, restricted to questions whose evidence the action
  touches), standardizes these leave-one-action-out (LOAO) marginals within the group, clips them
  to ±3 and re-centers them, and spreads each action's credit over its tokens.
- **E2** keeps A as the trajectory's total credit and uses the LOAO marginals only to route it among
  the scored actions (uniformly when fewer than four actions are scored), so credit sums to A.
- **E3** splits the transaction into segments that end at each `UPDATE`/`DELETE`, divides A
  equally over the segments that contain a scored action, and routes each share within its segment
  as in E2; unscored segments get none.
- **E4** keeps E3's segments and zero mask; within each segment it routes the share only over the
  actions whose marginals agree in sign with it, mixing uniform and marginal-proportional weights
  with weight c = 1 / (1 + std of the raw marginals) on the marginal-proportional part.

Each optimizer step is preceded by a DDP-global activation gate (active groups, scored actions,
credit pairs, non-zero policy-gradient mass, token-level credit conservation, exact trace
reconstruction, finite gradients); a failed gate writes a report and stops before the update.

## Training a round

The LOAO modes run synchronously on 8 DDP ranks (`--ddp --ddp_expected_world_size 8
--ddp_gpus_per_rank 1 --ddp_global_episodes_per_step 8`), each rank owning one group, with three
services:

- a pool of vLLM servers that generate rollouts from the current adapter and receive the updated
  adapter after every step (`--vllm-rollout-pool-manifest`; `manager_hp_vllm_rollout.py`);
- the reward answerer: Qwen3.5-9B in BF16 behind vLLM, exposed through
  `authenticated_vllm_remote_gateway.py` and reached through a local
  `authenticated_vllm_loopback_proxy.py` (`--answerer_backend vllm-openai --reward-scorer-*`);
- the GME embedding sidecar, `gme_embedding_sidecar.py`, which runs under the GME overlay
  (`--reward-gme-*`).

The service flags take integrity manifests and receipts (model file hashes, overlay file hashes,
the service's job, host, and port) that the trainer verifies before use; their formats are defined
by `reward_scorer_contract.py` and `gme_sidecar_contract.py`. Set `MEMRSI_SERVICE_HOST_REGEX` to
restrict which hostnames services may advertise. The cluster launchers that started these services
are specific to the original cluster and are not part of this repository.

Flags shared by the evolution rounds (in addition to the service flags and the per-round
`--credit_assignment`, `--learning_rate`, `--init_adapter_path`, and `--ref_adapter_path`):

```text
--episodes_jsonl benchmark/episodes/episodes_train15_grpo_session_hierarchical_v1.jsonl
--model_name_or_path models/Qwen3.5-9B --policy_arch qwen3_5 --bf16
--granularity session --prefix_policy greedy_manager --prefix_refresh epoch
--num_generations 8 --episodes_per_step 8 --num_train_epochs 1 --max_optimizer_steps 10 --beta 0.03
--loao_max_ablations_per_rollout 4 --loao_max_answer_qa_calls_per_rollout 16
--loao_min_scored_actions 4 --loao_min_scored_fraction 0.30 --loao_adv_clip 3.0 --loao_zero_var_eps 1e-6
--loao_activation_min_active_group_fraction 0.50 --loao_activation_min_scored_action_fraction 0.05
--loao_activation_min_credit_pairs 4 --loao_activation_min_pg_abs_mass 1e-8
--loao_activation_max_token_mass_residual 1e-8
--reward_version r3 --reward_form additive_behavior --length_penalty 0.05 --truncation_penalty 0.1
--duplicate_penalty 0.1 --no_eos_penalty 0.05 --wording_penalty 0.1 --name_targets_source gold
--category_balance_weight 0.15 --phantom_image_penalty 0.2 --validity_penalty 0.1
--temperature 1.0 --top_p 1.0 --related_topk 10 --max_prompt_length 24576 --max_new_tokens 8192
--answerer_backend vllm-openai --answerer_think off --answerer_num_ctx 32768 --answerer_max_tokens 256
--truncation_tokenizer <local Qwen2.5-7B-Instruct tokenizer>
--loop_guard_dup_stop 2 --loop_guard_op_cap 48 --save_steps 0 --epoch-end-checkpoint-only --seed 42
```

with `MEMENGINE_ENCODER=gme`, `MEMORY_R1_MANAGER_PROMPT_VERSION=original`, and
`MEMORY_R1_RECONCILIATION_PACKET=related_v1` in the environment. The ten steps use the first ten
batches of the seed-42 DDP schedule over the 181 episodes, and the prefix banks for those 80
episodes are built greedily by the parent and bound by hash (`--prefix_cache_*`).

## Records

`evolution/records/qwen35_9b/` is the audit trail of the 9B run:

- `frontier_protocol.md`, `frontier_state.json`, `EVOLUTION_EXPERIENCE.md`: the promotion rule, the
  final frontier, and a summary of every round;
- per round: `proposer_prompt.md` and repair prompts, `proposal.json` and its receipt,
  `implementation_reconciliation.md` (how the implementation maps onto the proposal),
  `train_config.json`, `analysis_summary.md` (the diagnostics of the run), and
  `formal_disposition.json` (the evaluation result and the retain/reject decision).

`evolution/records/fixed_e4_control/` is the control that trains the final E4 mode directly from the
SFT adapter for 104 steps, without evolution. Paths in the records are written relative to symbolic
roots (`$FSX`, `$HOME`) of the original cluster.
