#!/usr/bin/env python3
"""
episode_rollout.py — the episode rollout engine used by train_manager_grpo_episodes.py
and generate_expert_trajectories.py, so the rollout mechanics exist in exactly
one place.

WHAT ONE CALL TO rollout_episode() DOES
---------------------------------------
Given one episode row and a policy model, runs G parallel rollouts:

    banks[g] = EpisodeBank(prefix records)            # identical start, g=1..G
    for turn t in segment_turns:
        prompts[g]   = banks[g].prompt_for(obs_t)     # live, diverging banks
        completions  = policy.generate(prompts)       # ONE batched call
        action_logs  = banks[g].apply(obs_t, completions[g])
    return per-rollout: turns (prompt/completion/action_log/token counts)
           + final records

Generation details:
    * temperature sampling (1.0 for training/pilot; 0 => greedy for eval)
    * stop-after-JSON: generation halts once EVERY sequence in the batch
      contains a balanced manager-action JSON. The cap max_new_tokens still
      applies as a safety net.
    * per-completion token counting for the length penalty: tokens up to and
      including the sequence's own EOS if it emitted one, else everything it
      generated before the batch stop. A sequence that finishes its JSON but
      does not emit EOS keeps accumulating counted tokens — deliberately, so
      the policy is rewarded for learning to STOP.

compute_episode_rewards() then turns checkpoint scores into the final reward:

    R_g = mean_F1_g * (1 - lambda_len * mean_t(tokens_{g,t} / max_new_tokens))
"""

from __future__ import annotations
import re

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from memengine.operation import manager_pixels  # OPTIONAL pixel_instruction mode (no-op otherwise)

from episode_memory_env import (
    CheckpointScorer,
    EpisodeBank,
    GMEEmbeddingCache,
    localize_episode_turn_images,
    load_processed_dialogs,
    prefix_records_for_episode,
)
from memory_ops import (
    has_complete_actions_json,
    normalize_images,
    parse_manager_action,
    parse_manager_batch,
)
from action_counterfactuals import (
    CanonicalExecutorTrace,
    capture_canonical_executor_trace,
)


# =============================================================================
# 1. Stop-after-JSON stopping criterion
# =============================================================================

class ManagerJsonBatchStop(StoppingCriteria):
    """
    Halt generation once every sequence in the batch contains a valid manager
    action JSON (predicate: parse_manager_action(completion).valid).

    `prompt_length` is the LEFT-PADDED common prompt length, so
    input_ids[:, prompt_length:] is exactly the generated part.
    """

    def __init__(self, tokenizer: Any, prompt_length: int, check_every: int = 8,
                 require_wrapped: bool = False):
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        self.check_every = max(1, int(check_every))
        # require_wrapped: stop only once a balanced top-level {"actions": [...]}
        # exists. Needed in SESSION mode so a long multi-action batch is not cut
        # short when its first inner action object happens to balance early.
        self.require_wrapped = bool(require_wrapped)
        self._step = 0

    def _done(self, c: str) -> bool:
        if self.require_wrapped:
            return has_complete_actions_json(c)
        return parse_manager_action(c).valid

    def __call__(self, input_ids: torch.LongTensor, scores: Any, **kwargs: Any) -> bool:
        # Decoding the whole batch every step is wasteful; check periodically.
        self._step += 1
        if self._step % self.check_every:
            return False

        completions = self.tokenizer.batch_decode(
            input_ids[:, self.prompt_length:], skip_special_tokens=True
        )
        return all(self._done(c) for c in completions)


def _actions_phantom_tail(actions: Sequence[Any], allowed_images: set,
                          run_length: int = 3) -> bool:
    """
    True when the LAST ``run_length`` parsed actions each cite at least one
    image and NONE of their cited img_ids/paths fall inside ``allowed_images``
    — the distinct-record runaway signature (the policy invents incrementing
    image ids; exact-duplicate detection never fires because each record
    differs). NOTE deliberately looser than the phantom-frac PENALTY (which
    flags any single corrupted identifier): the STOP criterion requires the
    tail to be entirely disconnected from the prompt, so a mere path typo on a
    real image never kills a rollout.
    """
    tail = list(actions)[-run_length:]
    if len(tail) < run_length:
        return False
    for action in tail:
        memory = action.memory if isinstance(getattr(action, "memory", None), dict) else None
        if not memory:
            return False
        refs = []
        for img in normalize_images(memory):
            refs.extend(
                v for v in (str(img.get(k, "") or "").strip() for k in ("img_id", "path"))
                if v
            )
        if not refs or any(v in allowed_images for v in refs):
            return False
    return True


def phantom_tail_run(completion: str, allowed_images: set,
                     run_length: int = 3) -> bool:
    """Pure-text wrapper of _actions_phantom_tail (offline tests / tooling)."""
    return _actions_phantom_tail(
        parse_manager_batch(completion).actions, allowed_images, run_length
    )


class ManagerTrainLoopGuard(StoppingCriteria):
    """
    Per-row stopping for TRAINING rollouts (session-mode GRPO).

    Unlike ManagerJsonBatchStop — which halts on balanced JSON and is right for
    greedy prefix/eval decoding — training rollouts must be free to stop
    THEMSELVES with EOS: stopping is exactly the behavior GRPO is shaping, and
    cutting a rollout at its closing brace would hide whether it would have
    emitted EOS. This guard only kills rollouts that are already pathological,
    so a runaway does not burn the whole max_new_tokens budget:

      * loop guard:    >= dup_stop actions dropped as exact duplicates by
        parse_manager_batch's dedup (the SFT loop stamps verbatim copies);
      * op cap:        >= op_cap parsed actions (inference bails at >40 ops);
      * phantom tail:  last phantom_run actions all cite fabricated images
        (per-row ``allowed_images``) — catches the distinct-record runaway
        (many distinct actions up to the token cap with no duplicates).

    A row the guard stops did NOT stop itself; ``guard_stop_len[row]`` records
    how many tokens the row had generated when the guard fired, so the caller
    can ignore the pad-with-EOS tokens generate() appends after a row finishes
    and never mistake padding for a genuine EOS.
    """

    def __init__(self, tokenizer: Any, prompt_length: int, check_every: int = 16,
                 dup_stop: int = 2, op_cap: int = 48,
                 allowed_images: Optional[List[set]] = None,
                 phantom_run: int = 3):
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        self.check_every = max(1, int(check_every))
        self.dup_stop = int(dup_stop)
        self.op_cap = int(op_cap)
        self.allowed_images = allowed_images   # one set per row, or None
        self.phantom_run = int(phantom_run)
        self.guard_stop_len: Dict[int, int] = {}
        self._step = 0

    def __call__(self, input_ids: torch.LongTensor, scores: Any,
                 **kwargs: Any) -> torch.Tensor:
        self._step += 1
        n_rows = input_ids.shape[0]
        done = torch.zeros(n_rows, dtype=torch.bool, device=input_ids.device)
        if self._step % self.check_every:
            return done

        gen_len = int(input_ids.shape[1] - self.prompt_length)
        completions = self.tokenizer.batch_decode(
            input_ids[:, self.prompt_length:], skip_special_tokens=True
        )
        for i, completion in enumerate(completions):
            if i in self.guard_stop_len:
                done[i] = True            # keep the row marked finished
                continue
            batch = parse_manager_batch(completion)
            dups = int(getattr(batch, "duplicates_dropped", 0) or 0)
            phantom_runaway = (
                self.allowed_images is not None
                and i < len(self.allowed_images)
                and _actions_phantom_tail(
                    batch.actions, self.allowed_images[i], self.phantom_run
                )
            )
            if dups >= self.dup_stop or len(batch.actions) >= self.op_cap \
                    or phantom_runaway:
                self.guard_stop_len[i] = gen_len
                done[i] = True
        return done


# =============================================================================
# 2. Rollout data structures
# =============================================================================

@dataclass
class TurnRecord:
    """Everything the trainer needs about one decision of one rollout."""
    turn_index: int                      # index within the dialogue
    prompt: str
    completion: str
    num_completion_tokens: int           # for the length penalty (see module doc)
    action_log: Dict[str, Any]           # valid_action / applied_operation / delta
    requested_operation: str
    prompt_num_tokens: int = 0            # exact unpadded generation prompt length
    padded_prompt_num_tokens: int = 0     # exact batched generation input width
    batch_generated_num_tokens: int = 0   # output_ids width minus padded prompt
    batch_full_sequence_num_tokens: int = 0  # actual output_ids tensor width
    emitted_eos: bool = True             # sequence stopped itself with EOS
    stopped_by_guard: bool = False       # ManagerTrainLoopGuard cut it (loop/op-cap)
    behavior: Optional[Dict[str, Any]] = None  # completion_behavior() stats
    # pixel_instruction mode only: image files whose placeholders are in `prompt` (in order);
    # needed to rebuild the exact inputs for the policy / reference log-prob passes.
    image_paths: List[str] = field(default_factory=list)
    # Populated only for explicitly enabled fixed-action difference rewards.
    # Defaults stay empty so ordinary V1/V2/session rollouts do not retain a
    # second copy of every live bank and related-memory prompt.
    pre_action_records: Optional[List[Dict[str, Any]]] = None
    related_old_memories: Optional[List[Dict[str, Any]]] = None
    new_observation: Optional[Any] = None
    # Immutable online executor ledger used by the trace-native LOAO path.
    executor_trace: Optional[CanonicalExecutorTrace] = None


@dataclass
class EpisodeRollout:
    """One of the G rollouts of an episode."""
    rollout_index: int
    turns: List[TurnRecord] = field(default_factory=list)
    final_records: List[Dict[str, Any]] = field(default_factory=list)
    # filled by compute_episode_rewards():
    mean_f1: float = 0.0
    length_frac: float = 0.0             # mean_t tokens_t / max_new_tokens
    reward: float = 0.0
    per_qa: List[Dict[str, Any]] = field(default_factory=list)
    scoring_seconds: float = 0.0         # checkpoint-scoring latency (cost log)
    behavior: Dict[str, Any] = field(default_factory=dict)  # reward components


def counterfactual_state_snapshot(
    records: Sequence[Dict[str, Any]],
    related: Sequence[Dict[str, Any]],
    *,
    enabled: bool,
) -> tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]]:
    """Deep-copy the exact pre-decision executor state only when requested."""
    if not enabled:
        return None, None
    return (
        [copy.deepcopy(row) for row in records],
        [copy.deepcopy(row) for row in related],
    )


# =============================================================================
# 3. Batched generation for one turn
# =============================================================================

def generate_turn_completions(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    max_prompt_length: int,
    max_new_tokens: int,
    temperature: float,
    stop_after_json: bool,
    require_wrapped_json: bool = False,
    loop_guard: bool = False,
    loop_guard_dup_stop: int = 2,
    loop_guard_op_cap: int = 48,
    loop_guard_allowed_images: Optional[List[set]] = None,
    top_p: float = 1.0,
    observations: Any = None,
) -> List[Dict[str, Any]]:
    """
    One batched generate over the G prompts of a turn.

    ``observations`` (the new observation(s) every prompt of this call was built from) is only
    used in the OPTIONAL pixel_instruction mode: each prompt gets its `pixels:` lines and the
    image tensors are fed to the model. Each result then also carries the final "prompt" and its
    "image_paths". With the original prompt this argument is ignored and nothing changes.

    Returns per-sequence {"completion": str, "num_tokens": int,
    "emitted_eos": bool, "stopped_by_guard": bool}.

    Token counting: up to and including the sequence's own EOS if present,
    else all tokens generated before the batch (or that row's guard) stopped.
    ``loop_guard`` adds ManagerTrainLoopGuard (per-row duplicate-action /
    op-cap / phantom-tail stop) — use it for training rollouts so repetition
    loops do not run to the token cap; pad tokens appended after a guard stop
    are excluded from the row's completion and never counted as an emitted
    EOS. ``loop_guard_allowed_images`` (one set per row) enables the
    phantom-tail stop: a row whose last actions all cite fabricated images is
    a distinct-record runaway that the exact-duplicate stop cannot catch.
    """
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    prompts = list(prompts)
    image_paths_per_prompt: List[List[str]] = [[] for _ in prompts]
    if observations is not None and manager_pixels.enabled():
        pixelized = [manager_pixels.insert_pixel_lines(p, observations) for p in prompts]
        prompts = [p for p, _ in pixelized]
        image_paths_per_prompt = [paths for _, paths in pixelized]
        batch = manager_pixels.build_inputs(manager_pixels.active_processor(), prompts,
                                            image_paths_per_prompt)
    else:
        batch = tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
    prompt_lengths = batch["attention_mask"].sum(dim=1).tolist()
    if any(length > max_prompt_length for length in prompt_lengths):
        raise ValueError(
            f"manager prompt length(s) {prompt_lengths} exceed "
            f"max_prompt_length={max_prompt_length}; refusing to drop the "
            "manager instructions"
        )
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in batch.items()}
    prompt_len = batch["input_ids"].shape[1]

    do_sample = temperature and temperature > 0
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": bool(do_sample),
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        # Qwen2-VL-Instruct ships generation_config top_k=1 / top_p=0.001
        # (greedy-equivalent); kwargs that omit them inherit them, so
        # "sampling" at any temperature silently collapses to argmax (all
        # rollouts identical, zero group variance). Neutralize both explicitly
        # whenever we mean to sample.
        gen_kwargs["top_p"] = float(top_p)
        gen_kwargs["top_k"] = 0

    criteria: List[StoppingCriteria] = []
    if stop_after_json:
        criteria.append(
            ManagerJsonBatchStop(tokenizer, prompt_len, require_wrapped=require_wrapped_json)
        )
    guard: Optional[ManagerTrainLoopGuard] = None
    if loop_guard:
        guard = ManagerTrainLoopGuard(
            tokenizer, prompt_len,
            dup_stop=loop_guard_dup_stop, op_cap=loop_guard_op_cap,
            allowed_images=loop_guard_allowed_images,
        )
        criteria.append(guard)
    if criteria:
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList(criteria)

    with torch.no_grad():
        output_ids = model.generate(**batch, **gen_kwargs)

    eos_id = tokenizer.eos_token_id
    batch_generated_len = int(output_ids.shape[1] - prompt_len)
    batch_full_sequence_len = int(output_ids.shape[1])
    results = []
    for i in range(output_ids.shape[0]):
        gen_ids = output_ids[i, prompt_len:]

        # Tokens generate() appended after this row's guard stop are padding
        # (pad_token_id may equal eos_id) — cut them before looking for EOS.
        limit = int(gen_ids.shape[0])
        guard_fired = guard is not None and i in guard.guard_stop_len
        if guard_fired:
            limit = min(limit, int(guard.guard_stop_len[i]))
        row_ids = gen_ids[:limit]

        # Count tokens up to (incl.) own EOS; pad after EOS is not generation.
        emitted_eos = False
        n_tokens = int(row_ids.shape[0])
        if eos_id is not None:
            eos_pos = (row_ids == eos_id).nonzero(as_tuple=True)[0]
            if eos_pos.numel() > 0:
                emitted_eos = True
                n_tokens = int(eos_pos[0].item()) + 1

        completion = tokenizer.decode(row_ids, skip_special_tokens=True)
        results.append({
            "completion": completion,
            "num_tokens": int(n_tokens),
            "prompt_num_tokens": int(prompt_lengths[i]),
            "padded_prompt_num_tokens": int(prompt_len),
            "batch_generated_num_tokens": batch_generated_len,
            "batch_full_sequence_num_tokens": batch_full_sequence_len,
            "row_effective_full_sequence_num_tokens": int(prompt_len + n_tokens),
            "emitted_eos": emitted_eos,
            # A row that reached EOS in the same check window the guard fired
            # in stopped itself; the guard flag is only for rows with no EOS.
            "stopped_by_guard": bool(guard_fired and not emitted_eos),
            "prompt": prompts[i],
            "image_paths": list(image_paths_per_prompt[i]),
        })

    return results


def allowed_image_identifiers(
    observation: Any,
    related: Optional[Sequence[Dict[str, Any]]] = None,
) -> set:
    """
    Every img_id and path the manager may legitimately cite in this decision:
    the images of the incoming observation(s) plus those of the related
    memories shown in the prompt. Anything outside this set is a FABRICATED
    reference (the SFT policy increments img ids past the real ones, e.g.
    citing D2_IMG_006 when the session ends at D2_IMG_005).
    """
    allowed: set = set()
    obs_list = observation if isinstance(observation, (list, tuple)) else [observation]
    for source in list(obs_list) + list(related or []):
        if not isinstance(source, dict):
            continue
        for img in normalize_images(source):
            for key in ("img_id", "path"):
                value = str(img.get(key, "") or "").strip()
                if value:
                    allowed.add(value)
    return allowed


def completion_behavior(completion: str, emitted_eos: bool,
                        stopped_by_guard: bool,
                        allowed_images: Optional[set] = None) -> Dict[str, Any]:
    """
    Deterministic stop/loop/truncation statistics of ONE manager completion,
    computed with the SAME parser inference uses (parse_manager_batch):

      truncated          {"actions": [ opened but never balanced (token cap or
                         guard cut a mid-list loop)
      duplicates_dropped exact-duplicate action dicts removed by parse dedup
      dup_frac           duplicates / (duplicates + kept actions)
      emitted_eos        the policy stopped ITSELF with EOS
      stopped_by_guard   ManagerTrainLoopGuard killed it (loop / op-cap)
      phantom_frac       image refs whose img_id AND path both fall outside
                         `allowed_images` / all image refs (0 when allowed_images
                         is None or the completion cites no images)

    Pure CPU string work — reusable by reward computation and offline tests.
    """
    batch = parse_manager_batch(completion)
    dups = int(getattr(batch, "duplicates_dropped", 0) or 0)
    n_actions = len(batch.actions)

    phantom_refs = 0
    total_refs = 0
    if allowed_images is not None:
        for action in batch.actions:
            memory = action.memory if isinstance(action.memory, dict) else None
            if not memory:
                continue
            for img in normalize_images(memory):
                ids = [str(img.get(k, "") or "").strip() for k in ("img_id", "path")]
                ids = [v for v in ids if v]
                if not ids:
                    continue
                total_refs += 1
                # EVERY non-empty identifier must match the prompt's canonical
                # strings. The model only ever needs to COPY them, so a valid
                # img_id paired with a corrupted path (dropped underscore,
                # missing dialogue dir — run 11845283's answerer skips) is
                # degraded provenance, not a formatting freedom.
                if any(v not in allowed_images for v in ids):
                    phantom_refs += 1

    return {
        "truncated": bool(getattr(batch, "truncated", False)),
        "duplicates_dropped": dups,
        "num_actions": n_actions,
        "dup_frac": dups / max(1, dups + n_actions),
        "emitted_eos": bool(emitted_eos),
        "stopped_by_guard": bool(stopped_by_guard),
        "parse_valid": bool(batch.valid),
        "phantom_refs": phantom_refs,
        "total_image_refs": total_refs,
        "phantom_frac": phantom_refs / max(1, total_refs),
    }


# =============================================================================
# 4. Episode rollout
# =============================================================================

def rollout_episode(
    model: Any,
    tokenizer: Any,
    episode_row: Dict[str, Any],
    cache: GMEEmbeddingCache,
    data_dir: str,
    num_generations: int,
    related_topk: int = 10,
    max_prompt_text_chars: int = 700,
    max_prompt_length: int = 4096,
    max_new_tokens: int = 320,
    temperature: float = 1.0,
    stop_after_json: bool = True,
    capture_counterfactual_state: bool = False,
) -> List[EpisodeRollout]:
    """
    Run G rollouts of one episode. All banks start from the IDENTICAL prefix
    bank (GRPO group comparability) and diverge through the manager's sampled
    actions.
    """
    prefix = prefix_records_for_episode(episode_row, data_dir)

    banks = [
        EpisodeBank(
            prefix_records=prefix,
            cache=cache,
            related_topk=related_topk,
            max_prompt_text_chars=max_prompt_text_chars,
        )
        for _ in range(num_generations)
    ]
    rollouts = [EpisodeRollout(rollout_index=g) for g in range(num_generations)]

    start_turn = int(episode_row["start_turn"])

    segment = localize_episode_turn_images(
        episode_row["segment_turns"], data_dir, episode_row["data_name"]
    )
    for local_t, obs in enumerate(segment):
        # 1) prompts from the LIVE (diverging) banks
        prompts_related = [bank.prompt_for(obs) for bank in banks]
        prompts = [p for p, _ in prompts_related]

        # 2) one batched generate across the G rollouts
        gen = generate_turn_completions(
            model=model,
            tokenizer=tokenizer,
            observations=obs,
            prompts=prompts,
            max_prompt_length=max_prompt_length,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_after_json=stop_after_json,
        )

        # 3) apply each rollout's action to its own bank
        for g, bank in enumerate(banks):
            completion = gen[g]["completion"]
            related = prompts_related[g][1]
            pre_records, related_snapshot = counterfactual_state_snapshot(
                bank.records, related, enabled=capture_counterfactual_state
            )
            parsed_batch = (
                parse_manager_batch(completion)
                if capture_counterfactual_state else None
            )
            action_log = bank.apply(
                obs, parsed_batch if parsed_batch is not None else completion, related
            )
            executor_trace = None
            if capture_counterfactual_state:
                executor_trace = capture_canonical_executor_trace(
                    completion=completion,
                    parsed_batch=parsed_batch,
                    pre_records=pre_records or [],
                    related_old_memories=related_snapshot or [],
                    new_observation=copy.deepcopy(obs),
                    post_records=bank.records,
                    action_log=action_log,
                    stopped_by_guard=bool(gen[g].get("stopped_by_guard", False)),
                )

            rollouts[g].turns.append(
                TurnRecord(
                    turn_index=start_turn + local_t,
                    prompt=gen[g].get("prompt", prompts[g]),
                    image_paths=list(gen[g].get("image_paths", [])),
                    completion=completion,
                    num_completion_tokens=gen[g]["num_tokens"],
                    action_log=action_log,
                    requested_operation=str(
                        action_log.get("requested_operation", "")
                    ),
                    emitted_eos=bool(gen[g].get("emitted_eos", False)),
                    stopped_by_guard=bool(gen[g].get("stopped_by_guard", False)),
                    pre_action_records=pre_records,
                    related_old_memories=related_snapshot,
                    new_observation=(copy.deepcopy(obs) if capture_counterfactual_state else None),
                    executor_trace=executor_trace,
                )
            )

    for g, bank in enumerate(banks):
        rollouts[g].final_records = [copy.deepcopy(r) for r in bank.records]

    return rollouts


# =============================================================================
# 4b. SESSION-level rollout (one batch decision per whole session)
# =============================================================================

def _group_turns_by_session(turns: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Contiguous per-session groups of processed observations."""
    groups: List[List[Dict[str, Any]]] = []
    cur_sid = None
    for rec in turns:
        meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
        sid = meta.get("session_id")
        if not sid:
            did = str(rec.get("dialogue_id", "") or "")
            sid = did.split(":")[0] if ":" in did else did
        if sid != cur_sid:
            groups.append([])
            cur_sid = sid
        groups[-1].append(rec)
    return groups


def build_prefix_bank(
    model: Any,
    tokenizer: Any,
    episode_row: Dict[str, Any],
    cache: GMEEmbeddingCache,
    data_dir: str,
    related_topk: int,
    max_prompt_text_chars: int,
    max_prompt_length: int,
    max_new_tokens: int,
    prefix_policy: str = "greedy_manager",
) -> EpisodeBank:
    """
    Build the prefix bank shared by all G rollouts of a session episode.

    prefix_policy:
      "greedy_manager" (default, user preference: the manager ALWAYS decides):
          run the CURRENT policy GREEDILY (temperature 0) over every prior
          session, one batch decision per session, on a single bank. Deterministic
          given the current weights, so all G rollouts of this step start from the
          IDENTICAL prefix (GRPO group comparability) while still being built by
          the manager rather than blind-ADD.
      "blind_add":
          ADD every prior turn verbatim (baseline anchor).
    """
    prefix_turns = prefix_records_for_episode(episode_row, data_dir)

    if prefix_policy == "blind_add" or not prefix_turns:
        return EpisodeBank(
            prefix_records=prefix_turns, cache=cache,
            related_topk=related_topk, max_prompt_text_chars=max_prompt_text_chars,
        )

    bank = EpisodeBank(
        prefix_records=[], cache=cache,
        related_topk=related_topk, max_prompt_text_chars=max_prompt_text_chars,
    )
    model.eval()
    for sess_turns in _group_turns_by_session(prefix_turns):
        prompt, related = bank.prompt_for(sess_turns)
        gen = generate_turn_completions(
            model=model, tokenizer=tokenizer, prompts=[prompt], observations=sess_turns,
            max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens,
            temperature=0.0, stop_after_json=True, require_wrapped_json=True,
        )
        bank.apply(sess_turns, gen[0]["completion"], related)
    return bank


def rollout_session_episode(
    model: Any,
    tokenizer: Any,
    episode_row: Dict[str, Any],
    cache: GMEEmbeddingCache,
    data_dir: str,
    num_generations: int,
    related_topk: int = 10,
    max_prompt_text_chars: int = 700,
    max_prompt_length: int = 16384,
    max_new_tokens: int = 8192,
    temperature: float = 1.0,
    stop_after_json: bool = True,
    prefix_policy: str = "greedy_manager",
    prefix_records: Optional[List[Dict[str, Any]]] = None,
    loop_guard: bool = False,
    loop_guard_dup_stop: int = 2,
    loop_guard_op_cap: int = 48,
    top_p: float = 1.0,
    capture_counterfactual_state: bool = False,
    external_generation: Optional[
        Callable[..., List[Dict[str, Any]]]
    ] = None,
) -> List[EpisodeRollout]:
    """
    G rollouts of ONE session episode. All banks start from the IDENTICAL prefix
    bank (built once, per prefix_policy), then make ONE batch decision over the
    whole session segment. The segment is the entire session, so this is a single
    generate + single apply per rollout (no per-turn loop).

    ``prefix_records`` bypasses build_prefix_bank with a precomputed snapshot
    (see rollforward_dialogue_prefixes — one greedy pass per dialogue per epoch
    instead of one per prior session per episode). ``loop_guard`` enables the
    per-row duplicate/op-cap stop AND disables the balanced-JSON batch stop for
    the sampled rollouts, so stopping (EOS) is observed, not imposed — set it
    for training; leave it off to keep the legacy pilot behavior.
    """
    if prefix_records is None:
        prefix_bank = build_prefix_bank(
            model=model, tokenizer=tokenizer, episode_row=episode_row, cache=cache,
            data_dir=data_dir, related_topk=related_topk,
            max_prompt_text_chars=max_prompt_text_chars,
            max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens,
            prefix_policy=prefix_policy,
        )
        prefix_records = [copy.deepcopy(r) for r in prefix_bank.records]

    banks = [
        EpisodeBank(
            prefix_records=prefix_records, cache=cache,
            related_topk=related_topk, max_prompt_text_chars=max_prompt_text_chars,
        )
        for _ in range(num_generations)
    ]
    rollouts = [EpisodeRollout(rollout_index=g) for g in range(num_generations)]

    segment = localize_episode_turn_images(
        episode_row["segment_turns"], data_dir, episode_row["data_name"]
    )
    start_turn = int(episode_row["start_turn"])

    # One prompt per rollout over the WHOLE session, one batched generate.
    prompts_related = [bank.prompt_for(segment) for bank in banks]
    prompts = [p for p, _ in prompts_related]
    allowed_per_row = [
        allowed_image_identifiers(segment, rel) for _, rel in prompts_related
    ]
    if external_generation is None:
        gen = generate_turn_completions(
            model=model, tokenizer=tokenizer, prompts=prompts, observations=segment,
            max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_after_json=stop_after_json and not loop_guard,
            require_wrapped_json=True,
            loop_guard=loop_guard,
            loop_guard_dup_stop=loop_guard_dup_stop,
            loop_guard_op_cap=loop_guard_op_cap,
            loop_guard_allowed_images=allowed_per_row,
            top_p=top_p,
        )
    else:
        # The recovery P-step uses persistent vLLM workers.  Prompt construction,
        # parsing, memory application, rewards, and backward remain here; only
        # token generation is delegated.  Pixel-manager prompts are deliberately
        # unsupported by this text-token endpoint and fail closed rather than
        # silently dropping images.
        if manager_pixels.enabled():
            raise RuntimeError(
                "external vLLM rollout does not support pixel_instruction manager prompts"
            )
        gen = external_generation(
            prompts=prompts,
            allowed_images=allowed_per_row,
            max_prompt_length=max_prompt_length,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            loop_guard=loop_guard,
            loop_guard_dup_stop=loop_guard_dup_stop,
            loop_guard_op_cap=loop_guard_op_cap,
        )
        if len(gen) != num_generations:
            raise RuntimeError(
                f"external rollout returned {len(gen)} rows, expected {num_generations}"
            )

    for g, bank in enumerate(banks):
        completion = gen[g]["completion"]
        related = prompts_related[g][1]
        pre_records, related_snapshot = counterfactual_state_snapshot(
            bank.records, related, enabled=capture_counterfactual_state
        )
        parsed_batch = (
            parse_manager_batch(completion)
            if capture_counterfactual_state else None
        )
        action_log = bank.apply(
            segment, parsed_batch if parsed_batch is not None else completion, related
        )
        executor_trace = None
        if capture_counterfactual_state:
            executor_trace = capture_canonical_executor_trace(
                completion=completion,
                parsed_batch=parsed_batch,
                pre_records=pre_records or [],
                related_old_memories=related_snapshot or [],
                new_observation=copy.deepcopy(segment),
                post_records=bank.records,
                action_log=action_log,
                stopped_by_guard=bool(gen[g].get("stopped_by_guard", False)),
            )
        rollouts[g].turns.append(
            TurnRecord(
                turn_index=start_turn,
                prompt=gen[g].get("prompt", prompts[g]),
                image_paths=list(gen[g].get("image_paths", [])),
                completion=completion,
                num_completion_tokens=gen[g]["num_tokens"],
                prompt_num_tokens=gen[g]["prompt_num_tokens"],
                padded_prompt_num_tokens=gen[g]["padded_prompt_num_tokens"],
                batch_generated_num_tokens=gen[g]["batch_generated_num_tokens"],
                batch_full_sequence_num_tokens=gen[g]["batch_full_sequence_num_tokens"],
                action_log=action_log,
                requested_operation=str(action_log.get("applied_operation", "")),
                emitted_eos=bool(gen[g].get("emitted_eos", True)),
                stopped_by_guard=bool(gen[g].get("stopped_by_guard", False)),
                behavior=completion_behavior(
                    completion,
                    emitted_eos=bool(gen[g].get("emitted_eos", True)),
                    stopped_by_guard=bool(gen[g].get("stopped_by_guard", False)),
                    allowed_images=allowed_image_identifiers(segment, related),
                ),
                pre_action_records=pre_records,
                related_old_memories=related_snapshot,
                new_observation=(
                    copy.deepcopy(segment) if capture_counterfactual_state else None
                ),
                executor_trace=executor_trace,
            )
        )
        rollouts[g].final_records = [copy.deepcopy(r) for r in bank.records]

    return rollouts


def bounded_session_chunks(
    turns: Sequence[Dict[str, Any]], chunk_turns: int
) -> List[List[Dict[str, Any]]]:
    """Split one session into nonempty contiguous turn-bounded chunks."""
    if isinstance(chunk_turns, bool) or not isinstance(chunk_turns, int) \
            or chunk_turns < 1:
        raise ValueError("chunk_turns must be a positive integer")
    values = list(turns)
    if not values:
        raise ValueError("chunked session rollout requires at least one turn")
    return [values[start:start + chunk_turns]
            for start in range(0, len(values), chunk_turns)]


def rollout_chunked_session_episode(
    model: Any,
    tokenizer: Any,
    episode_row: Dict[str, Any],
    cache: GMEEmbeddingCache,
    data_dir: str,
    num_generations: int,
    chunk_turns: int = 5,
    related_topk: int = 10,
    max_prompt_text_chars: int = 700,
    max_prompt_length: int = 16384,
    max_new_tokens: int = 8192,
    temperature: float = 1.0,
    stop_after_json: bool = True,
    prefix_policy: str = "greedy_manager",
    prefix_records: Optional[List[Dict[str, Any]]] = None,
    loop_guard: bool = False,
    loop_guard_dup_stop: int = 2,
    loop_guard_op_cap: int = 48,
    top_p: float = 1.0,
    capture_counterfactual_state: bool = False,
    external_generation: Optional[
        Callable[..., List[Dict[str, Any]]]
    ] = None,
) -> List[EpisodeRollout]:
    """Run G stateful trajectories through contiguous bounded session chunks.

    All trajectories start from the exact same frozen pre-session prefix.  A
    trajectory's bank then evolves online across chunks, so chunk ``j`` sees
    precisely the state produced by that trajectory's earlier chunks.  The
    manager prompt, action schema, executor, and final-session reward semantics
    are unchanged; only the number and temporal scope of policy decisions
    changes.
    """
    if prefix_records is None:
        prefix_bank = build_prefix_bank(
            model=model, tokenizer=tokenizer, episode_row=episode_row, cache=cache,
            data_dir=data_dir, related_topk=related_topk,
            max_prompt_text_chars=max_prompt_text_chars,
            max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens,
            prefix_policy=prefix_policy,
        )
        prefix_records = [copy.deepcopy(record) for record in prefix_bank.records]

    banks = [
        EpisodeBank(
            prefix_records=prefix_records, cache=cache,
            related_topk=related_topk, max_prompt_text_chars=max_prompt_text_chars,
        )
        for _ in range(num_generations)
    ]
    rollouts = [EpisodeRollout(rollout_index=index)
                for index in range(num_generations)]
    localized = localize_episode_turn_images(
        episode_row["segment_turns"], data_dir, episode_row["data_name"]
    )
    chunks = bounded_session_chunks(localized, chunk_turns)
    episode_start = int(episode_row["start_turn"])

    for chunk_position, observation in enumerate(chunks):
        prompts_related = [bank.prompt_for(observation) for bank in banks]
        prompts = [prompt for prompt, _ in prompts_related]
        allowed_per_row = [
            allowed_image_identifiers(observation, related)
            for _, related in prompts_related
        ]
        if external_generation is None:
            generated = generate_turn_completions(
                model=model,
                tokenizer=tokenizer,
                prompts=prompts,
                observations=observation,
                max_prompt_length=max_prompt_length,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                stop_after_json=stop_after_json and not loop_guard,
                require_wrapped_json=True,
                loop_guard=loop_guard,
                loop_guard_dup_stop=loop_guard_dup_stop,
                loop_guard_op_cap=loop_guard_op_cap,
                loop_guard_allowed_images=allowed_per_row,
                top_p=top_p,
            )
        else:
            if manager_pixels.enabled():
                raise RuntimeError(
                    "external vLLM rollout does not support pixel_instruction manager prompts"
                )
            generated = external_generation(
                prompts=prompts,
                allowed_images=allowed_per_row,
                max_prompt_length=max_prompt_length,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                loop_guard=loop_guard,
                loop_guard_dup_stop=loop_guard_dup_stop,
                loop_guard_op_cap=loop_guard_op_cap,
                rollout_group_index=chunk_position,
            )
            if len(generated) != num_generations:
                raise RuntimeError(
                    f"external rollout returned {len(generated)} rows, "
                    f"expected {num_generations}"
                )

        chunk_start = episode_start + chunk_position * chunk_turns
        for rollout_index, bank in enumerate(banks):
            result = generated[rollout_index]
            completion = result["completion"]
            related = prompts_related[rollout_index][1]
            pre_records, related_snapshot = counterfactual_state_snapshot(
                bank.records, related, enabled=capture_counterfactual_state
            )
            parsed_batch = (
                parse_manager_batch(completion)
                if capture_counterfactual_state else None
            )
            action_log = bank.apply(
                observation,
                parsed_batch if parsed_batch is not None else completion,
                related,
            )
            executor_trace = None
            if capture_counterfactual_state:
                executor_trace = capture_canonical_executor_trace(
                    completion=completion,
                    parsed_batch=parsed_batch,
                    pre_records=pre_records or [],
                    related_old_memories=related_snapshot or [],
                    new_observation=copy.deepcopy(observation),
                    post_records=bank.records,
                    action_log=action_log,
                    stopped_by_guard=bool(result.get("stopped_by_guard", False)),
                )
            behavior = completion_behavior(
                completion,
                emitted_eos=bool(result.get("emitted_eos", True)),
                stopped_by_guard=bool(result.get("stopped_by_guard", False)),
                allowed_images=allowed_image_identifiers(observation, related),
            )
            behavior.update({
                "chunk_position": chunk_position,
                "chunk_start_turn": chunk_start,
                "chunk_num_turns": len(observation),
            })
            rollouts[rollout_index].turns.append(
                TurnRecord(
                    turn_index=chunk_start,
                    prompt=result.get("prompt", prompts[rollout_index]),
                    image_paths=list(result.get("image_paths", [])),
                    completion=completion,
                    num_completion_tokens=result["num_tokens"],
                    prompt_num_tokens=result["prompt_num_tokens"],
                    padded_prompt_num_tokens=result["padded_prompt_num_tokens"],
                    batch_generated_num_tokens=result["batch_generated_num_tokens"],
                    batch_full_sequence_num_tokens=result["batch_full_sequence_num_tokens"],
                    action_log=action_log,
                    requested_operation=str(action_log.get("applied_operation", "")),
                    emitted_eos=bool(result.get("emitted_eos", True)),
                    stopped_by_guard=bool(result.get("stopped_by_guard", False)),
                    behavior=behavior,
                    pre_action_records=pre_records,
                    related_old_memories=related_snapshot,
                    new_observation=(
                        copy.deepcopy(observation)
                        if capture_counterfactual_state else None
                    ),
                    executor_trace=executor_trace,
                )
            )

    for rollout_index, bank in enumerate(banks):
        rollouts[rollout_index].final_records = [
            copy.deepcopy(record) for record in bank.records
        ]
    return rollouts


def rollforward_dialogue_prefixes(
    model: Any,
    tokenizer: Any,
    data_name: str,
    episode_rows: Sequence[Dict[str, Any]],
    cache: GMEEmbeddingCache,
    data_dir: str,
    related_topk: int = 10,
    max_prompt_text_chars: int = 700,
    max_prompt_length: int = 16384,
    max_new_tokens: int = 8192,
    external_generation: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[int, List[Dict[str, Any]]]:
    """
    ONE greedy pass of the CURRENT policy over a dialogue's sessions in order,
    snapshotting the bank right before each episode's session starts.

    Returns {episode start_turn: prefix records}. Equivalent to
    build_prefix_bank(prefix_policy="greedy_manager") for every episode of the
    dialogue, but costs one greedy generation per session per epoch instead of
    one per (episode x prior session). Prefixes taken mid-epoch are shared by
    all G rollouts of an episode (GRPO comparability holds); they lag the
    policy by at most one epoch, which is the deliberate price of the speedup.
    Sessions without QAs have no episode row but still feed the bank, exactly
    like build_prefix_bank. The loop guard stays ON here so a greedy loop is
    cut and salvaged the same way inference's stop-guard + salvage would.
    """
    wanted = {int(ep["start_turn"]) for ep in episode_rows}
    if not wanted:
        return {}
    last_start = max(wanted)

    turns = load_processed_dialogs(data_name, data_dir)
    bank = EpisodeBank(
        prefix_records=[], cache=cache,
        related_topk=related_topk, max_prompt_text_chars=max_prompt_text_chars,
    )
    prefixes: Dict[int, List[Dict[str, Any]]] = {}
    cursor = 0
    if external_generation is None:
        model.eval()
    for sess_turns in _group_turns_by_session(turns):
        if cursor in wanted:
            prefixes[cursor] = [copy.deepcopy(r) for r in bank.records]
        if cursor >= last_start:
            break
        prompt, related = bank.prompt_for(sess_turns)
        session_started = time.time()
        old_bank_count = len(bank.records)
        print(
            f"[prefix:{data_name}] start_turn={cursor} turns={len(sess_turns)} "
            f"bank={old_bank_count} related={len(related)} prompt_chars={len(prompt)}",
            flush=True,
        )
        try:
            if external_generation is None:
                result = generate_turn_completions(
                    model=model, tokenizer=tokenizer, prompts=[prompt],
                    observations=sess_turns,
                    max_prompt_length=max_prompt_length,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0, stop_after_json=True,
                    require_wrapped_json=True, loop_guard=True,
                    loop_guard_allowed_images=[
                        allowed_image_identifiers(sess_turns, related)
                    ],
                )[0]
            else:
                result = external_generation(
                    prompt=prompt,
                    observation=sess_turns,
                    allowed_images=allowed_image_identifiers(sess_turns, related),
                    data_name=data_name,
                    start_turn=cursor,
                    max_prompt_length=max_prompt_length,
                    max_new_tokens=max_new_tokens,
                )
                if not isinstance(result, dict):
                    raise RuntimeError("external prefix generation returned a non-object")
            completion = str(result["completion"])
            generated_tokens = int(result["num_tokens"])
            emitted_eos = bool(result["emitted_eos"])
            stopped_by_guard = bool(result["stopped_by_guard"])
        except ValueError as exc:
            # Parity with inference: an over-long manager prompt is caught and
            # becomes an honest fallback (blind-ADD the session observations via
            # the parse-failure path), never a crashed training run.
            print(f"[prefix:{data_name}] turn {cursor}: {exc}; blind-ADD fallback",
                  flush=True)
            completion = ""
            generated_tokens = 0
            emitted_eos = False
            stopped_by_guard = False
        bank.apply(sess_turns, completion, related)
        print(
            f"[prefix:{data_name}] done start_turn={cursor} "
            f"tokens={generated_tokens} eos={emitted_eos} guard={stopped_by_guard} "
            f"bank={old_bank_count}->{len(bank.records)} "
            f"seconds={time.time() - session_started:.1f}",
            flush=True,
        )
        cursor += len(sess_turns)

    missing = sorted(wanted - set(prefixes))
    if missing:
        raise RuntimeError(
            f"{data_name}: no session boundary at start_turn(s) {missing} — "
            "episodes file and processed dialogue turns disagree"
        )
    return prefixes


# =============================================================================
# 5. Rewards
# =============================================================================

_NAME_SPAN_RE = re.compile(r"\b[A-Z][a-zA-Z'\u2019-]{3,}(?:\s+[A-Z][a-zA-Z'\u2019-]{2,})*\b")
_NAME_SPAN_BLOCKLIST = {
    "return", "json", "only", "add", "update", "noop", "delete", "user",
    "assistant", "image", "images", "metadata", "actions", "operation",
    "existing", "memories", "incoming", "conversation", "known", "entities",
    # common capitalized sentence-starters / fillers (not taught names)
    "also", "lovely", "thanks", "thank", "great", "sounds", "sure", "yes",
    "okay", "hello", "that", "this", "these", "those", "what", "how", "when",
    "where", "why", "which", "here", "there", "yesterday", "today", "tomorrow",
    "please", "maybe", "well", "good", "nice", "right", "just", "still",
    # sentence-initial function words from sentence-form gold answers
    "after", "before", "because", "during", "while", "then", "first",
    "second", "third", "both", "none", "either", "neither", "every", "some",
    "many", "most", "other", "another", "consider", "about", "around",
    "since", "until", "unless", "although", "though", "however", "therefore",
}


def _extract_name_spans(text: str) -> set:
    """Heuristic taught-name spans (capitalized words/phrases) from the session
    segment. Noise is harmless: the SAME target set is used for every rollout of
    the group, so uncoverable spans shift all rewards equally and cancel in the
    group-relative advantage. Only DIFFERENTIAL coverage moves the gradient."""
    spans = set()
    for m in _NAME_SPAN_RE.finditer(text or ""):
        s = m.group(0).strip()
        words = s.lower().split()
        if all(w in _NAME_SPAN_BLOCKLIST for w in words):
            continue
        spans.add(s.lower())
    return spans


def compute_episode_rewards(
    scorer: CheckpointScorer,
    episode_row: Dict[str, Any],
    rollouts: Sequence[EpisodeRollout],
    length_penalty: float = 0.2,
    max_new_tokens: int = 320,
    reward_form: str = "multiplicative",
    truncation_penalty: float = 0.0,
    duplicate_penalty: float = 0.0,
    no_eos_penalty: float = 0.0,
    phantom_image_penalty: float = 0.0,
    wording_penalty: float = 0.0,
    category_balance_weight: float = 0.0,
    name_targets_source: str = "segment",
) -> None:
    """
    Fill mean_f1 / length_frac / reward / per_qa on each rollout (in place).

    reward_form="multiplicative" (legacy, doc 2.2):
        R_g = max(0, mean_F1_g * (1 - lambda_len * length_frac_g))

    reward_form="additive_behavior" (post-SFT session GRPO): QA accuracy stays
    the dominant term; the diagnosed SFT pathologies — truncation, verbatim
    action loops, failure to emit EOS — subtract from it. Additive (not
    multiplicative) so the behavior signal survives groups whose F1 ties, and
    UNclamped so two failed rollouts still order correctly:

        R_g = mean_F1_g
              - truncation_penalty     * frac_turns_truncated
              - duplicate_penalty      * mean_turn_dup_frac
              - no_eos_penalty         * frac_turns_without_EOS
              - phantom_image_penalty  * mean_turn_phantom_frac
              - length_penalty         * length_frac      (absolute here)

    phantom_frac = fabricated image references (img_id/path outside the
    session's observations + shown related memories — the policy invents
    incrementing img ids). Requires turns to carry completion_behavior()
    stats (session rollouts do).

    Optional additive-form extensions (2026-08-31, defaults 0.0 = legacy reward):
      wording_penalty * (1 - name_coverage): name_coverage = fraction of
        capitalized name spans from the session segment (sliced from the shared
        rollout prompt after "New incoming conversation:") that appear verbatim
        in the rollout's record texts — targets the diagnosed TTL synonym drift
        (taught names paraphrased away: Frangipani -> plumeria).
      category_balance_weight (lambda): qa_term = (1-lambda)*micro_F1 +
        lambda*macro_category_F1 — micro stays dominant; the small macro slice
        gives low-count categories a bounded voice without letting them hurt
        the overall F1 (both terms are F1 on the same answers).
    """
    name_targets: set = set()
    if wording_penalty > 0.0:
        # "segment": capitalized spans from the incoming session text (heuristic).
        # "gold": spans from the episode's TRAIN-split gold answers — denser and
        #   exact; no test leakage (test dialogues never enter training) and no
        #   policy-input leakage (gold reaches the policy only through the scalar
        #   reward, the same channel mean-F1 already uses). Non-name golds
        #   (image ids, dates, Yes/No) yield no spans by construction.
        # "union": both.
        if name_targets_source in ("segment", "union"):
            for ro in rollouts:
                if ro.turns:
                    p = ro.turns[0].prompt or ""
                    i = p.find("New incoming conversation:")
                    if i >= 0:
                        name_targets |= _extract_name_spans(p[i:])
                    break
        if name_targets_source in ("gold", "union"):
            for qa_row in episode_row.get("qa_group", []) or []:
                name_targets |= _extract_name_spans(str(qa_row.get("gold_answer") or ""))
    for ro in rollouts:
        t0 = time.time()
        out = scorer.score_group(
            records=ro.final_records,
            qa_group=episode_row["qa_group"],
            speaker_a=episode_row["speaker_a"],
            speaker_b=episode_row["speaker_b"],
        )
        ro.mean_f1 = float(out["mean_f1"])
        ro.per_qa = out["per_qa"]

        qa_term = ro.mean_f1
        macro_f1 = None
        if category_balance_weight > 0.0 and ro.per_qa:
            by_cat: Dict[str, List[float]] = {}
            for q in ro.per_qa:
                by_cat.setdefault(str(q.get("category") or "?").upper(), []).append(float(q.get("f1", 0.0)))
            macro_f1 = sum(sum(v) / len(v) for v in by_cat.values()) / len(by_cat)
            lam = float(category_balance_weight)
            qa_term = (1.0 - lam) * ro.mean_f1 + lam * macro_f1

        name_coverage = None
        if wording_penalty > 0.0 and name_targets:
            blob = " ".join(str(r.get("text", "")) for r in ro.final_records).lower()
            hit = sum(1 for s in name_targets if s in blob)
            name_coverage = hit / len(name_targets)

        if ro.turns:
            ro.length_frac = float(
                sum(t.num_completion_tokens for t in ro.turns)
                / (len(ro.turns) * max(1, max_new_tokens))
            )
        else:
            ro.length_frac = 0.0

        if reward_form == "additive_behavior":
            behaviors = [t.behavior or completion_behavior(
                t.completion, t.emitted_eos, t.stopped_by_guard
            ) for t in ro.turns]
            n = max(1, len(behaviors))
            trunc_frac = sum(1.0 for b in behaviors if b["truncated"]) / n
            dup_frac = sum(b["dup_frac"] for b in behaviors) / n
            no_eos_frac = sum(0.0 if b["emitted_eos"] else 1.0 for b in behaviors) / n
            phantom_frac = sum(b.get("phantom_frac", 0.0) for b in behaviors) / n
            ro.behavior = {
                "macro_f1": macro_f1,
                "name_coverage": name_coverage,
                "name_targets": len(name_targets),
                "trunc_frac": trunc_frac,
                "dup_frac": dup_frac,
                "no_eos_frac": no_eos_frac,
                "phantom_frac": phantom_frac,
                "phantom_refs": sum(b.get("phantom_refs", 0) for b in behaviors),
                "total_image_refs": sum(b.get("total_image_refs", 0) for b in behaviors),
                "guard_stops": sum(1 for b in behaviors if b["stopped_by_guard"]),
                "duplicates_dropped": sum(b["duplicates_dropped"] for b in behaviors),
                "num_actions": sum(b["num_actions"] for b in behaviors),
            }
            ro.reward = (
                qa_term
                - truncation_penalty * trunc_frac
                - duplicate_penalty * dup_frac
                - no_eos_penalty * no_eos_frac
                - phantom_image_penalty * phantom_frac
                - length_penalty * ro.length_frac
            )
            if name_coverage is not None:
                ro.reward -= wording_penalty * (1.0 - name_coverage)
        else:
            ro.reward = ro.mean_f1 * (1.0 - length_penalty * ro.length_frac)
            ro.reward = max(0.0, ro.reward)

        ro.scoring_seconds = round(time.time() - t0, 2)  # cost monitoring


def group_advantages(
    rewards: Sequence[float], eps: float = 1e-6
) -> List[float]:
    """A_g = (R_g - mean) / (std + eps) — plain GRPO within-group normalization."""
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = var ** 0.5
    return [(r - mean) / (std + eps) for r in rewards]
