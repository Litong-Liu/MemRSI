#!/usr/bin/env python3
"""
build_manager_episodes.py — build the SC-GRPO training episodes.

WHAT THIS SCRIPT DOES
---------------------
Converts each dialogue file into a sequence of EPISODES for sequential-decision
manager training (one row per session in --granularity session, the setting
used by the paper).

For one dialogue (episodes NEVER cross dialogue files):

    accumulated = []
    episode_start = 0
    for turn t in 0..N-1 (chronological):
        accumulated += QAs whose completion_turn == t
        if len(accumulated) >= qa_group_size:          # CHECKPOINT
            emit episode {turns [episode_start..t], qa_group=accumulated}
            accumulated = []
            episode_start = t + 1
    # end of dialogue:
    if accumulated:                                     # leftover (<group size)
        emit final episode {turns [episode_start..N-1], qa_group=accumulated}
    # if no leftover QAs, trailing turns after the last checkpoint carry no
    # reward and are NOT emitted (logged in stats as untrained_trailing_turns).

A QA "completes" at the turn where its LAST clue has been seen:
    completion_turn(qa) = max over clues of ( FIRST turn index matching that clue )
(first occurrence = the evidence exists in the bank from then on; max = all
clues seen). Clue -> turn mapping reuses build_manager_rollouts.clue_to_turn_indices
(exact dialogue-id match, image-id variants, fuzzy substring fallback).

QAs with NO resolvable clue are excluded and reported in stats (same exclusion
as the old builder, where they never produced a rollout row either).

WHAT EACH OUTPUT ROW CONTAINS (one row = one episode)
-----------------------------------------------------
    rollout_type            "manager_episode"
    data_name / dialog_file / sample_id
    episode_index           0-based within the dialogue
    start_turn / end_turn   inclusive indices into the processed dialogue
    num_turns               end_turn - start_turn + 1
    num_prefix_turns        == start_turn. The episode env rebuilds the prefix
                            bank by blind-ADDing processed turns [0..start_turn)
                            from the source dialogue (single source of truth;
                            prefix records are deliberately NOT duplicated into
                            this file).
    segment_turns           full observation records for [start_turn..end_turn]
                            exactly as produced by run_bench.process_conversation
                            (the same records inference-time MemoryR1Store sees)
    qa_group                list of QAs scored at this episode's checkpoint:
                            {qa_index, qa_id, question, gold_answer, category,
                             session_id, clue, completion_turn,
                             question_image, image_caption}
    speaker_a / speaker_b   for the answer prompt (mirror run_mm_bench)
    qa_group_size_config    the --qa_group_size used at build time

WHAT IS REUSED (no logic re-implemented)
----------------------------------------
    run_bench.process_conversation          observation records (incl. images)
    build_manager_rollouts.get_selected_qas QA <-> split-row matching
    build_manager_rollouts.build_turn_index_maps / clue_to_turn_indices
                                            clue -> turn resolution
    build_manager_rollouts.{read_json, read_jsonl_or_json, normalize_point,
                            ensure_list, flatten_list, json_safe,
                            group_split_rows_by_data_name,
                            patch_run_bench_data_paths, autodetect_data_dir}

WHAT IS DELIBERATELY NOT STORED
-------------------------------
    * NO precomputed related_old_memories / prompt: the manager prompt depends
      on the LIVE bank state during the rollout, so it is built online by
      episode_memory_env.py with the same retriever inference uses.
    * NO previous_memory_records / remaining_dialogue_records: the env rebuilds
      the prefix; nothing is appended after the checkpoint.

USAGE
-----
Build the paper's episodes (CPU is fine; no models are loaded):
    python benchmark/train_memr1/build_manager_episodes.py \
        --split_file benchmark/splits/file_order_train15_grpo.jsonl \
        --output_file benchmark/episodes/episodes_train15_grpo_session.jsonl \
        --granularity session --overwrite

Structural audit only (no output file written):
    python benchmark/train_memr1/build_manager_episodes.py \
        --split_file benchmark/splits/file_order_train15_grpo.jsonl \
        --granularity session --audit_only
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

# --- path setup: same convention as every train_memr1 script -----------------
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_DIR = os.path.dirname(THIS_DIR)
REPO_ROOT = os.path.dirname(BENCHMARK_DIR)
RUN_DIR = os.path.join(BENCHMARK_DIR, "run")
for p in (REPO_ROOT, BENCHMARK_DIR, RUN_DIR, THIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

# Reuse the old builder's helpers (it imports run_bench as rb internally).
import build_manager_rollouts as bmr  # noqa: E402
import run_bench as rb  # noqa: E402

from memory_ops import json_safe  # noqa: E402


# =============================================================================
# 1. QA completion turns
# =============================================================================

def qa_completion_turn(
    qa: Dict[str, Any],
    dialogue_map: Dict[str, List[int]],
    image_map: Dict[str, List[int]],
) -> Tuple[int, List[Dict[str, Any]]]:
    """
    completion_turn = max over clues of (FIRST turn index matching that clue).

    Returns (completion_turn, unmatched_clues). completion_turn = -1 when no
    clue resolves (QA is excluded from training).
    """
    clues = bmr.flatten_list(qa.get("clue", []))
    first_occurrences: List[int] = []
    unmatched: List[Dict[str, Any]] = []

    for clue in clues:
        indices = bmr.clue_to_turn_indices(
            clue=clue,
            dialogue_map=dialogue_map,
            image_map=image_map,
        )
        if indices:
            first_occurrences.append(min(int(i) for i in indices))
        else:
            unmatched.append({"clue": clue, "question": qa.get("question", "")})

    if not first_occurrences:
        return -1, unmatched

    return max(first_occurrences), unmatched


# =============================================================================
# 2. Episode construction for one dialogue
# =============================================================================

def build_episodes_for_dataset(
    data_name: str,
    split_rows: Sequence[Dict[str, Any]],
    data_dir: str,
    qa_group_size: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Returns (episode_rows, stats) for one dialogue file.
    """
    dialog_path = os.path.join(data_dir, "dialog", f"{data_name}.json")
    if not os.path.exists(dialog_path):
        raise FileNotFoundError(f"Dialog file not found: {dialog_path}")

    dataset = bmr.read_json(dialog_path)
    character_profile = dataset.get("character_profile", {}) or {}
    sample_id = character_profile.get("name", data_name)

    # Speakers: mirror run_mm_bench exactly.
    if character_profile.get("name"):
        speaker_a = f"user ({character_profile.get('name')})"
    else:
        speaker_a = "user"
    # Same rule as run_bench (evaluation): human-human dialogues such as LoCoMo carry a
    # character_profile["speaker_b_label"] like "friend (Nate)"; everything else stays "assistant".
    speaker_b = character_profile.get("speaker_b_label") or "assistant"

    # Canonical observation records — the SAME records the inference-time
    # MemoryR1MMMemoryStore receives, including resolved image paths.
    processed_dialogs = rb.process_conversation(
        dataset.get("multi_session_dialogues", []),
        data_dir=data_dir,
        character_profile=character_profile,
    )
    num_turns_total = len(processed_dialogs)

    selected_qas = bmr.get_selected_qas(dataset, split_rows)

    dialogue_map, image_map = bmr.build_turn_index_maps(processed_dialogs)

    # ---- map every QA to its completion turn --------------------------------
    completion_map: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    excluded_qas: List[Dict[str, Any]] = []
    all_unmatched_clues: List[Dict[str, Any]] = []

    for qa_idx, qa, split_row in selected_qas:
        turn, unmatched = qa_completion_turn(qa, dialogue_map, image_map)
        all_unmatched_clues.extend(
            {**u, "qa_index": qa_idx} for u in unmatched
        )

        if turn < 0:
            excluded_qas.append(
                {"qa_index": qa_idx, "question": qa.get("question", "")}
            )
            continue

        qa_id = split_row.get(
            "qa_id", split_row.get("id", f"{data_name}::qa_{qa_idx:04d}")
        )
        completion_map[turn].append(
            {
                "qa_index": int(qa_idx),
                "qa_id": qa_id,
                "question": qa.get("question", ""),
                "gold_answer": qa.get("answer", ""),
                "category": bmr.normalize_point(
                    qa.get("point", qa.get("category", ""))
                ),
                "session_id": qa.get("session_id", ""),
                "clue": bmr.ensure_list(qa.get("clue", [])),
                "completion_turn": int(turn),
                # Answer-path fields (raw/unresolved question_image;
                # the scorer resolves it against run_bench.IMAGE_DIR).
                "question_image": qa.get("question_image", "") or "",
                "image_caption": qa.get("image_caption", "") or "",
            }
        )

    # ---- chronological sweep with counter-based checkpoints -----------------
    episodes: List[Dict[str, Any]] = []
    accumulated: List[Dict[str, Any]] = []
    episode_start = 0

    def emit(end_turn: int) -> None:
        episodes.append(
            {
                "rollout_type": "manager_episode",
                "data_name": data_name,
                "dialog_file": os.path.relpath(dialog_path, REPO_ROOT),
                "sample_id": sample_id,
                "episode_index": len(episodes),
                "start_turn": int(episode_start),
                "end_turn": int(end_turn),
                "num_turns": int(end_turn - episode_start + 1),
                "num_prefix_turns": int(episode_start),
                "segment_turns": [
                    json_safe(copy.deepcopy(processed_dialogs[i]))
                    for i in range(episode_start, end_turn + 1)
                ],
                "qa_group": json_safe(copy.deepcopy(accumulated)),
                "num_qas": len(accumulated),
                "speaker_a": speaker_a,
                "speaker_b": speaker_b,
                "qa_group_size_config": int(qa_group_size),
            }
        )

    for t in range(num_turns_total):
        accumulated.extend(completion_map.get(t, []))
        if len(accumulated) >= qa_group_size:
            emit(end_turn=t)
            accumulated = []
            episode_start = t + 1

    untrained_trailing_turns = 0
    if accumulated:
        # Leftover (<qa_group_size) QAs: final episode runs to dialogue end.
        emit(end_turn=num_turns_total - 1)
        accumulated = []
        episode_start = num_turns_total
    else:
        untrained_trailing_turns = num_turns_total - episode_start

    stats = {
        "data_name": data_name,
        "num_turns_total": num_turns_total,
        "num_selected_qas": len(selected_qas),
        "num_qas_with_completion_turn": sum(
            len(v) for v in completion_map.values()
        ),
        "num_excluded_qas_no_clue": len(excluded_qas),
        "excluded_qas": excluded_qas,
        "num_unmatched_clue_refs": len(all_unmatched_clues),
        "num_episodes": len(episodes),
        "episode_spans": [e["num_turns"] for e in episodes],
        "episode_qa_counts": [e["num_qas"] for e in episodes],
        "untrained_trailing_turns": untrained_trailing_turns,
    }

    return episodes, stats


# =============================================================================
# 2b. SESSION-level episode construction (one episode == one session)
# =============================================================================

def _session_of_turn(record: Dict[str, Any]) -> str:
    """Session id of a processed observation (metadata.session_id, else Dk prefix)."""
    meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    sid = meta.get("session_id")
    if sid:
        return str(sid)
    did = str(record.get("dialogue_id", "") or "")
    return did.split(":")[0] if ":" in did else did


def build_session_episodes_for_dataset(
    data_name: str,
    split_rows: Sequence[Dict[str, Any]],
    data_dir: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Session-granularity episodes: the manager sees a WHOLE session at once and
    edits the bank in one batch; the bank is then scored on every QA that
    COMPLETES in that session (its last clue turn falls inside the session, so
    cross-session QAs are scored at their final session, after earlier sessions
    are already in the bank). One emitted episode == one session that has >=1
    completing QA. num_prefix_turns reconstructs ALL prior turns (every earlier
    session), so the prefix is built the same way at rollout time.
    """
    dialog_path = os.path.join(data_dir, "dialog", f"{data_name}.json")
    if not os.path.exists(dialog_path):
        raise FileNotFoundError(f"Dialog file not found: {dialog_path}")

    dataset = bmr.read_json(dialog_path)
    character_profile = dataset.get("character_profile", {}) or {}
    sample_id = character_profile.get("name", data_name)
    speaker_a = f"user ({character_profile.get('name')})" if character_profile.get("name") else "user"
    # Same rule as run_bench (evaluation): human-human dialogues such as LoCoMo carry a
    # character_profile["speaker_b_label"] like "friend (Nate)"; everything else stays "assistant".
    speaker_b = character_profile.get("speaker_b_label") or "assistant"

    processed_dialogs = rb.process_conversation(
        dataset.get("multi_session_dialogues", []),
        data_dir=data_dir,
        character_profile=character_profile,
    )
    num_turns_total = len(processed_dialogs)

    selected_qas = bmr.get_selected_qas(dataset, split_rows)
    dialogue_map, image_map = bmr.build_turn_index_maps(processed_dialogs)

    # Contiguous session spans over the processed turns (sessions never interleave
    # in the source data; assert contiguity defensively).
    session_order: List[str] = []
    session_span: Dict[str, List[int]] = {}
    for i, rec in enumerate(processed_dialogs):
        sid = _session_of_turn(rec)
        if sid not in session_span:
            session_span[sid] = [i, i]
            session_order.append(sid)
        else:
            session_span[sid][1] = i
    turn_session = [_session_of_turn(r) for r in processed_dialogs]

    # Map every QA to the session of its completion turn (last clue).
    completion_by_session: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    excluded_qas: List[Dict[str, Any]] = []
    all_unmatched: List[Dict[str, Any]] = []
    for qa_idx, qa, split_row in selected_qas:
        turn, unmatched = qa_completion_turn(qa, dialogue_map, image_map)
        all_unmatched.extend({**u, "qa_index": qa_idx} for u in unmatched)
        if turn < 0:
            excluded_qas.append({"qa_index": qa_idx, "question": qa.get("question", "")})
            continue
        sid = turn_session[turn]
        qa_id = split_row.get("qa_id", split_row.get("id", f"{data_name}::qa_{qa_idx:04d}"))
        completion_by_session[sid].append({
            "qa_index": int(qa_idx), "qa_id": qa_id,
            "question": qa.get("question", ""), "gold_answer": qa.get("answer", ""),
            "category": bmr.normalize_point(qa.get("point", qa.get("category", ""))),
            "session_id": qa.get("session_id", ""),
            "clue": bmr.ensure_list(qa.get("clue", [])),
            "completion_turn": int(turn),
            "question_image": qa.get("question_image", "") or "",
            "image_caption": qa.get("image_caption", "") or "",
        })

    episodes: List[Dict[str, Any]] = []
    for sid in session_order:
        qa_group = completion_by_session.get(sid, [])
        if not qa_group:
            continue  # no reward signal for this session; its turns still feed the prefix
        start_turn, end_turn = session_span[sid]
        episodes.append({
            "rollout_type": "manager_session_episode",
            "granularity": "session",
            "data_name": data_name,
            "dialog_file": os.path.relpath(dialog_path, REPO_ROOT),
            "sample_id": sample_id,
            "episode_index": len(episodes),
            "session_id": sid,
            "start_turn": int(start_turn),
            "end_turn": int(end_turn),
            "num_turns": int(end_turn - start_turn + 1),
            "num_prefix_turns": int(start_turn),
            "segment_turns": [
                json_safe(copy.deepcopy(processed_dialogs[i]))
                for i in range(start_turn, end_turn + 1)
            ],
            "qa_group": json_safe(copy.deepcopy(qa_group)),
            "num_qas": len(qa_group),
            "speaker_a": speaker_a,
            "speaker_b": speaker_b,
        })

    stats = {
        "data_name": data_name,
        "num_turns_total": num_turns_total,
        "num_sessions": len(session_order),
        "num_selected_qas": len(selected_qas),
        "num_qas_with_completion_turn": sum(len(v) for v in completion_by_session.values()),
        "num_excluded_qas_no_clue": len(excluded_qas),
        "excluded_qas": excluded_qas,
        "num_unmatched_clue_refs": len(all_unmatched),
        "num_episodes": len(episodes),
        "episode_spans": [e["num_turns"] for e in episodes],
        "episode_qa_counts": [e["num_qas"] for e in episodes],
        "sessions_without_qas": [s for s in session_order if not completion_by_session.get(s)],
    }
    return episodes, stats


def audit_session_episodes(
    all_episodes: Sequence[Dict[str, Any]],
    all_stats: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Session-mode structural audit: every clue-resolvable QA in EXACTLY one session episode;
    each episode's QAs complete inside [start_turn, end_turn]; segment length ==
    num_turns; episodes within a dialogue are ordered and non-overlapping.
    """
    by_dialogue: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ep in all_episodes:
        by_dialogue[ep["data_name"]].append(ep)

    seen_qa_keys = set()
    for name, eps in by_dialogue.items():
        eps = sorted(eps, key=lambda e: e["episode_index"])
        last_end = -1
        for ep in eps:
            assert ep["start_turn"] > last_end, f"{name}: session episodes overlap"
            assert ep["end_turn"] >= ep["start_turn"], f"{name}: empty session range"
            last_end = ep["end_turn"]
            assert len(ep["segment_turns"]) == ep["num_turns"], f"{name}: segment/num_turns mismatch"
            assert ep["num_qas"] >= 1, f"{name}: emitted episode has no QAs"
            for qa in ep["qa_group"]:
                key = (name, qa["qa_index"])
                assert key not in seen_qa_keys, f"duplicate QA {key}"
                seen_qa_keys.add(key)
                assert ep["start_turn"] <= qa["completion_turn"] <= ep["end_turn"], (
                    f"{name} ep{ep['episode_index']}: qa{qa['qa_index']} completion "
                    f"{qa['completion_turn']} outside [{ep['start_turn']},{ep['end_turn']}]"
                )

    expected = sum(s["num_qas_with_completion_turn"] for s in all_stats)
    assert len(seen_qa_keys) == expected, (
        f"QA coverage mismatch: {len(seen_qa_keys)} != {expected} clue-resolvable"
    )

    spans = [e["num_turns"] for e in all_episodes] or [0]
    qa_counts = [e["num_qas"] for e in all_episodes] or [0]
    return {
        "audit_passed": True,
        "granularity": "session",
        "num_dialogues": len(by_dialogue),
        "num_episodes": len(all_episodes),
        "num_qas_covered": len(seen_qa_keys),
        "episode_span_min": min(spans),
        "episode_span_max": max(spans),
        "episode_span_mean": round(sum(spans) / len(spans), 2),
        "qa_count_min": min(qa_counts),
        "qa_count_max": max(qa_counts),
        "per_dialogue": {
            s["data_name"]: {
                "turns": s["num_turns_total"],
                "sessions": s["num_sessions"],
                "episodes": s["num_episodes"],
                "spans": s["episode_spans"],
                "qa_counts": s["episode_qa_counts"],
                "excluded_qas_no_clue": s["num_excluded_qas_no_clue"],
                "sessions_without_qas": len(s["sessions_without_qas"]),
            }
            for s in all_stats
        },
    }


# =============================================================================
# 3. Structural audit
# =============================================================================

def audit_episodes(
    all_episodes: Sequence[Dict[str, Any]],
    all_stats: Sequence[Dict[str, Any]],
    qa_group_size: int,
) -> Dict[str, Any]:
    """
    Structural invariants. Raises AssertionError on violation; returns a
    summary dict when everything holds.

    Invariants:
      A. Every clue-resolvable QA appears in EXACTLY one episode's qa_group.
      B. Episode turn ranges within a dialogue are contiguous, non-overlapping,
         and start at turn 0.
      C. Every episode has num_qas >= 1; all non-final episodes have
         num_qas >= qa_group_size.
      D. Every QA's completion_turn lies INSIDE its episode's turn range
         (=> all clue evidence is in the bank at checkpoint time).
      E. segment_turns length == num_turns.
    """
    by_dialogue: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ep in all_episodes:
        by_dialogue[ep["data_name"]].append(ep)

    seen_qa_keys = set()
    for name, eps in by_dialogue.items():
        eps = sorted(eps, key=lambda e: e["episode_index"])

        # B: contiguity / partition from turn 0
        expected_start = 0
        for i, ep in enumerate(eps):
            assert ep["start_turn"] == expected_start, (
                f"{name} ep{i}: start_turn {ep['start_turn']} != {expected_start}"
            )
            assert ep["end_turn"] >= ep["start_turn"], f"{name} ep{i}: empty range"
            expected_start = ep["end_turn"] + 1

            # E
            assert len(ep["segment_turns"]) == ep["num_turns"], (
                f"{name} ep{i}: segment_turns {len(ep['segment_turns'])} "
                f"!= num_turns {ep['num_turns']}"
            )

            # C
            assert ep["num_qas"] >= 1, f"{name} ep{i}: empty qa_group"
            if i < len(eps) - 1:
                assert ep["num_qas"] >= qa_group_size, (
                    f"{name} ep{i}: non-final episode has only "
                    f"{ep['num_qas']} QAs < {qa_group_size}"
                )

            for qa in ep["qa_group"]:
                # A (uniqueness)
                key = (name, qa["qa_index"])
                assert key not in seen_qa_keys, f"duplicate QA {key}"
                seen_qa_keys.add(key)

                # D
                assert ep["start_turn"] <= qa["completion_turn"] <= ep["end_turn"], (
                    f"{name} ep{i}: qa{qa['qa_index']} completion_turn "
                    f"{qa['completion_turn']} outside "
                    f"[{ep['start_turn']}, {ep['end_turn']}]"
                )

    # A (coverage): every clue-resolvable QA is in some episode
    expected = sum(s["num_qas_with_completion_turn"] for s in all_stats)
    assert len(seen_qa_keys) == expected, (
        f"QA coverage mismatch: {len(seen_qa_keys)} in episodes "
        f"!= {expected} clue-resolvable"
    )

    spans = [e["num_turns"] for e in all_episodes]
    qa_counts = [e["num_qas"] for e in all_episodes]
    return {
        "audit_passed": True,
        "num_dialogues": len(by_dialogue),
        "num_episodes": len(all_episodes),
        "num_qas_covered": len(seen_qa_keys),
        "episode_span_min": min(spans),
        "episode_span_max": max(spans),
        "episode_span_mean": round(sum(spans) / len(spans), 2),
        "qa_count_min": min(qa_counts),
        "qa_count_max": max(qa_counts),
        "per_dialogue": {
            s["data_name"]: {
                "turns": s["num_turns_total"],
                "episodes": s["num_episodes"],
                "spans": s["episode_spans"],
                "qa_counts": s["episode_qa_counts"],
                "excluded_qas_no_clue": s["num_excluded_qas_no_clue"],
                "untrained_trailing_turns": s["untrained_trailing_turns"],
            }
            for s in all_stats
        },
    }


# =============================================================================
# 4. Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split_file", required=True)
    parser.add_argument("--output_file", default=None)
    parser.add_argument(
        "--granularity", choices=["episode", "session"], default="session",
        help="episode = counter-based >=qa_group_size checkpoints (original); "
             "session = one episode per session, scored on that session's QAs.",
    )
    parser.add_argument("--qa_group_size", type=int, default=5,
                        help="episode granularity only.")
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--audit_only",
        action="store_true",
        help="Run the structural audit and print its summary; do not write episodes.",
    )
    args = parser.parse_args()

    data_dir = args.data_dir or bmr.autodetect_data_dir(REPO_ROOT)
    bmr.patch_run_bench_data_paths(data_dir)

    split_rows = bmr.read_jsonl_or_json(args.split_file)
    grouped = bmr.group_split_rows_by_data_name(split_rows)

    all_episodes: List[Dict[str, Any]] = []
    all_stats: List[Dict[str, Any]] = []

    for data_name in sorted(grouped.keys()):
        if args.granularity == "session":
            episodes, stats = build_session_episodes_for_dataset(
                data_name=data_name,
                split_rows=grouped[data_name],
                data_dir=data_dir,
            )
        else:
            episodes, stats = build_episodes_for_dataset(
                data_name=data_name,
                split_rows=grouped[data_name],
                data_dir=data_dir,
                qa_group_size=args.qa_group_size,
            )
        all_episodes.extend(episodes)
        all_stats.append(stats)
        print(
            f"[{data_name}] turns={stats['num_turns_total']} "
            f"episodes={stats['num_episodes']} "
            f"spans={stats['episode_spans']} "
            f"qa_counts={stats['episode_qa_counts']} "
            f"excluded_no_clue={stats['num_excluded_qas_no_clue']}"
        )

    if args.granularity == "session":
        audit = audit_session_episodes(all_episodes, all_stats)
    else:
        audit = audit_episodes(all_episodes, all_stats, args.qa_group_size)
    print("\n=== structural audit ===")
    print(json.dumps({k: v for k, v in audit.items() if k != "per_dialogue"},
                     indent=2))

    if args.audit_only:
        print("\n--audit_only: no episode file written.")
        return

    if not args.output_file:
        raise ValueError("--output_file is required unless --audit_only.")

    if os.path.exists(args.output_file) and not args.overwrite:
        raise FileExistsError(
            f"{args.output_file} exists; pass --overwrite to replace."
        )

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        for ep in all_episodes:
            f.write(json.dumps(json_safe(ep), ensure_ascii=False) + "\n")

    summary_path = os.path.splitext(args.output_file)[0] + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            json_safe(
                {
                    "split_file": args.split_file,
                    "qa_group_size": args.qa_group_size,
                    "audit": audit,
                    "per_dialogue_stats": all_stats,
                }
            ),
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nWrote {len(all_episodes)} episodes -> {args.output_file}")
    print(f"Summary -> {summary_path}")


if __name__ == "__main__":
    main()
