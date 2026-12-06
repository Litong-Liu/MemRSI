"""
Single-QA reward scorer.

Computes the manager's reward through the same read path as evaluation:
    post-action records -> real MMMemory (retriever embeddings)
                        -> MMMemoryRecall (retrieval)
                        -> the frozen answer model (sees images)
                        -> evaluation.f1_score  (the benchmark's own F1)

It reuses the real objects rather than reimplementing them:
  * `agent` is a run_bench `DialogueAgent` backed by a PLAIN MMMemory
    (is_multimodal=True). We feed it the already-decided records, so the
    manager does NOT run again here -- we only score the records it produced.
  * `f1_score` is imported directly from evaluation.py, so the reward metric
    is byte-for-byte the metric the benchmark scores by (normalize_answer_universal
    + Porter stemming + Counter/multiset overlap).

Design notes:
  * It re-stores all records every call; episode_memory_env.GMEEmbeddingCache
    memoizes the encoder so repeated records cost no GPU encodes.
  * Keep `agent` and its answer/retriever models resident and reuse across
    calls; only the memory contents are reset per call.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

# The benchmark's own F1 -- do NOT reimplement.
# Path-insert relative to this file (matches the repo's bare-import convention).
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_BENCHMARK_DIR = os.path.dirname(_THIS_DIR)
_EVAL_DIR = os.path.join(_BENCHMARK_DIR, "memengine", "evaluate")
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)

from evaluation import f1_score


def _resolve_question_image(qa: Dict[str, Any], image_dir: str) -> Optional[Dict[str, Any]]:
    """Mirror run_bench.py lines 908-921: build the observation_image dict."""
    qimg = qa.get("question_image")
    if not qimg:
        return None
    if not os.path.isabs(qimg):
        if qimg.startswith("../image/"):
            path = os.path.join(image_dir, qimg.replace("../image/", ""))
        else:
            path = os.path.join(image_dir, qimg)
    else:
        path = qimg
    obs_image = {"path": path}
    cap = qa.get("image_caption")
    if cap:
        obs_image["caption"] = cap
    return obs_image


def score_one_qa(
    agent,                       # run_bench DialogueAgent backed by a PLAIN MMMemory
    records: List[Dict[str, Any]],
    qa: Dict[str, Any],
    speaker_a: str,
    speaker_b: str,
    image_dir: str,
    format_constraint: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build memory from `records`, answer `qa` through the real pipeline, and
    return the benchmark F1 as the reward.

    `qa` uses the run_bench field names: question, answer, point (category),
    question_image, image_caption.
    """
    question = qa.get("question", "")
    gold = qa.get("answer", "")
    category = qa.get("point", "") or qa.get("category", "")
    strict_output_contract = bool(
        getattr(getattr(agent, "vlm", None), "strict_output_contract", False)
    )
    if strict_output_contract:
        contract = (
            "Return only the final answer. Do not repeat the question, retrieved "
            "memory, reasoning, or chat-role markers."
        )
        format_constraint = (
            f"{format_constraint.rstrip()}\n{contract}"
            if format_constraint else contract
        )

    # 1) Rebuild memory from the post-action records (the encoder is memoized by
    #    episode_memory_env.GMEEmbeddingCache, so shared records cost nothing).
    agent.reset()
    # Rounding retrieval keeps a round->image index cached by BANK SIZE only. That is safe in
    # run_bench (one final bank) but NOT here: the G rollouts of an episode often produce banks of
    # equal size with different contents, so a stale index would join the wrong images.
    _ridx = getattr(agent, "_rounding_index_cache", None)
    if isinstance(_ridx, dict):
        _ridx.clear()
    for rec in records:
        agent.memory_store(rec)

    # 2) Real recall (MMMemoryRecall / GME).
    observation_image = _resolve_question_image(qa, image_dir)
    memory_context = agent.memory_recall(question, observation_image)
    if memory_context is None:
        memory_context = []

    # 3) Real answer (VLMAgent / Qwen2-VL, sees the images).
    system_answer = agent.response(
        memory_context,
        question,
        speaker_a,
        speaker_b,
        observation_image,
        format_constraint=format_constraint,
    )
    if system_answer is None:
        system_answer = ""

    call_info = dict(
        getattr(getattr(agent, "vlm", None), "last_call_info", {}) or {}
    )

    # 4) Reward = the benchmark's own F1 on the raw answer (evaluation.py line 666).
    reward = float(f1_score(str(system_answer), str(gold)))

    return {
        "reward": reward,
        "system_answer": system_answer,
        "answer_call_info": call_info,
        "answer_output_contract": (
            "strict-single-turn-v1" if strict_output_contract else "legacy"
        ),
        "category": category,
        "memory_size": len(records),
    }
