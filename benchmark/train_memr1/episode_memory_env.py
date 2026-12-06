#!/usr/bin/env python3
"""
episode_memory_env.py — the training-time memory environment: live memory banks
per rollout, the manager prompt built exactly as at inference, and the frozen
reader that scores a bank on the episode's questions.

WHAT THIS MODULE PROVIDES
-------------------------
1. GMEEmbeddingCache
       Memoizing wrapper around the REAL GME encoder. Keyed by the only two
       fields the encoder reads: (text, image_path). Installed directly as
       `agent.memory.multimodal_retrieval.encoder`, so every store/recall in
       the real MMMemory goes through the original code path with the encode
       call memoized.

2. EpisodeBank (one per rollout g)
       The live memory bank during an episode rollout:
           records      : list of memory records (source of truth)
           embeddings   : parallel list of L2-normalized GME embeddings
       - related(obs)   : top-k related memories for the manager prompt.
                          Same math as MultiModalRetrieval (cosine: normalize,
                          matmul, sort desc, topk) using the SAME cached
                          encoder, so training and inference retrieve related
                          memories identically.
       - prompt_for(obs): the EXACT inference-time manager prompt, built by
                          memengine.operation.MemoryR1Store.build_manager_prompt.
       - apply(...)     : parse + apply a manager completion via
                          memory_ops.parse_manager_action / apply_manager_action
                          (the verified training-time mirror of inference),
                          then refresh embeddings INCREMENTALLY (only new or
                          changed records are encoded; cache makes repeats free).

3. CheckpointScorer
       Owns ONE persistent run_bench DialogueAgent (plain MMMemory + the
       retriever + the frozen answer model). score_group() scores a qa_group
       through score_one_qa(), the same read path as evaluation, and returns
       mean F1 + per-QA details.
       The GMEEmbeddingCache is installed on this agent's encoder, so the
       "re-store all records" inside score_one_qa costs ZERO GPU encodes for
       records already seen (the whole point of the cache: across the G
       rollouts of one episode and across the 5+ QAs of one checkpoint, banks
       share almost all records).

4. load_processed_dialogs / prefix_records_for_episode
       Deterministic reconstruction of the blind-ADD prefix bank from the
       source dialogue file (episodes JSONL stores only num_prefix_turns;
       see build_manager_episodes.py docstring).

WHAT IS *NOT* HERE
------------------
Generation and the GRPO update live in train_manager_grpo_episodes.py.
This module never calls the policy model.

PARITY GUARANTEES / RISKS (kept explicit on purpose)
----------------------------------------------------
* Checkpoint scoring: zero duplicated logic — runs the real
  DialogueAgent/MMMemory/score_one_qa stack with only the encoder memoized.
* Related-memory retrieval for prompts: duplicates 4 lines of
  MultiModalRetrieval math (normalize/matmul/sort/topk). This is the ONE
  re-implemented piece and must stay index-by-index identical to the real
  class on identical banks. Do not change one without the other.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

# --- path setup: same convention as every train_memr1 script -----------------
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_DIR = os.path.dirname(THIS_DIR)
REPO_ROOT = os.path.dirname(BENCHMARK_DIR)
RUN_DIR = os.path.join(BENCHMARK_DIR, "run")
for _p in (REPO_ROOT, BENCHMARK_DIR, RUN_DIR, THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from memory_ops import (  # noqa: E402
    apply_manager_action,
    json_safe,
    normalize_images,
    parse_manager_action,
)
from score_one_qa import score_one_qa  # noqa: E402

# The EXACT inference-time prompt builder (parity requirement). Single source.
from memengine.operation.memory_manager import (  # noqa: E402
    build_manager_prompt,
    pin_entity_overviews,
    reconciliation_packet_telemetry,
)


# =============================================================================
# 1. GME embedding cache
# =============================================================================

def _embedding_cache_key(obj: Any) -> Tuple[str, Optional[str]]:
    """
    Cache key = the ONLY inputs GMEEncoder.__call__ reads:
    obj['text'] and obj['image']['path'].
    """
    if isinstance(obj, str):
        return (obj, None)

    if isinstance(obj, dict):
        text = str(obj.get("text", "") or "")
        # Path comes from the legacy `image` mirror or the new `images` list
        # (normalize_images covers both). GMEEncoder reads obj['image']['path'].
        path = None
        image = obj.get("image")
        if isinstance(image, dict) and image.get("path"):
            path = str(image["path"])
        else:
            imgs = normalize_images(obj)
            if imgs and imgs[0].get("path"):
                path = str(imgs[0]["path"])
        return (text, path)

    return (str(obj), None)


class GMEEmbeddingCache:
    """
    Drop-in replacement for `multimodal_retrieval.encoder` that memoizes
    tensor-encodes. Non-tensor return types are passed through uncached
    (nothing in the MMMemory path uses them).
    """

    def __init__(self, base_encoder: Any) -> None:
        self.base_encoder = base_encoder
        self._cache: Dict[Tuple[str, Optional[str]], torch.Tensor] = {}
        self.hits = 0
        self.misses = 0

    def __call__(self, obj: Any, return_type: str = "numpy") -> Any:
        if return_type != "tensor":
            return self.base_encoder(obj, return_type=return_type)

        key = _embedding_cache_key(obj)
        hit = self._cache.get(key)
        if hit is not None:
            self.hits += 1
            return hit

        self.misses += 1
        emb = self.base_encoder(obj, return_type="tensor")
        self._cache[key] = emb
        return emb

    # Pass everything else (encode_text, _load_image, model, ...) through, so
    # any non-__call__ use of the encoder keeps working unchanged.
    def __getattr__(self, name: str) -> Any:
        return getattr(self.base_encoder, name)

    def stats(self) -> Dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "size": len(self._cache)}


# =============================================================================
# 2. EpisodeBank
# =============================================================================

class EpisodeBank:
    """
    Live memory bank for ONE rollout of ONE episode.

    Embeddings are L2-normalized at insertion (mode='cosine'), exactly like
    MultiModalRetrieval.add().
    """

    def __init__(
        self,
        prefix_records: Sequence[Dict[str, Any]],
        cache: GMEEmbeddingCache,
        related_topk: int = 10,
        max_prompt_text_chars: int = 700,
        overview_pin_cap: int = 12,
        retriever: Optional[Any] = None,
    ) -> None:
        self.cache = cache
        # Optional planner/hybrid inference retriever. ``None`` deliberately
        # preserves the validated original_gme direct-cosine implementation.
        self.retriever = retriever
        self.related_topk = int(related_topk)
        self.max_prompt_text_chars = int(max_prompt_text_chars)
        # Must match MemoryR1MMMemoryStore's overview_pin_cap (prompt parity).
        self.overview_pin_cap = int(overview_pin_cap)

        self.records: List[Dict[str, Any]] = [
            json_safe(copy.deepcopy(r)) for r in prefix_records
        ]
        self._embeddings: List[torch.Tensor] = []
        if self.retriever is None:
            self._embeddings = [self._encode(r) for r in self.records]
        else:
            self._rebuild_retriever()

    # -- embedding helpers -----------------------------------------------------

    def _encode(self, record: Dict[str, Any]) -> torch.Tensor:
        """encoder -> L2 normalize, identical to MultiModalRetrieval.add()."""
        emb = self.cache(record, return_type="tensor")
        return torch.nn.functional.normalize(emb, dim=-1).reshape(-1)

    def _refresh_embeddings(self, new_records: List[Dict[str, Any]]) -> None:
        """
        Incremental refresh after an action: re-encode ONLY records whose cache
        key is new or whose position content changed. Because lookups go
        through the cache, even a full rebuild costs zero GPU encodes for
        already-seen content; this loop just avoids redundant cache lookups.
        """
        if self.retriever is not None:
            self.records = new_records
            self._rebuild_retriever()
            return

        old_keys = [_embedding_cache_key(r) for r in self.records]
        new_embs: List[torch.Tensor] = []
        for i, rec in enumerate(new_records):
            key = _embedding_cache_key(rec)
            if i < len(old_keys) and key == old_keys[i]:
                new_embs.append(self._embeddings[i])
            else:
                new_embs.append(self._encode(rec))
        self.records = new_records
        self._embeddings = new_embs

    def _rebuild_retriever(self) -> None:
        """Rebuild planner/hybrid state exactly as inference rebuilds its index."""
        self.retriever.reset()
        for record in self.records:
            self.retriever.add(record)

    # -- related-memory retrieval (manager prompt input) ------------------------

    @staticmethod
    def _query_record(observation: Any) -> Dict[str, Any]:
        """
        Build ONE retrieval query from a single observation (episode mode) or a
        list of observations = a whole session (session mode): concatenated text
        + the first image-bearing observation's legacy image.
        """
        if isinstance(observation, (list, tuple)):
            text = "\n".join(str(o.get("text", "")) for o in observation)
            image = None
            for o in observation:
                imgs = normalize_images(o)
                if imgs and imgs[0].get("path"):
                    image = {"path": imgs[0]["path"], "caption": imgs[0].get("caption", ""),
                             "img_id": imgs[0].get("img_id", "")}
                    break
            return {"text": text, "image": image}
        return observation

    def related(self, observation: Any) -> List[Dict[str, Any]]:
        """
        Top-k related memories from the live bank, annotated with
        _record_index/_mid/_rank exactly like MemoryR1Store._retrieve_related_raw
        (resolve_target_record_indices reads these fields).

        Math mirrors MultiModalRetrieval (mode='cosine'): normalized query @
        normalized store, sort desc, topk; must match the real class exactly.
        `observation` may be a single obs (episode) or a list (session segment).
        """
        if not self.records:
            return []

        k = min(self.related_topk, len(self.records))

        query = self._query_record(observation)
        if self.retriever is not None:
            select_records = getattr(self.retriever, "select_records", None)
            if callable(select_records):
                selected = select_records(
                    query,
                    self.records,
                    topk=k,
                    context="manager_write",
                )
                indices = list(
                    getattr(self.retriever, "last_retrieval", {}).get("indices", [])
                )
                related = []
                for rank, (mid, selected_record) in enumerate(zip(indices, selected)):
                    mid = int(mid)
                    record = copy.deepcopy(selected_record)
                    record["_record_index"] = mid
                    record["_mid"] = mid
                    record["_rank"] = rank
                    related.append(json_safe(record))
                return related

            indices = self.retriever(query, topk=k)
            index_list = [int(value) for value in indices.detach().cpu().tolist()]
            related = []
            for rank, mid in enumerate(index_list):
                record = copy.deepcopy(self.records[mid])
                record["_record_index"] = mid
                record["_mid"] = mid
                record["_rank"] = rank
                related.append(json_safe(record))
            return related

        query_emb = torch.nn.functional.normalize(
            self.cache(query, return_type="tensor"), dim=-1
        ).reshape(-1)
        store = torch.stack(self._embeddings, dim=0)          # [N, D]
        scores = torch.matmul(store, query_emb)               # [N]
        _, indices = torch.sort(scores, descending=True)
        indices = indices[:k].tolist()

        related = []
        for rank, mid in enumerate(indices):
            rec = copy.deepcopy(self.records[int(mid)])
            rec["_record_index"] = int(mid)
            rec["_mid"] = int(mid)
            rec["_rank"] = int(rank)
            related.append(json_safe(rec))
        return related

    # -- prompt -----------------------------------------------------------------

    def prompt_for(
        self, observation: Any
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        (manager_prompt, related_memories) for this decision — the exact prompt
        inference builds (memory_manager.build_manager_prompt). `observation` is a
        single obs (episode mode) or a list = whole session segment (session mode).

        Entity-overview pinning happens HERE (above the raw `related()`), exactly
        mirroring MemoryR1MMMemoryStore._process_segment; raw `related()` must
        stay identical to the real retrieval class.
        """
        related = self.related(observation)
        related = pin_entity_overviews(related, self.records, cap=self.overview_pin_cap)
        project_records = (
            getattr(self.retriever, "project_annotated_records", None)
            if self.retriever is not None
            else None
        )
        if callable(project_records):
            # Inference projects again after overview pinning so pinned records
            # cannot bypass planner image/evidence limits.
            related = project_records(related, context="manager_write")
        prompt = build_manager_prompt(
            new_observation=observation,
            related_old_memories=related,
            max_text_chars=self.max_prompt_text_chars,
        )
        return prompt, related

    # -- action application -------------------------------------------------------

    def apply(
        self,
        observation: Any,
        action: Any,
        related: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Apply manager text or an already parsed canonical batch to the bank.
        `observation` is a single obs (episode mode) or a list = the whole
        session segment (session mode).

        FALLBACK ALIGNMENT: the canonical executor (memory_manager.apply_manager_
        action) already mirrors inference — a malformed/unparseable completion
        falls back to ADD-ing the observation(s) with valid_action=False (the
        trainer's validity gate reads that flag). No manual rewrite needed here.

        Returns the action_log (incl. valid_action, applied_operation(s), delta).
        """
        new_records, action_log = apply_manager_action(
            records=self.records,
            new_observation=observation,
            action=action,
            related_old_memories=related,
            inplace=False,
        )
        action_log["related_memory_count"] = len(related)
        packet_telemetry = reconciliation_packet_telemetry(related)
        if packet_telemetry["mode"] != "off":
            action_log["reconciliation_packet"] = packet_telemetry
        self._refresh_embeddings([json_safe(r) for r in new_records])
        return action_log

    def __len__(self) -> int:
        return len(self.records)


# =============================================================================
# 3. Checkpoint scorer (frozen reader, persistent agent)
# =============================================================================

class CheckpointScorer:
    """
    Persistent scorer: plain MMMemory + retrieval + the frozen answer model
    + evaluation.f1_score, i.e. the evaluation read path.
    """

    def __init__(
        self,
        answerer_model_name: str = "Qwen/Qwen2-VL-7B-Instruct",
        truncation_tokenizer: str = "Qwen/Qwen2.5-7B-Instruct",
        seed: int = 42,
        answer_backend: str = "local",
        answer_config: Optional[Dict[str, Any]] = None,
        rounding_config: Optional[Dict[str, Any]] = None,
        reward_gme_sidecar_binding: Optional[Dict[str, Any]] = None,
    ) -> None:
        # OPTIONAL answer-side rounding retrieval for the REWARD (run_bench --rounding_retrieval:
        # candidates -> group by source round -> top-k rounds -> merged texts + bank-wide image
        # join). None = the default record-level recall, unchanged.
        self.rounding_config = dict(rounding_config) if rounding_config else None
        self.reward_gme_sidecar_binding = (
            dict(reward_gme_sidecar_binding) if reward_gme_sidecar_binding else None
        )
        self.answerer_model_name = answerer_model_name
        self.truncation_tokenizer = truncation_tokenizer
        # "local" = in-process Qwen2-VL (legacy stack); "ollama" = run_bench's
        # OllamaVLMAgent against a sidecar (new stack: qwen3.5:9b, temp 0,
        # options seed = self.seed for reproducible reward scoring).
        self.answer_backend = answer_backend
        self.answer_config = dict(answer_config or {})
        # Qwen2-VL's default generation_config SAMPLES; the answerer seeds
        # torch.manual_seed(self.seed) before each generate (VLMAgent.run), so a
        # fixed seed makes scoring REPRODUCIBLE. Without it (seed=None) the same
        # bank/QA scored differently each run -> the deterministic blind-ADD
        # baseline drifted 0.13-0.50 across runs, drowning real per-category
        # signal. Keep this fixed so assessments are comparable.
        self.seed = seed
        self._agent = None
        self._rb = None
        self.cache: Optional[GMEEmbeddingCache] = None

    def ensure_agent(self):
        """Build the DialogueAgent once; install the embedding cache on it."""
        if self._agent is not None:
            return self._agent

        import run_bench as rb  # noqa: E402
        from default_config.DefaultMMMemoryConfig import DEFAULT_MMMEMORY  # noqa: E402

        cfg = copy.deepcopy(DEFAULT_MMMEMORY)
        if self.reward_gme_sidecar_binding is not None:
            expected_model_path = os.path.realpath(
                os.environ.get("MEMENGINE_GME_PATH", "")
            )
            if (
                self.reward_gme_sidecar_binding.get("encoder_class") != "GMEEncoder"
                or self.reward_gme_sidecar_binding.get("encoder_name")
                != "gme-qwen2-vl-2b"
                or self.reward_gme_sidecar_binding.get("dimension") != 1536
                or os.path.realpath(
                    str(self.reward_gme_sidecar_binding.get("model_path", ""))
                )
                != expected_model_path
            ):
                raise RuntimeError(
                    "GME sidecar binding does not prove the exact configured GME model"
                )
            proxy_encoder = {
                "method": "GMEHTTPEncoder",
                "name": "gme-qwen2-vl-2b",
                "dimension": 1536,
                "path": self.reward_gme_sidecar_binding["model_path"],
                "base_url": self.reward_gme_sidecar_binding["base_url"],
                "auth_token": self.reward_gme_sidecar_binding["auth_token"],
                "boot_id": self.reward_gme_sidecar_binding["boot_id"],
                "transport": self.reward_gme_sidecar_binding.get(
                    "transport", "localhost-http-json-v1"
                ),
                "transport_authorization_sha256": self.reward_gme_sidecar_binding.get(
                    "transport_authorization_sha256"
                ),
                "timeout": 120.0,
            }
            cfg["multimodal_retrieval"]["encoder"] = copy.deepcopy(proxy_encoder)
            cfg["recall"]["multimodal_retrieval"]["encoder"] = copy.deepcopy(
                proxy_encoder
            )
        # Empty truncation tokenizer path crashes AutoTokenizer; patch exactly
        # like DefaultMemoryR1MMMemoryConfig does.
        if "recall" in cfg and "truncation" in cfg["recall"]:
            cfg["recall"]["truncation"]["path"] = self.truncation_tokenizer
        if "truncation" in cfg:
            cfg["truncation"]["path"] = self.truncation_tokenizer

        print(
            f"[CheckpointScorer] Loading faithful answerer: "
            f"{self.answerer_model_name} (backend={self.answer_backend}, "
            f"plain MMMemory + configured multimodal recall)"
        )
        agent = rb.DialogueAgent(
            "MMMemory",
            cfg,
            model_name=self.answerer_model_name,
            seed=self.seed,                        # reproducible answering
            answer_backend=self.answer_backend,
            answer_config=self.answer_config,
            **({"rounding_config": self.rounding_config} if self.rounding_config else {}),
        )
        if self.rounding_config:
            print(f"[CheckpointScorer] rounding retrieval ENABLED for the reward: {self.rounding_config}")

        # Memoize the GME encoder. agent.reset() clears tensorstore/storage but
        # NOT the encoder, so the cache survives across score calls.
        mm = agent.memory.multimodal_retrieval
        self.cache = GMEEmbeddingCache(mm.encoder)
        mm.encoder = self.cache

        self._agent = agent
        self._rb = rb
        return agent

    def _format_constraint_for_category(self, category: Any) -> Optional[str]:
        """Per-category answer-format constraint (same prompt files as evaluation)."""
        rb = self._rb
        cu = str(category or "").upper()
        if cu == "AR":
            return rb.load_prompt_file("ar_prompt.txt")
        if cu == "CD":
            return rb.load_prompt_file("cd_prompt.txt")
        if cu == "VS":
            return rb.load_prompt_file("vs_prompt.txt")
        return None

    def score_group(
        self,
        records: Sequence[Dict[str, Any]],
        qa_group: Sequence[Dict[str, Any]],
        speaker_a: str,
        speaker_b: str,
    ) -> Dict[str, Any]:
        """
        Score every QA of a checkpoint group against `records` through the
        faithful pipeline. Returns:
            mean_f1     — the episode's core reward term
            per_qa      — per-question details for logging/diagnostics
        """
        agent = self.ensure_agent()
        rb = self._rb

        per_qa: List[Dict[str, Any]] = []
        for qa_row in qa_group:
            qa = {
                "question": qa_row.get("question", ""),
                "answer": qa_row.get("gold_answer", ""),
                "point": qa_row.get("category", ""),
                "question_image": qa_row.get("question_image") or None,
                "image_caption": qa_row.get("image_caption") or None,
            }
            result = score_one_qa(
                agent=agent,
                # MMMemory's LinearStorage.add annotates every input record
                # dict in place with a scorer-local ``counter_id``.  A shallow
                # list copy therefore corrupts the rollout bank and makes a
                # later executor replay appear different.  The scorer must be
                # observationally pure with respect to its caller's bank.
                records=copy.deepcopy(list(records)),
                qa=qa,
                speaker_a=speaker_a,
                speaker_b=speaker_b,
                image_dir=rb.IMAGE_DIR,
                format_constraint=self._format_constraint_for_category(
                    qa_row.get("category", "")
                ),
            )

            retrieved_ids: List[str] = []
            recall_op = getattr(agent.memory, "recall_op", None)
            if recall_op is not None:
                retrieved_ids = [
                    str(x)
                    for x in (getattr(recall_op, "last_retrieved_ids", []) or [])
                ]

            per_qa.append(
                {
                    "qa_index": qa_row.get("qa_index", -1),
                    "category": qa_row.get("category", ""),
                    "f1": float(result["reward"]),
                    "system_answer": result.get("system_answer", ""),
                    "answer_call_info": result.get("answer_call_info", {}),
                    "answer_output_contract": result.get(
                        "answer_output_contract", "legacy"
                    ),
                    "retrieved_ids": retrieved_ids,
                }
            )

        f1s = [q["f1"] for q in per_qa]
        return {
            "mean_f1": float(sum(f1s) / len(f1s)) if f1s else 0.0,
            "per_qa": per_qa,
            "memory_size": len(records),
        }


# =============================================================================
# 4. Episode loading helpers
# =============================================================================

_PROCESSED_DIALOG_CACHE: Dict[str, List[Dict[str, Any]]] = {}


def load_processed_dialogs(data_name: str, data_dir: str) -> List[Dict[str, Any]]:
    """
    run_bench.process_conversation for one dialogue file, cached per data_name.
    Used to reconstruct the blind-ADD prefix.
    """
    if data_name in _PROCESSED_DIALOG_CACHE:
        return _PROCESSED_DIALOG_CACHE[data_name]

    import run_bench as rb  # noqa: E402

    dialog_path = os.path.join(data_dir, "dialog", f"{data_name}.json")
    with open(dialog_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    processed = rb.process_conversation(
        dataset.get("multi_session_dialogues", []),
        data_dir=data_dir,
        character_profile=dataset.get("character_profile", {}) or {},
    )
    _PROCESSED_DIALOG_CACHE[data_name] = processed
    return processed


def prefix_records_for_episode(
    episode_row: Dict[str, Any], data_dir: str
) -> List[Dict[str, Any]]:
    """Blind-ADD prefix = processed turns [0 .. start_turn)."""
    processed = load_processed_dialogs(episode_row["data_name"], data_dir)
    n = int(episode_row["num_prefix_turns"])
    return [json_safe(copy.deepcopy(r)) for r in processed[:n]]


def localize_episode_turn_images(
    turns: Sequence[Dict[str, Any]], data_dir: str, data_name: str
) -> List[Dict[str, Any]]:
    """Return a deep-copied segment whose image paths exist in ``data_dir``.

    Published episode JSONL files intentionally remain byte-frozen, but some
    were generated on an older cluster and contain absolute
    ``.../data/image/<dataset>/<file>`` paths.  Passing those stale strings to
    the encoder silently produced blank white images.  Runtime localization is
    therefore fail-closed: preserve a path that exists, otherwise map only a
    recognized image suffix beneath the configured data root and require the
    resolved file to exist.
    """

    image_root = os.path.realpath(os.path.join(data_dir, "image"))

    def local_path(value: Any) -> Any:
        if not isinstance(value, str) or not value.strip():
            return value
        raw = value.strip()
        if raw.startswith(("http://", "https://")) or os.path.isfile(raw):
            return raw
        normalized = raw.replace("\\", "/")
        suffix: Optional[str] = None
        marker = "/data/image/"
        if marker in normalized:
            suffix = normalized.split(marker, 1)[1]
        elif normalized.startswith("data/image/"):
            suffix = normalized[len("data/image/") :]
        elif normalized.startswith("image/"):
            suffix = normalized[len("image/") :]
        if suffix is None:
            suffix = os.path.join(str(data_name), os.path.basename(normalized))
        candidate = os.path.realpath(os.path.join(image_root, suffix))
        if os.path.commonpath((image_root, candidate)) != image_root:
            raise FileNotFoundError(f"episode image escapes configured root: {raw}")
        if not os.path.isfile(candidate):
            raise FileNotFoundError(
                f"episode image is unavailable: source={raw} localized={candidate}"
            )
        return candidate

    localized = copy.deepcopy(list(turns))
    for turn in localized:
        legacy = turn.get("image")
        if isinstance(legacy, dict) and legacy.get("path"):
            legacy["path"] = local_path(legacy["path"])
        images = turn.get("images")
        if isinstance(images, list):
            for image in images:
                if isinstance(image, dict) and image.get("path"):
                    image["path"] = local_path(image["path"])
    return localized


def read_episodes_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
