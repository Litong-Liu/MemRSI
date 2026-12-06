#!/usr/bin/env python3
"""
generate_expert_trajectories.py — SFT cold-start, Phase 1 (MemBuilder-style).

Adapts MemBuilder's expert-trajectory idea to the Mem-Gallery memory MANAGER:
run the SAME inference-time memory-construction loop (build_manager_prompt ->
manager decision -> apply_manager_action) over each training dialogue, but with
a strong EXPERT model (OpenAI) as the policy, and record every
(prompt -> JSON action) pair. These pairs become the SFT data used to cold-start
the manager before episode-GRPO (train_manager_grpo_episodes.py).

WHY THIS IS FAITHFUL
--------------------
* Prompt: built by the EXACT inference builder
  memengine.operation.MemoryR1Store.build_manager_prompt (via EpisodeBank.prompt_for).
* Related memories: retrieved with the REAL GME index (same encoder the env and
  inference use), so the "Related memories" block matches deployment.
* Bank evolution: the bank diverges under the EXPERT's own ADD/UPDATE/DELETE/NOOP
  decisions (apply_manager_action) — exactly like MemBuilder records state before
  each step. This is what teaches UPDATE/DELETE/MERGE, which only make sense
  against an existing bank.

WHAT WE RECORD (one JSONL line per complete session by default)
---------------------------------------------------------------
    prompt        : raw build_manager_prompt string (the SFT input)
    completion    : compact actions-only JSON (the SFT target)
    sample_family : natural | decision_boundary | stress
    scenario_tags : concise controlled labels
    decision_certificate
                  : grounded audit metadata, never part of the SFT completion
    bank_provenance / validation
                  : locally computed provenance and execution gates

The student is later trained on (prompt -> completion) in RAW-COMPLETION format
(no chat template), matching both _call_local_manager and the GRPO trainer.

EXPERT PROMPTING
----------------
The canonical raw manager prompt used by deployment is the user message. An
expert-only system wrapper asks for actions plus a concise evidence certificate.
The converter verifies and discards that certificate, so the student is still
trained on exactly raw_prompt -> {"actions": [...]}.

USAGE
-----
    export OPENAI_API_KEY=sk-...
    python benchmark/train_memr1/generate_expert_trajectories.py \
        --from-split benchmark/splits/file_order_train_8dlg.jsonl \
        --extra-dialogues Astronomy_Physics_Scientific_Experiments_Cosmology \
        --out-dir benchmark/expert_trajectories/train8_val1_gpt56_session_original_gme \
        --model gpt-5.6 --api-mode responses --retrieval-mode original_gme \
        --related-topk 10 --skip-existing

Pilot first: pass one dialogue and ``--max-units 1`` to generate one complete
session without creating a partial-session target.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# --- path setup: same convention as every train_memr1 script -----------------
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_DIR = os.path.dirname(THIS_DIR)
REPO_ROOT = os.path.dirname(BENCHMARK_DIR)
RUN_DIR = os.path.join(BENCHMARK_DIR, "run")
for _p in (REPO_ROOT, BENCHMARK_DIR, RUN_DIR, THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from memory_ops import (  # noqa: E402
    MANAGER_BATCH_JSON_SCHEMA,
    MANAGER_SYSTEM_PROMPT,
    json_safe,
    normalize_images,
    parse_manager_batch_strict,
    resolve_target_record_indices,
)
from episode_memory_env import (  # noqa: E402
    GMEEmbeddingCache,
    EpisodeBank,
    load_processed_dialogs,
)
from expert_trajectory_schema import (  # noqa: E402
    EXPERT_AUDIT_SYSTEM_MESSAGE,
    EXPERT_AUDIT_USER_SUFFIX,
    EXPERT_TRAJECTORY_JSON_SCHEMA,
    GENERATION_FORMAT_VERSION,
    INITIAL_SFT_MIXTURE_PERCENT,
    SAMPLE_FAMILIES,
    TRAJECTORY_STORAGE_FORMAT,
    parse_expert_trajectory_response,
)

# The canonical manager task still reaches the expert byte-for-byte in the user
# prompt. This expert-only system wrapper changes only the response envelope:
# actions plus a concise audit certificate. The stored student prompt remains
# untouched, and the student completion contains actions only.
EXPERT_SYSTEM_MSG = EXPERT_AUDIT_SYSTEM_MESSAGE

RETRIEVAL_MODES = ("original_gme", "planner_gme", "hybrid_gme")


def _visible_evidence_scope(
    observations: List[Dict[str, Any]],
    related: List[Dict[str, Any]],
) -> Dict[str, List[str]]:
    """Source IDs an expert may legally cite in generated memory metadata."""
    dialogue_ids: Dict[str, None] = {}
    image_ids: Dict[str, None] = {}
    for record in [*observations, *related]:
        record_dialogue_ids = record.get("dialogue_id", "") or ""
        if not isinstance(record_dialogue_ids, list):
            record_dialogue_ids = [record_dialogue_ids]
        for value in record_dialogue_ids:
            dialogue_id = str(value or "").strip()
            if dialogue_id:
                dialogue_ids[dialogue_id] = None
        metadata = (
            record.get("metadata")
            if isinstance(record.get("metadata"), dict)
            else {}
        )
        source_dialogue_ids = metadata.get("source_dialogue_ids") or []
        if not isinstance(source_dialogue_ids, list):
            source_dialogue_ids = [source_dialogue_ids]
        for value in source_dialogue_ids:
            text = str(value or "").strip()
            if text:
                dialogue_ids[text] = None
        source_image_ids = metadata.get("source_image_ids") or []
        if not isinstance(source_image_ids, list):
            source_image_ids = [source_image_ids]
        for value in source_image_ids:
            text = str(value or "").strip()
            if text:
                image_ids[text] = None
        for image in normalize_images(record):
            image_id = str(image.get("img_id", "") or "").strip()
            if image_id:
                image_ids[image_id] = None
            image_dialogue_id = str(
                image.get("dialogue_id", "") or ""
            ).strip()
            if image_dialogue_id:
                dialogue_ids[image_dialogue_id] = None
    return {
        "source_dialogue_ids": list(dialogue_ids),
        "source_image_ids": list(image_ids),
    }


def _observation_image_ids(
    observations: List[Dict[str, Any]],
) -> List[str]:
    """Image IDs introduced by the current session, excluding retrieved context."""
    image_ids: Dict[str, None] = {}
    for observation in observations:
        for image in normalize_images(observation):
            image_id = str(image.get("img_id", "") or "").strip()
            if image_id:
                image_ids[image_id] = None
    return list(image_ids)


# =============================================================================
# GME retriever (real encoder, no 7B answerer)
# =============================================================================

def _bypass_gme_version_guard() -> None:
    """
    gme-Qwen2-VL guards itself with require_version("transformers<4.52.0", ...).
    Our pinned env is transformers 4.57 (vllm 0.18 / trl 1.4), so without this
    patch MultiModalRetrieval SILENTLY catches the guard and falls back to
    CLIPEncoder — the "real GME index" premise of this whole SFT pipeline is then
    false, and the related-memory block the expert sees is CLIP-retrieved noise.
    Patch the soft guard before the gme remote code imports, so GMEEncoder
    actually loads.
    """
    import transformers.utils.versions as _ver
    _orig_require = _ver.require_version

    def _patched_require(requirement, hint=None):
        if "transformers" in str(requirement) and "4.52" in str(requirement):
            return
        return _orig_require(requirement, hint)

    _ver.require_version = _patched_require
    import transformers.utils as _tu
    if hasattr(_tu, "require_version"):
        _tu.require_version = _patched_require


def build_gme_runtime(
    retrieval_mode: str = "original_gme",
    planner_model: str = "",
    planner_base_url: str = "",
    planner_required: bool = False,
) -> Tuple[GMEEmbeddingCache, Optional[Any]]:
    """
    Instantiate ONLY the GME-2B multimodal retriever the env/inference use, and
    wrap it in the same memoizing cache the episode env installs. Does NOT load
    the Qwen2-VL-7B answerer (we never score QAs here).

    Hard-asserts the encoder is really GMEEncoder. CLIP is never accepted for
    expert generation because it changes the related-memory prompt and labels.

    ``original_gme`` preserves EpisodeBank's validated direct-cosine path.
    Planner/hybrid modes additionally return the same retriever class inference
    uses, with the shared embedding cache installed on its GME encoder.
    """
    _bypass_gme_version_guard()

    # ArgConfig (attribute-config), NOT MemoryConfig: MultiModalRetrieval only
    # needs config.encoder/.mode/.topk. MemoryConfig additionally dereferences
    # global_config.usable_gpu (to set CUDA_VISIBLE_DEVICES), which a bare
    # retrieval sub-config doesn't have. We let the GME model pick up whatever
    # GPUs are already visible (device_map='auto').
    from memengine.config.Config import ArgConfig  # noqa: E402
    from default_config.DefaultMMMemoryConfig import DEFAULT_MULTIMODAL_RETRIEVAL  # noqa: E402

    config = copy.deepcopy(DEFAULT_MULTIMODAL_RETRIEVAL)
    config["manager_retrieval_mode"] = retrieval_mode
    config["answer_retrieval_mode"] = retrieval_mode
    config["planner_model"] = planner_model
    config["planner_base_url"] = planner_base_url
    config["planner_required"] = bool(planner_required)

    if retrieval_mode == "original_gme":
        from memengine.function.MultiModalRetrieval import MultiModalRetrieval  # noqa: E402
        retriever_cls = MultiModalRetrieval
    elif retrieval_mode == "planner_gme":
        from memengine.function.PlannerGMERetrieval import PlannerGMERetrieval  # noqa: E402
        retriever_cls = PlannerGMERetrieval
    elif retrieval_mode == "hybrid_gme":
        from memengine.function.HybridGMERetrieval import HybridGMERetrieval  # noqa: E402
        retriever_cls = HybridGMERetrieval
    else:  # defensive: argparse already constrains this
        raise ValueError(f"unsupported retrieval mode: {retrieval_mode}")

    mmr = retriever_cls(ArgConfig(config))
    enc_cls = type(mmr.encoder).__name__
    print(f"[gen] retrieval_mode={retrieval_mode} encoder={enc_cls}")
    if enc_cls != "GMEEncoder":
        raise SystemExit(
            f"[gen] FATAL: retriever resolved to {enc_cls}, not GMEEncoder. "
            "Expert generation never permits CLIP because it would change the "
            "related-memory prompt. Fix the GME cache/environment before retrying."
        )
    cache = GMEEmbeddingCache(mmr.encoder)
    mmr.encoder = cache
    return cache, (None if retrieval_mode == "original_gme" else mmr)


# =============================================================================
# Dialogue selection
# =============================================================================

def dialogues_from_split(split_path: str) -> List[str]:
    """Unique data_name values from a file_order_*.jsonl split, in first-seen order."""
    seen: Dict[str, None] = {}
    with open(split_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            name = row.get("data_name")
            if name and name not in seen:
                seen[name] = None
    return list(seen.keys())


# =============================================================================
# OpenAI expert call
# =============================================================================

class OpenAIExpert:
    def __init__(
        self,
        model: str,
        system_msg: str,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 25000,
        timeout: float = 600.0,
        max_retries: int = 4,
        json_mode: bool = True,
        reasoning_effort: str = "high",
        api_mode: str = "auto",
    ) -> None:
        from openai import OpenAI  # imported lazily so the module loads without it
        kwargs: Dict[str, Any] = {"timeout": timeout}
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model
        self.system_msg = system_msg
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_retries = int(max_retries)
        # json_mode=False allows the expert brief reasoning before the JSON
        # (extracted by parse_manager_action); higher quality, more tokens.
        self.json_mode = bool(json_mode)
        self.reasoning_effort = reasoning_effort
        self.api_mode = (
            ("chat" if base_url else "responses") if api_mode == "auto" else api_mode
        )
        if self.api_mode not in {"responses", "chat"}:
            raise ValueError(f"unsupported API mode: {self.api_mode}")
        if self.api_mode == "responses" and not self.json_mode:
            raise ValueError(
                "Responses expert generation requires strict structured output; "
                "--expert-reasoning is only compatible with a custom chat endpoint"
            )
        # Direct OpenAI Chat Completions can also use strict Structured Outputs.
        # Custom OpenAI-compatible servers retain json_object compatibility.
        self.strict_structured_outputs = self.api_mode == "responses" or not base_url
        # Reasoning models (gpt-5*, o-series): max_completion_tokens (not
        # max_tokens), no custom temperature, support reasoning_effort.
        self.is_reasoning = model.lower().startswith(("gpt-5", "o1", "o3", "o4"))

    def _build_chat_request(
        self,
        messages: List[Dict[str, str]],
        output_format: str,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {"model": self.model, "messages": messages}
        if self.is_reasoning:
            req["max_completion_tokens"] = self.max_tokens
            if self.reasoning_effort:
                req["reasoning_effort"] = self.reasoning_effort
        else:
            req["max_tokens"] = self.max_tokens
            req["temperature"] = self.temperature
        if output_format == "json_schema":
            req["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "audited_memory_manager_trajectory",
                    "strict": True,
                    "schema": EXPERT_TRAJECTORY_JSON_SCHEMA,
                },
            }
        elif output_format == "json_object":
            req["response_format"] = {"type": "json_object"}
        return req

    @staticmethod
    def _format_parameter_unsupported(exc: Exception) -> bool:
        message = str(exc).casefold()
        status = getattr(exc, "status_code", None)
        return status == 400 and any(
            marker in message
            for marker in (
                "response_format", "json_schema", "json object", "unsupported",
                "unknown parameter",
            )
        )

    @staticmethod
    def _retryable(exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        if status in {408, 409, 429} or (isinstance(status, int) and status >= 500):
            return True
        return type(exc).__name__ in {
            "APIConnectionError", "APITimeoutError", "InternalServerError",
            "RateLimitError",
        } or str(exc).startswith("OpenAI response incomplete:")

    def _call_chat(self, messages: List[Dict[str, str]]) -> str:
        if not self.json_mode:
            output_format = "none"
        elif self.strict_structured_outputs:
            output_format = "json_schema"
        else:
            output_format = "json_object"
        try:
            response = self.client.chat.completions.create(
                **self._build_chat_request(messages, output_format)
            )
        except Exception as exc:
            # Only downgrade formatting when a custom endpoint explicitly says
            # the format parameter is unsupported. Auth/rate-limit/network
            # errors must never trigger a second, less constrained paid call.
            if not self._format_parameter_unsupported(exc):
                raise
            fallback = "json_object" if output_format == "json_schema" else "none"
            response = self.client.chat.completions.create(
                **self._build_chat_request(messages, fallback)
            )
        return response.choices[0].message.content or ""

    def _call_responses(self, messages: List[Dict[str, str]]) -> str:
        request: Dict[str, Any] = {
            "model": self.model,
            "input": messages,
            "max_output_tokens": self.max_tokens,
            "store": False,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "audited_memory_manager_trajectory",
                    "strict": True,
                    "schema": EXPERT_TRAJECTORY_JSON_SCHEMA,
                }
            },
        }
        if self.is_reasoning and self.reasoning_effort:
            request["reasoning"] = {"effort": self.reasoning_effort}
        elif not self.is_reasoning:
            request["temperature"] = self.temperature
        response = self.client.responses.create(**request)
        if getattr(response, "status", None) == "incomplete":
            details = getattr(response, "incomplete_details", None)
            reason = getattr(details, "reason", "unknown")
            raise RuntimeError(f"OpenAI response incomplete: {reason}")
        return getattr(response, "output_text", "") or ""

    def __call__(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": self.system_msg},
            {
                "role": "user",
                "content": f"{prompt}\n\n{EXPERT_AUDIT_USER_SUFFIX}",
            },
        ]
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                if self.api_mode == "responses":
                    return self._call_responses(messages)
                return self._call_chat(messages)
            except Exception as exc:
                last_err = exc
                if not self._retryable(exc) or attempt + 1 >= self.max_retries:
                    break
                wait = 2.0 * (attempt + 1)
                print(f"    [expert retry {attempt + 1}/{self.max_retries}] {exc} "
                      f"(sleep {wait:.0f}s)")
                time.sleep(wait)
        raise RuntimeError(f"expert call failed after {self.max_retries} retries: {last_err}")


class GeminiVertexExpert:
    """Gemini expert through the native Google Gen AI Vertex express-mode API."""

    api_mode = "gemini_generate_content"
    json_mode = True

    def __init__(
        self,
        model: str,
        system_msg: str,
        max_tokens: int = 25000,
        timeout: float = 600.0,
        max_retries: int = 4,
        reasoning_effort: str = "high",
    ) -> None:
        from google import genai
        from google.genai import types

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            key_path = os.path.expanduser("~/.gemini_api_key")
            if os.path.isfile(key_path):
                with open(key_path, "r", encoding="utf-8") as handle:
                    api_key = handle.read().strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set and ~/.gemini_api_key is unavailable"
            )
        if reasoning_effort not in {"low", "medium", "high"}:
            raise ValueError(
                "Gemini 3.1 Pro supports reasoning effort low, medium, or high"
            )

        self.client = genai.Client(
            vertexai=True,
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout * 1000)),
        )
        self.types = types
        self.model = model
        self.system_msg = system_msg
        self.max_tokens = int(max_tokens)
        self.max_retries = int(max_retries)
        self.reasoning_effort = reasoning_effort

    @staticmethod
    def _retryable(exc: Exception) -> bool:
        code = getattr(exc, "code", None)
        return code in {408, 409, 429} or (
            isinstance(code, int) and code >= 500
        )

    def __call__(self, prompt: str) -> str:
        last_err: Optional[Exception] = None
        thinking_level = getattr(
            self.types.ThinkingLevel,
            self.reasoning_effort.upper(),
        )
        config = self.types.GenerateContentConfig(
            system_instruction=self.system_msg,
            max_output_tokens=self.max_tokens,
            response_mime_type="application/json",
            response_json_schema=EXPERT_TRAJECTORY_JSON_SCHEMA,
            thinking_config=self.types.ThinkingConfig(
                thinking_level=thinking_level,
                include_thoughts=False,
            ),
        )
        contents = f"{prompt}\n\n{EXPERT_AUDIT_USER_SUFFIX}"
        for attempt in range(self.max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                text = getattr(response, "text", "") or ""
                if not text.strip():
                    raise RuntimeError("Gemini returned an empty response")
                return text
            except Exception as exc:
                last_err = exc
                if not self._retryable(exc) or attempt + 1 >= self.max_retries:
                    break
                wait = 2.0 * (attempt + 1)
                print(
                    f"    [expert retry {attempt + 1}/{self.max_retries}] "
                    f"{exc} (sleep {wait:.0f}s)",
                    flush=True,
                )
                time.sleep(wait)
        raise RuntimeError(
            f"Gemini expert call failed after {self.max_retries} retries: "
            f"{last_err}"
        )


# =============================================================================
# Per-dialogue generation
# =============================================================================

def generate_for_dialogue(
    data_name: str,
    data_dir: str,
    expert: Any,
    cache: GMEEmbeddingCache,
    retriever: Optional[Any],
    out_path: str,
    related_topk: int,
    max_prompt_text_chars: int,
    max_turns: Optional[int],
    max_units: Optional[int],
    validation_retries: int,
    invalid_policy: str,
    generation_fingerprint: str,
    retrieval_mode: str,
    sample_family: str,
    granularity: str = "session",
) -> Dict[str, int]:
    processed = load_processed_dialogs(data_name, data_dir)
    if max_turns is not None:
        processed = processed[:max_turns]

    bank = EpisodeBank(
        prefix_records=[],
        cache=cache,
        related_topk=related_topk,
        max_prompt_text_chars=max_prompt_text_chars,
        retriever=retriever,
    )

    stats = {"units": 0, "valid": 0, "skipped_invalid": 0,
             "ADD": 0, "UPDATE": 0, "DELETE": 0, "NOOP": 0,
             "final_bank": 0}
    # Raw outputs of skipped-invalid units, so a high skip rate is diagnosable
    # (truncation vs off-schema) instead of silently discarded. Written to
    # <out>.invalid.jsonl.
    invalid_samples: List[Dict[str, Any]] = []

    # A "unit" is what the expert decides on in ONE call: a single observation
    # (episode granularity) or a whole session segment (session granularity). The
    # SFT input is the build_manager_prompt string for that unit; the target is
    # the expert's batch JSON. Both modes evolve the bank with the expert's own
    # decisions (faithful, MemBuilder-style).
    if granularity == "session":
        units = _group_observations_by_session(processed)
    else:
        units = [[obs] for obs in processed]
    if max_units is not None:
        units = units[:max_units]

    tmp_path = out_path + ".tmp"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8") as fout:
        n_units = len(units)
        for unit_index, segment in enumerate(units):
            prompt_input = segment if granularity == "session" else segment[0]
            prompt, related = bank.prompt_for(prompt_input)
            num_before = len(bank)
            first_did = segment[0].get("dialogue_id", "")
            seg_label = (f"{first_did}..{segment[-1].get('dialogue_id', '')}"
                         if granularity == "session" else first_did)

            if unit_index < 3 or unit_index % 5 == 0:
                print(f"  [unit {unit_index}/{n_units} {seg_label}] mem={num_before} "
                      f"({len(segment)} obs) calling expert...", flush=True)

            expert_text = ""
            completion: Optional[str] = None
            scenario_tags: List[str] = []
            decision_certificate: Dict[str, Any] = {}
            parse_error = ""
            observation_ids = [
                str(obs.get("dialogue_id", "") or "").strip()
                for obs in segment
                if str(obs.get("dialogue_id", "") or "").strip()
            ]
            evidence_scope = _visible_evidence_scope(segment, related)
            observation_image_ids = _observation_image_ids(segment)
            for validation_attempt in range(validation_retries + 1):
                expert_prompt = prompt
                if parse_error:
                    expert_prompt += (
                        "\n\nEXPERT VALIDATION RETRY\n"
                        "The previous response was rejected by the local "
                        f"validator: {parse_error}\n"
                        "Regenerate the complete response from scratch and "
                        "correct this contract violation. Do not discuss the "
                        "error or add prose."
                    )
                expert_text = expert(expert_prompt)
                audited = parse_expert_trajectory_response(
                    expert_text,
                    related_memory_count=len(related),
                    allowed_observation_ids=observation_ids,
                    allowed_source_dialogue_ids=evidence_scope[
                        "source_dialogue_ids"
                    ],
                    allowed_source_image_ids=evidence_scope[
                        "source_image_ids"
                    ],
                    required_observation_image_ids=observation_image_ids,
                    allow_json_extraction=(
                        expert.api_mode == "chat" and not expert.json_mode
                    ),
                )
                if audited.valid:
                    completion = audited.completion
                    scenario_tags = audited.scenario_tags
                    decision_certificate = audited.decision_certificate
                    break
                parse_error = (
                    audited.parse_error or "audited expert validation failed"
                )
                if validation_attempt < validation_retries:
                    print(
                        f"    [schema retry {validation_attempt + 1}/"
                        f"{validation_retries}] {parse_error}",
                        flush=True,
                    )

            if completion is None:
                stats["units"] += 1
                stats["skipped_invalid"] += 1
                raw = expert_text or ""
                invalid_sample = {
                    "unit_index": unit_index,
                    "session_id": _observation_session_id(segment[0]),
                    "num_observations": len(segment),
                    "parse_error": parse_error,
                    "raw_len_chars": len(raw),
                    "raw_head": raw[:1500],
                    "raw_tail": raw[-500:],
                }
                invalid_samples.append(invalid_sample)
                inv_path = out_path + ".invalid.jsonl"
                with open(inv_path, "w", encoding="utf-8") as fi:
                    for sample in invalid_samples:
                        fi.write(json.dumps(json_safe(sample), ensure_ascii=False) + "\n")
                if invalid_policy == "fail":
                    raise RuntimeError(
                        f"expert output failed strict validation after "
                        f"{validation_retries + 1} call(s) for {data_name} "
                        f"{seg_label}: {parse_error}. Raw output logged to {inv_path}"
                    )
                # A skipped invalid session must not mutate the bank; later
                # prompts evolve only from validated expert actions.
                continue

            canonical_batch = parse_manager_batch_strict(
                completion,
                related_memory_count=len(related),
            )
            if not canonical_batch.valid:  # defensive: audited parser did this
                raise RuntimeError(
                    f"internal canonicalization failure for {data_name} {seg_label}: "
                    f"{canonical_batch.parse_error}"
                )
            for action_index, action in enumerate(canonical_batch.actions):
                if action.operation not in {"UPDATE", "DELETE"}:
                    continue
                resolved = resolve_target_record_indices(
                    action.target_memory_indices,
                    bank.records,
                    related,
                )
                if len(resolved) != len(action.target_memory_indices):
                    raise RuntimeError(
                        f"retrieval target-resolution mismatch before bank mutation "
                        f"for {data_name} {seg_label} actions[{action_index}]: "
                        f"local={action.target_memory_indices}, global={resolved}"
                    )

            expected_ops = [
                action.operation for action in canonical_batch.actions
            ] or ["NOOP"]
            action_log = bank.apply(prompt_input, completion, related)
            applied_ops = list(action_log.get("applied_operations", [])
                               or [action_log.get("applied_operation", "NOOP")])
            valid = bool(action_log.get("valid_action", False))
            if not valid or applied_ops != expected_ops:
                raise RuntimeError(
                    f"strict expert action did not execute exactly for {data_name} "
                    f"{seg_label}: expected={expected_ops}, applied={applied_ops}, "
                    f"log={json_safe(action_log)}"
                )

            stats["units"] += 1
            for op in applied_ops:
                stats[op] = stats.get(op, 0) + 1

            stats["valid"] += 1
            session_id = _observation_session_id(segment[0])
            sample_id = _sha256_text(
                f"{generation_fingerprint}:{data_name}:{unit_index}:{session_id}"
            )[:24]
            fout.write(json.dumps({
                "generation_format_version": GENERATION_FORMAT_VERSION,
                "generation_fingerprint": generation_fingerprint,
                "sample_id": sample_id,
                "data_name": data_name,
                "granularity": granularity,
                "retrieval_mode": retrieval_mode,
                "sample_family": sample_family,
                "scenario_tags": scenario_tags,
                "decision_certificate": decision_certificate,
                "evidence_scope": evidence_scope,
                "bank_provenance": {
                    "source": "expert",
                    "perturbations": [],
                },
                "validation": {
                    "schema_valid": True,
                    "targets_resolved": True,
                    "source_ids_grounded": True,
                    "visual_convention_valid": True,
                    "execution_exact": True,
                },
                "unit_index": unit_index,
                "turn_index": int(segment[0].get("observation_index",
                                                 segment[0].get("turn_index", unit_index))),
                "dialogue_id": first_did,
                "session_id": session_id,
                "observation_ids": observation_ids,
                "observation_image_ids": observation_image_ids,
                "num_observations": len(segment),
                "prompt": prompt,
                "completion": completion,
                "operation": (
                    applied_ops[0] if len(applied_ops) == 1 else "MULTI_ACTION"
                ),
                "action_count": len(canonical_batch.actions),
                "applied_operations": applied_ops,
                "valid": valid,
                "num_memories_before": num_before,
                "num_related_memories": len(related),
            }, ensure_ascii=False) + "\n")
            fout.flush()

    os.replace(tmp_path, out_path)
    if invalid_samples:
        inv_path = out_path + ".invalid.jsonl"
        with open(inv_path, "w", encoding="utf-8") as fi:
            for s in invalid_samples:
                fi.write(json.dumps(json_safe(s), ensure_ascii=False) + "\n")
        print(f"  [gen] {len(invalid_samples)} invalid unit(s) logged -> {inv_path}", flush=True)
    else:
        inv_path = out_path + ".invalid.jsonl"
        if os.path.exists(inv_path):
            os.unlink(inv_path)
    stats["final_bank"] = len(bank)
    return stats


def _observation_session_id(record: Dict[str, Any]) -> str:
    metadata = (
        record.get("metadata")
        if isinstance(record.get("metadata"), dict)
        else {}
    )
    session_id = str(metadata.get("session_id", "") or "").strip()
    if session_id:
        return session_id
    dialogue_id = str(record.get("dialogue_id", "") or "").strip()
    return dialogue_id.split(":", 1)[0] if ":" in dialogue_id else dialogue_id


def _group_observations_by_session(processed: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Contiguous per-session groups of processed observations (session mode)."""
    groups: List[List[Dict[str, Any]]] = []
    cur = None
    for rec in processed:
        sid = _observation_session_id(rec)
        if sid != cur:
            groups.append([])
            cur = sid
        groups[-1].append(rec)
    return groups


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pipeline_code_sha256(retrieval_mode: str) -> str:
    """Hash code that can change prompts, retrieval, parsing, or bank evolution."""
    paths = [
        os.path.abspath(__file__),
        os.path.join(THIS_DIR, "expert_trajectory_schema.py"),
        os.path.join(BENCHMARK_DIR, "memengine", "operation", "memory_manager.py"),
        os.path.join(THIS_DIR, "episode_memory_env.py"),
        os.path.join(BENCHMARK_DIR, "memengine", "function", "Encoder.py"),
        os.path.join(BENCHMARK_DIR, "memengine", "function", "MultiModalEncoder.py"),
        os.path.join(BENCHMARK_DIR, "memengine", "function", "MultiModalRetrieval.py"),
    ]
    if retrieval_mode in {"planner_gme", "hybrid_gme"}:
        paths.append(
            os.path.join(
                BENCHMARK_DIR, "memengine", "function", "PlannerGMERetrieval.py"
            )
        )
    if retrieval_mode == "hybrid_gme":
        paths.append(
            os.path.join(
                BENCHMARK_DIR, "memengine", "function", "HybridGMERetrieval.py"
            )
        )
    file_hashes = {
        os.path.relpath(path, REPO_ROOT): _sha256_file(path)
        for path in paths
    }
    return _sha256_text(
        json.dumps(file_hashes, sort_keys=True, separators=(",", ":"))
    )


def _source_dialogue_hashes(
    data_dir: str,
    data_names: List[str],
) -> Dict[str, str]:
    hashes: Dict[str, str] = {}
    for data_name in data_names:
        path = os.path.join(data_dir, "dialog", f"{data_name}.json")
        if not os.path.isfile(path):
            raise SystemExit(f"[gen] missing source dialogue file: {path}")
        hashes[data_name] = _sha256_file(path)
    return hashes


def _source_image_hashes(
    data_dir: str,
    data_names: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Aggregate every image byte used by each selected dialogue."""
    results: Dict[str, Dict[str, Any]] = {}
    for data_name in data_names:
        image_dir = os.path.join(data_dir, "image", data_name)
        paths: List[str] = []
        if os.path.isdir(image_dir):
            for root, _, filenames in os.walk(image_dir):
                paths.extend(os.path.join(root, name) for name in filenames)
        paths.sort()
        digest = hashlib.sha256()
        for path in paths:
            relative = os.path.relpath(path, image_dir)
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(bytes.fromhex(_sha256_file(path)))
        results[data_name] = {
            "file_count": len(paths),
            "sha256": digest.hexdigest(),
        }
    return results


def build_generation_manifest(
    args: argparse.Namespace,
    data_names: List[str],
    resolved_provider: str,
    resolved_api_mode: str,
) -> Dict[str, Any]:
    """Immutable run identity used to make --skip-existing safe."""
    identity = {
        "generation_format_version": GENERATION_FORMAT_VERSION,
        "trajectory_storage_format": TRAJECTORY_STORAGE_FORMAT,
        "data_names": data_names,
        "model": args.model,
        "provider": resolved_provider,
        "api_mode": resolved_api_mode,
        "custom_base_url": bool(args.base_url),
        "expert_reasoning": args.expert_reasoning,
        "expert_system_sha256": _sha256_text(EXPERT_SYSTEM_MSG),
        "expert_audit_suffix_sha256": _sha256_text(EXPERT_AUDIT_USER_SUFFIX),
        "expert_trajectory_schema_sha256": _sha256_text(
            json.dumps(
                EXPERT_TRAJECTORY_JSON_SCHEMA,
                sort_keys=True,
                separators=(",", ":"),
            )
        ),
        "sample_family": args.sample_family,
        "initial_sft_mixture_percent": INITIAL_SFT_MIXTURE_PERCENT,
        "reasoning_effort": args.reasoning_effort,
        "max_output_tokens": args.max_tokens,
        "temperature": (
            None if resolved_provider == "gemini_vertex" else args.temperature
        ),
        "granularity": args.granularity,
        "retrieval_mode": args.retrieval_mode,
        "related_topk": args.related_topk,
        "max_prompt_text_chars": args.max_prompt_text_chars,
        "max_turns": args.max_turns,
        "max_units": args.max_units,
        "planner_model": args.planner_model,
        "custom_planner_base_url": bool(args.planner_base_url),
        "planner_required": args.planner_required,
        "validation_retries": args.validation_retries,
        "invalid_policy": args.invalid_policy,
        "source_dialogue_sha256": _source_dialogue_hashes(
            args.data_dir, data_names
        ),
        "source_image_sha256": _source_image_hashes(args.data_dir, data_names),
        "pipeline_code_sha256": _pipeline_code_sha256(args.retrieval_mode),
        "manager_prompt_sha256": _sha256_text(MANAGER_SYSTEM_PROMPT.strip()),
        "manager_schema_sha256": _sha256_text(
            json.dumps(MANAGER_BATCH_JSON_SCHEMA, sort_keys=True, separators=(",", ":"))
        ),
    }
    fingerprint = _sha256_text(
        json.dumps(identity, sort_keys=True, separators=(",", ":"))
    )
    return {**identity, "generation_fingerprint": fingerprint}


def ensure_generation_manifest(out_dir: str, manifest: Dict[str, Any]) -> None:
    """
    Refuse to mix trajectories from different prompts/models/retrievers.

    This is what makes resumable ``--skip-existing`` safe: an old directory
    without a matching manifest cannot silently masquerade as a current run.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "_generation_manifest.json")
    existing_jsonl = [
        name
        for name in os.listdir(out_dir)
        if name.endswith(".jsonl") and not name.endswith(".invalid.jsonl")
    ]
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != manifest:
            changed = sorted(
                key
                for key in set(existing) | set(manifest)
                if existing.get(key) != manifest.get(key)
            )
            raise SystemExit(
                f"[gen] REFUSING to mix incompatible trajectories in {out_dir}. "
                f"Manifest fields changed: {changed}. Use a fresh versioned OUT_DIR."
            )
        return
    if existing_jsonl:
        raise SystemExit(
            f"[gen] REFUSING to reuse {out_dir}: it contains trajectory JSONL "
            "files but no current generation manifest. Use a fresh versioned OUT_DIR."
        )
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-split", help="file_order_*.jsonl; uses its unique data_names")
    src.add_argument("--dialogues", help="comma-separated data_name list")

    ap.add_argument("--out-dir", required=True, help="fresh/versioned output directory")
    ap.add_argument("--data-dir", default=os.path.join(REPO_ROOT, "data"),
                    help="dir containing dialog/ and image/ (default: <repo>/data)")
    ap.add_argument("--extra-dialogues", default="",
                    help="comma-separated dialogues appended to the split, e.g. a "
                         "whole-dialogue SFT validation set")
    ap.add_argument("--model", default="gpt-5.6", help="expert model id")
    ap.add_argument(
        "--provider",
        choices=["auto", "openai", "gemini_vertex"],
        default="auto",
        help="auto selects gemini_vertex for gemini-* models, else OpenAI",
    )
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible base url (optional)")
    ap.add_argument(
        "--api-mode",
        choices=["auto", "responses", "chat"],
        default="auto",
        help="auto = Responses for OpenAI, Chat Completions for a custom base URL",
    )
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="ignored for reasoning models (gpt-5*, o-series)")
    ap.add_argument("--max-tokens", type=int, default=25000,
                    help="reasoning + visible output budget. OpenAI recommends "
                         "starting with at least 25k for reasoning workloads.")
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="per-request client timeout in seconds. Must exceed the "
                         "worst-case generation time of one whole-session batch: "
                         "with the digest-era prompt, llama3.3-70B on one H200 "
                         "takes 80-120s+ per session, so the old 120s default "
                         "turned slow sessions into unwinnable retry loops "
                         "(each retry burned another timeout; job 11189403).")
    ap.add_argument("--reasoning-effort", default="high",
                    choices=["minimal", "none", "low", "medium", "high", "xhigh", "max"],
                    help="reasoning depth. GPT-5.6 supports none through max. High "
                         "is the quality-first expert default because the "
                         "ADD-vs-UPDATE-vs-DELETE adjudication is exactly where low "
                         "effort defaulted to the prompt's UPDATE bias and collapsed.")
    ap.add_argument("--related-topk", type=int, default=10,
                    help="related memories in the prompt (match GRPO env: 10)")
    ap.add_argument("--max-prompt-text-chars", type=int, default=700)
    ap.add_argument("--max-turns", type=int, default=None,
                    help="episode-mode debug only; rejected in session mode because "
                         "it would create a partial session")
    ap.add_argument("--max-units", type=int, default=None,
                    help="cap complete generation units per dialogue; in session mode "
                         "this means complete sessions")
    ap.add_argument(
        "--max-dialogues-this-run",
        type=int,
        default=None,
        help="execution-only cap over the manifest's dialogue list. This is not "
             "part of run identity, so a later --skip-existing run can remove "
             "the cap and continue without regenerating completed dialogues.",
    )
    ap.add_argument("--skip-existing", action="store_true",
                    help="resume only when the output manifest exactly matches")
    ap.add_argument("--bare-expert-system", action="store_true",
                    help="DEPRECATED no-op retained for old launch commands. The "
                         "expert now always returns an audited response envelope; "
                         "the student still receives actions-only JSON.")
    ap.add_argument("--expert-reasoning", action="store_true",
                    help="let the expert reason briefly before the JSON (drops "
                         "json_object mode; JSON is then extracted). Higher quality, "
                         "more tokens. Consider bumping --max-tokens.")
    ap.add_argument(
        "--retrieval-mode",
        choices=RETRIEVAL_MODES,
        default="original_gme",
        help="manager-write retrieval; original_gme is the stable default",
    )
    ap.add_argument("--planner-model", default="",
                    help="planner model for planner_gme/hybrid_gme; empty uses the "
                         "retriever's deterministic fallback unless required")
    ap.add_argument("--planner-base-url", default="",
                    help="OpenAI-compatible planner endpoint")
    ap.add_argument("--planner-required", action="store_true",
                    help="fail instead of using a deterministic planner fallback")
    ap.add_argument("--validation-retries", type=int, default=2,
                    help="new expert calls after strict schema/metadata failure")
    ap.add_argument("--invalid-policy", choices=["fail", "skip"], default="fail",
                    help="default fail preserves a fully valid state trajectory")
    ap.add_argument(
        "--sample-family",
        choices=[family for family in SAMPLE_FAMILIES if family != "recovery"],
        default="natural",
        help="trajectory pool label. Recovery is generated later from actual "
             "student-bank failures, not from this clean expert rollout.",
    )
    ap.add_argument("--granularity", choices=["episode", "session"], default="session",
                    help="episode = one expert decision per observation (original); "
                         "session = one batch decision per whole session (must match "
                         "the GRPO/eval granularity the manager is trained for).")
    args = ap.parse_args()

    if args.max_tokens <= 0:
        ap.error("--max-tokens must be positive")
    if args.related_topk <= 0:
        ap.error("--related-topk must be positive")
    if args.max_prompt_text_chars <= 0:
        ap.error("--max-prompt-text-chars must be positive")
    if args.validation_retries < 0:
        ap.error("--validation-retries must be non-negative")
    if args.max_units is not None and args.max_units <= 0:
        ap.error("--max-units must be positive")
    if args.max_dialogues_this_run is not None and args.max_dialogues_this_run <= 0:
        ap.error("--max-dialogues-this-run must be positive")
    if args.max_turns is not None and args.max_turns <= 0:
        ap.error("--max-turns must be positive")
    if args.granularity == "session" and args.max_turns is not None:
        ap.error("session mode cannot use --max-turns; use --max-units for full sessions")
    if args.model.lower().startswith("gpt-5.6") and args.reasoning_effort == "minimal":
        ap.error("GPT-5.6 does not support minimal effort; use none or higher")
    if args.retrieval_mode == "original_gme" and (
        args.planner_model or args.planner_base_url or args.planner_required
    ):
        ap.error("planner options require --retrieval-mode planner_gme or hybrid_gme")
    if args.planner_required and not args.planner_model:
        ap.error("--planner-required also requires --planner-model")
    if args.from_split:
        data_names = dialogues_from_split(args.from_split)
    else:
        data_names = [s.strip() for s in args.dialogues.split(",") if s.strip()]
    for name in (s.strip() for s in args.extra_dialogues.split(",")):
        if name and name not in data_names:
            data_names.append(name)
    if not data_names:
        ap.error("source selection contains no dialogue names")

    system_msg = EXPERT_SYSTEM_MSG
    resolved_provider = (
        ("gemini_vertex" if args.model.lower().startswith("gemini-") else "openai")
        if args.provider == "auto"
        else args.provider
    )
    if resolved_provider == "gemini_vertex":
        if args.base_url:
            ap.error("--base-url is not used by the native Gemini Vertex provider")
        if args.api_mode not in {"auto", "chat"}:
            ap.error("Gemini Vertex requires --api-mode auto (preferred) or chat")
        if args.expert_reasoning:
            ap.error("Gemini Vertex always uses structured output with hidden thinking")
        if args.reasoning_effort not in {"low", "medium", "high"}:
            ap.error("Gemini 3.1 Pro supports low, medium, or high reasoning effort")
        resolved_api_mode = "gemini_generate_content"
    else:
        resolved_api_mode = (
            ("chat" if args.base_url else "responses")
            if args.api_mode == "auto"
            else args.api_mode
        )
    if resolved_api_mode == "responses" and args.expert_reasoning:
        ap.error("--expert-reasoning is incompatible with Responses structured output")
    manifest = build_generation_manifest(
        args,
        data_names,
        resolved_provider,
        resolved_api_mode,
    )
    ensure_generation_manifest(args.out_dir, manifest)
    print(f"[gen] {len(data_names)} dialogue(s): {data_names}")
    print(f"[gen] expert model: {args.model}  related_topk={args.related_topk}  "
          f"granularity={args.granularity}  "
          f"provider={resolved_provider} api={resolved_api_mode} "
          f"retrieval={args.retrieval_mode}  "
          f"family={args.sample_family} storage={TRAJECTORY_STORAGE_FORMAT}  "
          f"reasoning={args.expert_reasoning}")

    cache, retriever = build_gme_runtime(
        retrieval_mode=args.retrieval_mode,
        planner_model=args.planner_model,
        planner_base_url=args.planner_base_url,
        planner_required=args.planner_required,
    )
    if resolved_provider == "gemini_vertex":
        expert = GeminiVertexExpert(
            model=args.model,
            system_msg=system_msg,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            reasoning_effort=args.reasoning_effort,
        )
    else:
        expert = OpenAIExpert(
            model=args.model,
            system_msg=system_msg,
            base_url=args.base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            json_mode=not args.expert_reasoning,
            reasoning_effort=args.reasoning_effort,
            api_mode=args.api_mode,
        )

    grand: Dict[str, int] = {}
    run_data_names = (
        data_names[:args.max_dialogues_this_run]
        if args.max_dialogues_this_run is not None
        else data_names
    )
    if args.max_dialogues_this_run is not None:
        print(
            f"[gen] execution cap: processing {len(run_data_names)}/"
            f"{len(data_names)} dialogue(s) this run; completed files remain "
            "resumable with --skip-existing",
            flush=True,
        )
    for data_name in run_data_names:
        out_path = os.path.join(args.out_dir, f"{data_name}.jsonl")
        if args.skip_existing and os.path.exists(out_path):
            print(f"[gen] skip existing: {data_name}")
            continue
        t0 = time.time()
        print(f"[gen] === {data_name} ===")
        stats = generate_for_dialogue(
            data_name=data_name,
            data_dir=args.data_dir,
            expert=expert,
            cache=cache,
            retriever=retriever,
            out_path=out_path,
            related_topk=args.related_topk,
            max_prompt_text_chars=args.max_prompt_text_chars,
            max_turns=args.max_turns,
            max_units=args.max_units,
            validation_retries=args.validation_retries,
            invalid_policy=args.invalid_policy,
            generation_fingerprint=manifest["generation_fingerprint"],
            retrieval_mode=args.retrieval_mode,
            sample_family=args.sample_family,
            granularity=args.granularity,
        )
        dt = time.time() - t0
        print(f"[gen] {data_name}: {stats}  ({dt:.0f}s, "
              f"cache hits={cache.hits} misses={cache.misses})")
        # Snowball / collapse guardrail: a healthy bank grows several atomic
        # memories per session. If a dialogue ends with very few memories relative
        # to its ADD opportunities, the expert is over-merging into mega-memories.
        adds = stats.get("ADD", 0)
        fb = stats.get("final_bank", 0)
        if adds >= 30 and fb < 0.4 * adds:
            print(f"[gen] WARNING: {data_name} collapsed — {adds} ADDs -> only "
                  f"{fb} memories (<40%). Expert may be over-merging.")
        for k, v in stats.items():
            grand[k] = grand.get(k, 0) + v

    print(f"[gen] DONE. totals: {grand}")
    print(f"[gen] valid SFT samples: {grand.get('valid', 0)} "
          f"(skipped invalid: {grand.get('skipped_invalid', 0)})")
    n_ops = sum(grand.get(op, 0) for op in ("ADD", "UPDATE", "DELETE", "NOOP")) or 1
    print("[gen] op mix: " + "  ".join(
        f"{op}={grand.get(op, 0)} ({100 * grand.get(op, 0) / n_ops:.1f}%)"
        for op in ("ADD", "UPDATE", "DELETE", "NOOP")))
    if grand.get("UPDATE", 0) > 0.6 * n_ops:
        print("[gen] WARNING: UPDATE > 60% of ops — the SFT set is still "
              "UPDATE-collapsed. Re-check the expert prompt and reasoning effort. "
              "Do not downsample individual actions out of session targets.")


if __name__ == "__main__":
    main()
