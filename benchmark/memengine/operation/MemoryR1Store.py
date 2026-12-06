#!/usr/bin/env python3
"""
MemoryR1Store.py

Manager-controlled store operation for MemoryR1MMMemory (inference-time).

    new observation(s)
        -> retrieve related old memories from the current bank
        -> call the Memory Manager
        -> manager returns a BATCH of ADD/UPDATE/DELETE/NOOP actions
        -> apply the batch
        -> rebuild storage and retrieval index

GRANULARITY
-----------
    "session"  (default): the manager sees the WHOLE session at once. __call__
                          buffers observations and flushes one batch decision per
                          session (on session change, or via flush()). Mirrors the
                          session-level training granularity.
    "episode"           : the manager decides on EACH incoming observation
                          (one observation per call), as before.

ALL action-schema / prompt / parse / apply logic now lives in
memengine.operation.memory_manager (the single source of truth shared with
training). This file only owns the inference plumbing: manager calling
(local/api/canned), related retrieval, bank rebuild, logging.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence

from memengine.operation.memory_manager import (  # canonical schema/parser/executor
    MANAGER_SYSTEM_PROMPT,
    apply_manager_action,
    build_manager_prompt,
    build_record_from_observation,
    json_safe,
    normalize_images,
    parse_manager_batch,
    pin_entity_overviews,
)
from memengine.utils.RetrievalTrace import write_retrieval_trace

__all__ = ["MemoryR1MMMemoryStore", "MANAGER_SYSTEM_PROMPT", "build_manager_prompt"]


def cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _remove_runtime_keys(record: Dict[str, Any]) -> Dict[str, Any]:
    record = copy.deepcopy(record)
    for key in ("_mid", "mid", "_rank", "_score", "_record_index", "record_index",
                "_global_index", "global_index", "counter_id"):
        record.pop(key, None)
    return record


def _session_id_of(observation: Dict[str, Any]) -> str:
    """Session key for buffering: metadata.session_id, else dialogue_id prefix."""
    meta = observation.get("metadata") if isinstance(observation.get("metadata"), dict) else {}
    sid = meta.get("session_id")
    if sid:
        return str(sid)
    did = str(observation.get("dialogue_id", "") or "")
    return did.split(":")[0] if ":" in did else did


def _first_json_object_end(text: str) -> Optional[int]:
    """Exclusive end offset of the first balanced top-level JSON object."""
    depth = 0
    in_string = False
    escape = False
    opened = False
    for offset, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
            opened = True
        elif ch == "}":
            if not opened:
                continue
            depth -= 1
            if opened and depth == 0:
                return offset + 1
    return None


def _first_json_object_closed(text: str) -> bool:
    """True once the first top-level {...} in `text` is balanced (string-aware)."""
    return _first_json_object_end(text) is not None


def _first_manager_batch_end(text: str) -> Optional[int]:
    """Exclusive end offset of the first complete ``{"actions": [...]}`` batch."""
    for match in re.finditer(r'\{\s*"actions"\s*:', text):
        start = match.start()
        depth = 0
        in_string = False
        escape = False
        for offset in range(start, len(text)):
            char = text[offset]
            if escape:
                escape = False
                continue
            if char == "\\":
                escape = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        candidate = json.loads(text[start : offset + 1])
                    except Exception:
                        break
                    if isinstance(candidate, dict) and isinstance(candidate.get("actions"), list):
                        return offset + 1
                    break
    return None


def _stream_first_manager_batch(stream: Any) -> str:
    """Consume a completion stream through its first complete manager batch."""
    parts: List[str] = []
    try:
        for event in stream:
            choices = getattr(event, "choices", None) or []
            if not choices:
                continue
            parts.append(getattr(choices[0], "text", "") or "")
            content = "".join(parts)
            object_end = _first_manager_batch_end(content)
            if object_end is not None:
                return content[:object_end]
        return "".join(parts)
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()


def _manager_stopping_criteria(tokenizer: Any, prompt_len: int,
                               check_every: int = 16,
                               max_operations: int = 40,
                               wait_for_think_end: bool = False):
    """
    Generation guards for the local manager:
      1. stop as soon as the top-level {"actions": [...]} object closes (the
         model has nothing legitimate to say after it, only instruction echo);
      2. stop when the batch exceeds `max_operations` actions — expert targets
         top out at 24, so beyond that the model is in a repetition loop and
         would otherwise burn the full token budget producing duplicates.
    Truncation salvage in parse_manager_batch keeps the unique prefix either way.
    """
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _StopOnClosedJsonOrLoop(StoppingCriteria):
        def __init__(self) -> None:
            super().__init__()
            self._steps = 0

        def __call__(self, input_ids, scores, **kwargs) -> bool:
            self._steps += 1
            if self._steps % check_every:
                return False
            text = tokenizer.decode(
                input_ids[0, prompt_len:], skip_special_tokens=not wait_for_think_end
            )
            if wait_for_think_end:
                marker = "</think>"
                if marker not in text:
                    return False
                text = text.rsplit(marker, 1)[-1]
            if _first_manager_batch_end(text) is not None:
                return True
            return text.count('"operation"') > max_operations

    return StoppingCriteriaList([_StopOnClosedJsonOrLoop()])


# =============================================================================
# Store operation
# =============================================================================

class MemoryR1MMMemoryStore:
    """Manager-controlled store op. Replaces MMMemoryStore as self.store_op."""

    def __init__(self, config: Any, storage: Any, multimodal_retrieval: Any,
                 base_store_op: Any) -> None:
        self.config = config
        self.storage = storage
        self.multimodal_retrieval = multimodal_retrieval
        self.base_store_op = base_store_op

        # Manager prompt version: "original" = text-only (the paper's setting);
        # "pixel_instruction" = OPTIONAL mode where the local manager also sees image pixels.
        from memengine.operation import memory_manager as _mm
        self._pixel_guard_mm = _mm
        self._pixel_mode = bool(_mm.MANAGER_PROMPT_EXPECTS_PIXELS)
        self._local_processor = None

        self.enabled = bool(cfg_get(config, "enabled", False))
        self.mode = str(cfg_get(config, "mode", "disabled")).lower()
        # pixel_instruction needs real image tensors: only the local manager can take them
        # (the API / canned modes are text-only). Refuse here, loudly, not inside the
        # exception-swallowing manager call.
        if self.enabled:
            self._pixel_guard_mm.require_pixel_capable(
                f"MemoryR1MMMemoryStore manager mode={self.mode!r}", feeds_pixels=(self.mode == "local"))
        # episode = decide per observation; session = decide per whole session.
        self.granularity = str(cfg_get(config, "granularity", "session")).lower()

        self.related_topk = int(cfg_get(config, "related_topk", 10))
        # Max entity_overview records pinned into the related list beyond top-k
        # (see pin_entity_overviews). 0 disables pinning.
        self.overview_pin_cap = int(cfg_get(config, "overview_pin_cap", 12))
        self.max_prompt_text_chars = int(cfg_get(config, "max_prompt_text_chars", 700))
        self.fallback_operation = str(cfg_get(config, "fallback_operation", "ADD")).upper()

        self.manager_model = cfg_get(config, "model", os.environ.get("MEMORY_R1_MANAGER_MODEL", ""))
        self.manager_base_url = cfg_get(config, "base_url", os.environ.get("MEMORY_R1_MANAGER_BASE_URL", ""))
        self.manager_api_key = cfg_get(config, "api_key", os.environ.get("MEMORY_R1_MANAGER_API_KEY", "EMPTY"))

        self.temperature = float(cfg_get(config, "temperature", 0.0))
        # Nucleus sampling cutoff, active only when temperature > 0. Default 1.0
        # (no-op); Qwen's recommended pairing is temperature 0.7 + top_p 0.8.
        self.top_p = float(cfg_get(
            config, "top_p", os.environ.get("MEMORY_R1_MANAGER_TOP_P", "1.0")))
        self.max_tokens = int(cfg_get(config, "max_tokens", 1024))
        # Whole-session batches with the digest-era prompt take 80-120s+ on
        # llama3.3/H200; 120s made slow sessions unwinnable retry loops.
        self.timeout = float(cfg_get(
            config, "timeout", os.environ.get("MEMORY_R1_MANAGER_TIMEOUT", "600")
        ))
        # OpenAI-compatible servers can occasionally return HTTP 200 with an
        # empty completion. Retry only that invalid response; ordinary
        # non-empty generations retain the exact same decoding path.
        self.manager_empty_attempts = max(1, int(cfg_get(
            config,
            "empty_attempts",
            os.environ.get("MEMORY_R1_MANAGER_EMPTY_ATTEMPTS", "3"),
        )))

        # Local in-process manager (mode="local").
        self.manager_base_model = cfg_get(
            config, "base_model",
            os.environ.get("MEMORY_R1_MANAGER_BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct"))
        self.manager_adapter_path = cfg_get(
            config, "adapter_path", os.environ.get("MEMORY_R1_MANAGER_ADAPTER", ""))
        self.manager_dtype = cfg_get(config, "dtype", os.environ.get("MEMORY_R1_MANAGER_DTYPE", "bf16"))
        self.manager_thinking = str(cfg_get(
            config, "thinking", os.environ.get("MEMORY_R1_MANAGER_THINKING", "false")
        )).strip().lower() in {"1", "true", "yes", "on"}
        self.manager_reasoning_effort = str(cfg_get(
            config, "reasoning_effort", os.environ.get("MEMORY_R1_MANAGER_REASONING_EFFORT", "medium")
        ))
        self.manager_input_format = str(cfg_get(
            config, "input_format",
            os.environ.get("MEMORY_R1_MANAGER_INPUT_FORMAT", "legacy_raw_v0"),
        )).strip().lower()
        if self.manager_input_format not in {"legacy_raw_v0", "baseline_chat_v1"}:
            raise ValueError(
                f"unsupported manager input format: {self.manager_input_format}"
            )
        self.manager_max_prompt_length = int(cfg_get(config, "max_prompt_length", 4096))
        self._local_model = None
        self._local_tokenizer = None

        print(f"[MemoryR1] manager prompt version: {_mm.MANAGER_PROMPT_VERSION}")

        # An explicit run-level path must override the default config so SLURM
        # jobs do not append manager actions to one shared repository log.
        self.log_path = os.environ.get("MEMORY_R1_MANAGER_LOG", "") or cfg_get(
            config, "log_path", ""
        )

        # Source-of-truth records. We rebuild storage/retrieval from this.
        self.records: List[Dict[str, Any]] = []
        self.logs: List[Dict[str, Any]] = []
        self.last_log: Optional[Dict[str, Any]] = None

        # Populated by run_bench only for opt-in Stage-0 artifacts. It is not
        # included in manager prompts and does not affect manager decisions.
        self.retrieval_trace_context: Dict[str, Any] = {}
        self._last_related_query: Optional[Dict[str, Any]] = None

        # Session-mode buffer.
        self._session_buffer: List[Dict[str, Any]] = []
        self._session_buffer_id: Optional[str] = None

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------

    def __call__(self, observation: Dict[str, Any]) -> None:
        observation = json_safe(_remove_runtime_keys(copy.deepcopy(observation)))

        if not self.enabled or self.mode in {"disabled", "none", ""}:
            self._baseline_add(observation)
            return

        if self.granularity == "session":
            sid = _session_id_of(observation)
            if self._session_buffer and sid != self._session_buffer_id:
                self.flush()
            self._session_buffer.append(observation)
            self._session_buffer_id = sid
            return

        # episode (per-observation) granularity
        self._process_segment([observation])

    def flush(self) -> None:
        """Process any buffered session (session granularity). Call at ingest end."""
        if self._session_buffer:
            buffered = self._session_buffer
            self._session_buffer = []
            self._session_buffer_id = None
            self._process_segment(buffered)

    # ------------------------------------------------------------------
    # Segment processing (1 obs for episode, whole session for session mode)
    # ------------------------------------------------------------------

    def _process_segment(self, observations: List[Dict[str, Any]]) -> None:
        related = self._retrieve_related_for_segment(observations, topk=self.related_topk)
        raw_related_count = len(related)
        # Pin the bank's entity_overview records into the related list so they are
        # always visible and UPDATE-targetable (top-k similarity alone routinely
        # misses them, silently blocking cross-session overview UPDATEs). Done
        # ABOVE raw retrieval so recall parity with the training environment is untouched.
        related = pin_entity_overviews(related, self.records, cap=self.overview_pin_cap)
        project_records = getattr(
            self.multimodal_retrieval, "project_annotated_records", None
        )
        if callable(project_records):
            # Pinned records are added after raw retrieval. Re-project the whole
            # delivered list so pinning cannot bypass the planner evidence cap.
            related = project_records(related, context="manager_write")

        write_retrieval_trace(
            context="manager_write",
            query=self._last_related_query or {},
            records=self.records,
            retriever=self.multimodal_retrieval,
            selected_records=related,
            trace_context=self.retrieval_trace_context,
            extra={
                "granularity": self.granularity,
                "segment_dialogue_ids": [o.get("dialogue_id", "") for o in observations],
                "num_observations": len(observations),
                "raw_related_count": raw_related_count,
                "delivered_related_count": len(related),
                "num_pinned_overviews": sum(1 for r in related if r.get("_pinned_overview")),
            },
        )

        prompt_input = observations[0] if len(observations) == 1 else observations
        prompt = build_manager_prompt(
            new_observation=prompt_input,
            related_old_memories=related,
            max_text_chars=self.max_prompt_text_chars,
        )

        raw_output = self._call_manager(prompt, observations)

        old_count = len(self.records)
        new_records, op_log = apply_manager_action(
            records=self.records,
            new_observation=observations if len(observations) > 1 else observations[0],
            action=raw_output,
            related_old_memories=related,
            inplace=False,
        )

        self.records = new_records
        self._rebuild_storage_and_retrieval()

        log = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "granularity": self.granularity,
            "segment_dialogue_ids": [o.get("dialogue_id", "") for o in observations],
            "num_observations": len(observations),
            "manager_enabled": self.enabled,
            "manager_mode": self.mode,
            "related_topk": self.related_topk,
            "overview_pin_cap": self.overview_pin_cap,
            "num_related_old_memories": len(related),
            "num_pinned_overviews": sum(1 for r in related if r.get("_pinned_overview")),
            "raw_manager_output": raw_output,
            "operation_log": op_log,
            "old_count": old_count,
            "new_count": len(self.records),
        }
        self.last_log = json_safe(log)
        self.logs.append(self.last_log)
        self._write_log(self.last_log)

    # ------------------------------------------------------------------
    # Reset / accessors
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self.records = []
        self.logs = []
        self.last_log = None
        self._session_buffer = []
        self._session_buffer_id = None
        self._last_related_query = None
        for obj in (self.storage, self.multimodal_retrieval, self.base_store_op):
            if hasattr(obj, "reset"):
                try:
                    obj.reset()
                except Exception:
                    pass

    def get_records(self) -> List[Dict[str, Any]]:
        return [json_safe(copy.deepcopy(r)) for r in self.records]

    def get_logs(self) -> List[Dict[str, Any]]:
        return [json_safe(copy.deepcopy(r)) for r in self.logs]

    # ------------------------------------------------------------------
    # Baseline ADD (manager disabled)
    # ------------------------------------------------------------------

    def _baseline_add(self, observation: Dict[str, Any]) -> None:
        clean = json_safe(_remove_runtime_keys(copy.deepcopy(observation)))
        self.records.append(clean)
        self.base_store_op(copy.deepcopy(clean))

    # ------------------------------------------------------------------
    # Manager call
    # ------------------------------------------------------------------

    def _canned_add_batch(self, observations: Sequence[Dict[str, Any]], reason: str) -> str:
        """ADD each observation (modes add/heuristic, or misconfigured manager)."""
        actions = []
        for obs in observations:
            actions.append({
                "operation": "ADD",
                "target_memory_indices": [],
                "memory": {
                    "text": obs.get("text", ""),
                    "metadata": {},
                    "images": normalize_images(obs),
                },
            })
        return json.dumps({"actions": actions, "_reason": reason}, ensure_ascii=False)

    def _call_manager(self, prompt: str, observations: Sequence[Dict[str, Any]]) -> str:
        if self.mode == "local":
            return self._call_local_manager(prompt, observations)
        if self.mode == "api":
            return self._call_openai_compatible_manager(prompt, observations)
        if self.mode in {"add", "heuristic"}:
            return self._canned_add_batch(observations, f"manager_mode={self.mode}")
        return self._canned_add_batch(observations, f"unknown manager mode={self.mode}; fallback ADD")

    def _call_openai_compatible_manager(self, prompt: str,
                                        observations: Sequence[Dict[str, Any]]) -> str:
        if not self.manager_model:
            return self._canned_add_batch(observations, "manager model not configured; fallback ADD")
        try:
            from openai import OpenAI
        except Exception as exc:
            return self._canned_add_batch(observations, f"openai unavailable: {exc}; fallback ADD")
        try:
            kwargs = {
                "api_key": self.manager_api_key or "EMPTY",
                "timeout": self.timeout,
                "max_retries": 6,
            }
            if self.manager_base_url:
                kwargs["base_url"] = self.manager_base_url
            client = OpenAI(**kwargs)

            def request_nonempty(request):
                for attempt in range(1, self.manager_empty_attempts + 1):
                    content = request() or ""
                    if content.strip():
                        return content
                    print(
                        f"[MemoryR1] empty manager completion; retrying "
                        f"attempt={attempt}/{self.manager_empty_attempts}",
                        flush=True,
                    )
                    if attempt < self.manager_empty_attempts:
                        time.sleep(min(attempt, 2))
                return ""

            if self.manager_input_format == "baseline_chat_v1":
                messages = [
                    {
                        "role": "system",
                        "content": "You are a Memory-R1 memory manager. Return JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ]
                print(f"[MemoryR1] POST chat manager={self.manager_model}", flush=True)
                return request_nonempty(
                    lambda: client.chat.completions.create(
                        model=self.manager_model,
                        messages=messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        response_format={"type": "json_object"},
                        extra_body={
                            "structured_outputs": {"json_object": True},
                            "chat_template_kwargs": {
                                "enable_thinking": False,
                                "reasoning_effort": "medium",
                            },
                        },
                    ).choices[0].message.content,
                )
            if self.manager_thinking:
                messages = [
                    {
                        "role": "system",
                        "content": "You are a Memory-R1 memory manager. Return the requested JSON action object.",
                    },
                    {"role": "user", "content": prompt},
                ]
                print(f"[MemoryR1] POST chat manager={self.manager_model}", flush=True)
                return request_nonempty(
                    lambda: client.chat.completions.create(
                        model=self.manager_model,
                        messages=messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        response_format={"type": "json_object"},
                        extra_body={"chat_template_kwargs": {
                            "enable_thinking": True,
                            "reasoning_effort": self.manager_reasoning_effort,
                        }},
                    ).choices[0].message.content,
                )

            # Match the local non-thinking path exactly: the manager prompt is
            # a raw completion prompt, not wrapped in a chat template. Streaming
            # aborts generation at the first balanced top-level JSON object,
            # reproducing the local dynamic stop while leaving greedy model and
            # tokenizer inputs unchanged.
            print(f"[MemoryR1] POST completion manager={self.manager_model}", flush=True)

            def stream_completion() -> str:
                return _stream_first_manager_batch(client.completions.create(
                    model=self.manager_model,
                    prompt=prompt,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    stream=True,
                    extra_body={"structured_outputs": {"json_object": True}},
                ))

            return request_nonempty(stream_completion)
        except Exception as exc:
            # Keep failures visible to the standard parse-failure fallback and
            # manager log instead of disguising transport errors as valid JSON.
            return f"manager API error: {exc}"

    def _ensure_local_manager(self) -> None:
        if self._local_model is not None:
            return
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        try:
            from peft import PeftModel
        except Exception:
            PeftModel = None

        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        torch_dtype = dtype_map.get(str(self.manager_dtype).lower(), torch.bfloat16)

        tokenizer = AutoTokenizer.from_pretrained(self.manager_base_model, trust_remote_code=True)
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"[MemoryR1] Loading local manager base: {self.manager_base_model}")
        model_config = AutoConfig.from_pretrained(
            self.manager_base_model, trust_remote_code=True
        )
        self._local_processor = None
        if self._pixel_mode:
            from memengine.operation import manager_pixels
            manager_pixels.check_model_type(getattr(model_config, "model_type", ""),
                                            "MemoryR1MMMemoryStore local manager")
            self._local_processor = manager_pixels.get_processor(self.manager_base_model)
        if getattr(model_config, "model_type", "") == "qwen2_vl":
            # The manager remains caption-only: Qwen2-VL is used as the policy
            # architecture, but no image placeholders or pixel tensors are
            # supplied. AutoModelForCausalLM does not recognize qwen2_vl in the
            # Transformers version pinned for GME.
            from transformers import Qwen2VLForConditionalGeneration

            model_class = Qwen2VLForConditionalGeneration
        elif getattr(model_config, "model_type", "") in ("qwen3_5", "qwen3_5_moe"):
            # Qwen3.5 stack (transformers>=5.x); still caption-only raw text.
            from transformers import Qwen3_5ForConditionalGeneration

            model_class = Qwen3_5ForConditionalGeneration
        elif getattr(model_config, "model_type", "") == "gemma4":
            # Gemma4 is exposed as a conditional-generation architecture rather
            # than through AutoModelForCausalLM in the pinned Transformers stack.
            # The manager remains caption-only and receives the same raw prompt.
            from transformers import Gemma4ForConditionalGeneration

            model_class = Gemma4ForConditionalGeneration
        else:
            model_class = AutoModelForCausalLM
        model = model_class.from_pretrained(
            self.manager_base_model, torch_dtype=torch_dtype,
            device_map="auto", trust_remote_code=True)
        if self.manager_adapter_path:
            if PeftModel is None:
                raise ImportError("peft is required for the local manager adapter.")
            print(f"[MemoryR1] Loading local manager adapter: {self.manager_adapter_path}")
            model = PeftModel.from_pretrained(model, self.manager_adapter_path)
        model.eval()
        self._local_model = model
        self._local_tokenizer = tokenizer

    def _call_local_manager(self, prompt: str,
                            observations: Optional[Sequence[Dict[str, Any]]] = None) -> str:
        try:
            import torch
            self._ensure_local_manager()
            tok = self._local_tokenizer
            model = self._local_model
            if self._pixel_mode:
                # OPTIONAL pixel_instruction mode: add the `pixels:` lines and feed the image
                # tensors. Default (original prompt) takes the unchanged text-only branch below.
                from memengine.operation import manager_pixels
                prompt, image_paths = manager_pixels.insert_pixel_lines(prompt, list(observations or []))
                batch = manager_pixels.build_inputs(self._local_processor, [prompt], [image_paths])
            else:
                if self.manager_input_format == "baseline_chat_v1":
                    # Exact manager-input format used by the Qwen27 SFT and
                    # GRPO recipes. This changes only the transport wrapper,
                    # not the canonical manager prompt.
                    batch = tok.apply_chat_template(
                        [
                            {
                                "role": "system",
                                "content": [{
                                    "type": "text",
                                    "text": "You are a Memory-R1 memory manager. Return JSON only.",
                                }],
                            },
                            {
                                "role": "user",
                                "content": [{"type": "text", "text": prompt}],
                            },
                        ],
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=True,
                        return_tensors="pt",
                        enable_thinking=False,
                        reasoning_effort="medium",
                    )
                elif self.manager_thinking:
                    model_input = tok.apply_chat_template(
                        [
                            {
                                "role": "system",
                                "content": "You are a Memory-R1 memory manager. Return the requested JSON action object.",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=True,
                        reasoning_effort=self.manager_reasoning_effort,
                    )
                    batch = tok(
                        [model_input],
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                    )
                else:
                    batch = tok(
                        [prompt],
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                    )
            device = next(model.parameters()).device
            batch = {k: v.to(device) for k, v in batch.items()}
            input_len = batch["input_ids"].shape[1]
            if input_len > self.manager_max_prompt_length:
                raise ValueError(
                    f"manager prompt has {input_len} tokens, exceeding configured "
                    f"maximum {self.manager_max_prompt_length}; prompt truncation "
                    "is forbidden because it would drop training-time evidence"
                )
            text_config = getattr(model.config, "text_config", None)
            context_length = int(getattr(
                model.config, "max_position_embeddings",
                getattr(text_config, "max_position_embeddings", 32768),
            ))
            max_new_tokens = min(
                self.max_tokens,
                context_length - input_len,
            )
            if max_new_tokens <= 0:
                raise ValueError(
                    f"manager prompt consumes the full {context_length}-token context"
                )
            do_sample = self.temperature > 0
            gen_kwargs = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.pad_token_id,
                          "eos_token_id": tok.eos_token_id, "do_sample": do_sample,
                          "stopping_criteria": _manager_stopping_criteria(
                              tok, input_len, wait_for_think_end=self.manager_thinking
                          )}
            if do_sample:
                gen_kwargs["temperature"] = self.temperature
                gen_kwargs["top_p"] = self.top_p
            with torch.no_grad():
                output_ids = model.generate(**batch, **gen_kwargs)
            return tok.decode(output_ids[0, input_len:], skip_special_tokens=True)
        except NotImplementedError:
            raise        # pixel-mode misconfiguration: fail the run, never degrade silently
        except Exception as exc:
            # Deliberately NOT valid JSON: the old {"actions": []} return made an
            # errored session look like a valid NOOP and starved the bank. A bare
            # error string fails parsing, so the standard parse-failure fallback
            # ADDs the raw observations (bank stays usable) while the session is
            # honestly logged as a manager failure (valid_action=False).
            return f"local manager error: {exc}"

    # ------------------------------------------------------------------
    # Related retrieval (segment-level)
    # ------------------------------------------------------------------

    def _retrieve_related_for_segment(self, observations: Sequence[Dict[str, Any]],
                                      topk: int) -> List[Dict[str, Any]]:
        # Query = concatenated segment text + the segment's first image (if any),
        # so session-mode related retrieval reflects the whole session.
        query_text = "\n".join(str(o.get("text", "")) for o in observations)
        query_image = None
        for o in observations:
            imgs = normalize_images(o)
            if imgs and imgs[0].get("path"):
                query_image = {"path": imgs[0]["path"], "caption": imgs[0].get("caption", ""),
                               "img_id": imgs[0].get("img_id", "")}
                break
        query = {"text": query_text, "image": query_image}
        self._last_related_query = copy.deepcopy(query)

        if not self.records:
            return []

        k = min(int(topk), len(self.records))
        select_records = getattr(self.multimodal_retrieval, "select_records", None)
        if callable(select_records):
            selected = select_records(
                query,
                self.records,
                topk=k,
                context="manager_write",
            )
            indices = getattr(
                self.multimodal_retrieval, "last_retrieval", {}
            ).get("indices", [])
            related = []
            for rank, (mid, selected_record) in enumerate(zip(indices, selected)):
                mid = int(mid)
                record = copy.deepcopy(selected_record)
                record["_record_index"] = mid
                record["_mid"] = mid
                record["_rank"] = rank
                related.append(json_safe(record))
            return related

        # Legacy path: preserve the original retriever call exactly.
        try:
            mids = self.multimodal_retrieval(query, topk=k)
        except TypeError:
            old_topk = getattr(self.multimodal_retrieval.config, "topk", None)
            try:
                self.multimodal_retrieval.config.topk = k
            except Exception:
                pass
            mids = self.multimodal_retrieval(query)
            try:
                if old_topk is not None:
                    self.multimodal_retrieval.config.topk = old_topk
            except Exception:
                pass
        except Exception:
            if self.retrieval_trace_context.get("strict"):
                raise
            return []

        mid_list = self._indices_to_list(mids)
        related = []
        for rank, mid in enumerate(mid_list):
            mid = int(mid)
            if mid < 0 or mid >= len(self.records):
                continue
            record = copy.deepcopy(self.records[mid])
            record["_record_index"] = mid
            record["_mid"] = mid
            record["_rank"] = rank
            related.append(json_safe(record))
        return related

    @staticmethod
    def _indices_to_list(indices: Any) -> List[int]:
        if indices is None:
            return []
        if hasattr(indices, "detach"):
            indices = indices.detach().cpu()
        if hasattr(indices, "tolist"):
            indices = indices.tolist()
        if isinstance(indices, (int, float)):
            return [int(indices)]
        if isinstance(indices, (list, tuple)):
            return [int(x) for x in indices]
        return [int(indices)]

    # ------------------------------------------------------------------
    # Rebuild
    # ------------------------------------------------------------------

    def _rebuild_storage_and_retrieval(self) -> None:
        for obj in (self.storage, self.multimodal_retrieval, self.base_store_op):
            if hasattr(obj, "reset"):
                try:
                    obj.reset()
                except Exception:
                    pass
        for record in self.records:
            clean = json_safe(_remove_runtime_keys(copy.deepcopy(record)))
            self.base_store_op(copy.deepcopy(clean))

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _write_log(self, log: Dict[str, Any]) -> None:
        if not self.log_path:
            return
        try:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(json_safe(log), ensure_ascii=False) + "\n")
        except Exception:
            pass
