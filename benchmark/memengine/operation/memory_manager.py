#!/usr/bin/env python3
"""
memory_manager.py — canonical Memory-Manager schema, prompt, parser, executor.

THIS IS THE SINGLE SOURCE OF TRUTH for the memory-manager action format. It is
imported by BOTH:

    * inference  : memengine.operation.MemoryR1Store  (MemoryR1MMMemoryStore)
    * training   : train_memr1.memory_ops  (thin re-export shim) and the episode
                   env / rollout / expert-trajectory pipeline.

Both paths import from this module so that training and inference never drift.

MEMORY RECORD FORMAT (entity_memory_v1)
---------------------------------------
    {
      "text":     "natural-language memory content only",
      "metadata": { memory_type, topic, main_subject, participants, event_time{value,type},
                    date, timestamp, session_id, source_dialogue_ids,
                    source_image_ids, retrieval_keywords, temporal_status,
                    previous_state },
      "images":   [ { img_id, path, caption, description, role }, ... ],
      # temporary legacy mirror fields (so GME and VLM consumers keep working):
      "image":       primary_image_for_legacy(record),
      "timestamp":   <metadata.timestamp or observation ts>,
      "dialogue_id": <metadata.source_dialogue_ids[0] or obs id>,
    }

MANAGER OUTPUT FORMAT (batch)
-----------------------------
    { "actions": [
        { "operation": "ADD|UPDATE|DELETE|NOOP",
          "target_memory_indices": [...],
          "memory": { "text":..., "metadata":..., "images":[...] } | null },
        ...
    ] }

* ADD     -> append a new record built from `memory`.
* UPDATE  -> FULL REPLACEMENT of the single target record with `memory`
             (no destructive multi-record merge, no image_policy collapse).
* DELETE  -> remove the target record(s).
* NOOP    -> nothing. An empty {"actions": []} is a VALID whole-segment no-op.

A malformed / unparseable completion is treated as INVALID and the executor
falls back to ADD-ing the observation(s) (inference parity: MemoryR1Store's
fallback_operation default is ADD); validity stays False for the trainer's gate.
"""

from __future__ import annotations

import copy
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


# =============================================================================
# 0. Constants
# =============================================================================

VALID_OPERATIONS = {"ADD", "UPDATE", "DELETE", "NOOP"}
SCHEMA_VERSION = "entity_memory_v1"

_VALID_DESCRIPTION_SOURCES = {"caption", "dialogue", "caption_and_dialogue", "not_stated"}
_VALID_IMAGE_ROLES = {"primary", "supporting", "previous", "corrected"}
_VALID_MEMORY_TYPES = {
    "entity_overview", "entity_episode", "fact", "event", "preference", "plan",
    "decision", "instruction", "correction", "state_transition",
    "visual_observation", "relationship", "task", "other",
}
_VALID_EVENT_TIME_TYPES = {"explicit", "inferred", "relative", "not_stated"}
_VALID_TEMPORAL_STATUSES = {
    "current", "historical", "updated", "corrected", "planned", "uncertain",
    "not_applicable",
}
_MEMORY_FIELDS = {"text", "metadata", "images"}
_METADATA_FIELDS = {
    "memory_type", "topic", "main_subject", "participants", "event_time", "date",
    "timestamp", "session_id", "source_dialogue_ids", "source_image_ids",
    "retrieval_keywords", "temporal_status", "previous_state",
}
_IMAGE_FIELDS = {
    "img_id", "path", "dialogue_id", "date", "timestamp", "caption",
    "description", "role",
}


def _strict_object_schema(properties: Dict[str, Any]) -> Dict[str, Any]:
    """JSON-Schema object accepted by OpenAI strict Structured Outputs."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_EVENT_TIME_JSON_SCHEMA = _strict_object_schema({
    "value": {"type": "string"},
    "type": {"type": "string", "enum": sorted(_VALID_EVENT_TIME_TYPES)},
})
_IMAGE_JSON_SCHEMA = _strict_object_schema({
    "img_id": {"type": "string"},
    "path": {"type": "string"},
    "dialogue_id": {"type": "string"},
    "date": {"type": "string"},
    "timestamp": {"type": "string"},
    "caption": {"type": "string"},
    "description": {"type": "string"},
    "role": {"type": "string", "enum": sorted(_VALID_IMAGE_ROLES)},
})
_METADATA_JSON_SCHEMA = _strict_object_schema({
    "memory_type": {"type": "string", "enum": sorted(_VALID_MEMORY_TYPES)},
    "topic": {"type": "string"},
    "main_subject": {"type": "string"},
    "participants": {"type": "array", "items": {"type": "string"}},
    "event_time": _EVENT_TIME_JSON_SCHEMA,
    "date": {"type": "string"},
    "timestamp": {"type": "string"},
    "session_id": {"type": "string"},
    "source_dialogue_ids": {"type": "array", "items": {"type": "string"}},
    "source_image_ids": {"type": "array", "items": {"type": "string"}},
    "retrieval_keywords": {"type": "array", "items": {"type": "string"}},
    "temporal_status": {"type": "string", "enum": sorted(_VALID_TEMPORAL_STATUSES)},
    "previous_state": {"type": "string"},
})
MEMORY_RECORD_JSON_SCHEMA = _strict_object_schema({
    "text": {"type": "string"},
    "metadata": _METADATA_JSON_SCHEMA,
    "images": {"type": "array", "items": _IMAGE_JSON_SCHEMA},
})
_TARGET_INDEX_JSON_SCHEMA = {"type": "integer", "minimum": 0}
_MANAGER_ACTION_JSON_SCHEMA = {
    "anyOf": [
        _strict_object_schema({
            "operation": {"type": "string", "enum": ["ADD"]},
            "target_memory_indices": {
                "type": "array",
                "items": _TARGET_INDEX_JSON_SCHEMA,
                "maxItems": 0,
            },
            "memory": MEMORY_RECORD_JSON_SCHEMA,
        }),
        _strict_object_schema({
            "operation": {"type": "string", "enum": ["UPDATE"]},
            "target_memory_indices": {
                "type": "array",
                "items": _TARGET_INDEX_JSON_SCHEMA,
                "minItems": 1,
                "maxItems": 1,
            },
            "memory": MEMORY_RECORD_JSON_SCHEMA,
        }),
        _strict_object_schema({
            "operation": {"type": "string", "enum": ["DELETE"]},
            "target_memory_indices": {
                "type": "array",
                "items": _TARGET_INDEX_JSON_SCHEMA,
                "minItems": 1,
            },
            "memory": {"type": "null"},
        }),
        _strict_object_schema({
            "operation": {"type": "string", "enum": ["NOOP"]},
            "target_memory_indices": {
                "type": "array",
                "items": _TARGET_INDEX_JSON_SCHEMA,
                "maxItems": 0,
            },
            "memory": {"type": "null"},
        }),
    ]
}
MANAGER_BATCH_JSON_SCHEMA = _strict_object_schema({
    "actions": {"type": "array", "items": _MANAGER_ACTION_JSON_SCHEMA},
})

# The manager system prompt is stored verbatim alongside this module so a
# ~500-line prompt is never hand-copied. Override the file with
# MEMORY_R1_MANAGER_PROMPT_PATH, or pick a named version with
# MEMORY_R1_MANAGER_PROMPT_VERSION:
#   original           manager_system_prompt.txt — the text-only prompt used by the paper
#                      (default; unset == original)
#   pixel_instruction  manager_system_prompt_pixel_instruction.txt — the manager SEES the pixels
#                      of each new image ("pixels:" line), writes one grounded image memory, and
#                      emits image objects as {img_id, role} only.
# An explicit MEMORY_R1_MANAGER_PROMPT_PATH still wins over the version name.
MANAGER_PROMPT_VERSIONS = {
    "original": "manager_system_prompt.txt",
    "pixel_instruction": "manager_system_prompt_pixel_instruction.txt",
}
MANAGER_PROMPT_VERSION = os.environ.get("MEMORY_R1_MANAGER_PROMPT_VERSION", "").strip() or "original"
if MANAGER_PROMPT_VERSION not in MANAGER_PROMPT_VERSIONS:
    raise ValueError(
        f"MEMORY_R1_MANAGER_PROMPT_VERSION={MANAGER_PROMPT_VERSION!r}; choose one of "
        f"{sorted(MANAGER_PROMPT_VERSIONS)}")
_PROMPT_PATH = os.environ.get("MEMORY_R1_MANAGER_PROMPT_PATH", "").strip()
if _PROMPT_PATH:
    MANAGER_PROMPT_VERSION = "custom_path"
else:
    _PROMPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                MANAGER_PROMPT_VERSIONS[MANAGER_PROMPT_VERSION])
# True when the selected prompt tells the manager to look at pixels. A component that cannot
# feed pixels to the manager must refuse to run with it (see require_pixel_capable()).
MANAGER_PROMPT_EXPECTS_PIXELS = MANAGER_PROMPT_VERSION == "pixel_instruction"
try:
    with open(_PROMPT_PATH, "r", encoding="utf-8") as _pf:
        MANAGER_SYSTEM_PROMPT = _pf.read().strip()
except FileNotFoundError:  # pragma: no cover - defensive
    if MANAGER_PROMPT_VERSION == "pixel_instruction":
        raise                                  # a named version must never fall back silently
    MANAGER_SYSTEM_PROMPT = "You are a memory manager. Return JSON only."


def require_pixel_capable(component: str, feeds_pixels: bool) -> None:
    """
    Fail loudly instead of running the pixel prompt without pixels. With the pixel_instruction
    prompt a text-only component would (a) tell the manager to inspect pixels it never receives
    and (b) store the id-only image objects WITHOUT a file path, so images silently vanish from
    retrieval and answering.
    """
    if MANAGER_PROMPT_EXPECTS_PIXELS and not feeds_pixels:
        raise NotImplementedError(
            f"{component}: MEMORY_R1_MANAGER_PROMPT_VERSION=pixel_instruction was selected, but this "
            "component still feeds the manager text only (no `pixels:` line, no image tensors, no "
            "img_id -> path/caption fill for id-only image objects). Use the original prompt here "
            "until pixel input is implemented for this component.")


# =============================================================================
# 1. Generic helpers (shared; re-exported by memory_ops)
# =============================================================================

def json_safe(obj: Any) -> Any:
    """Convert objects into JSON-safe values (tensors/np scalars -> lists/nums)."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:
            pass
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def truncate_text(text: Any, max_chars: int = 4000) -> str:
    text = str(text or "").strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[: max_chars - 20] + "...[truncated]"


def clean_text(text: Any) -> str:
    """Light normalization preserving meaningful line breaks (user:/assistant:)."""
    text = str(text or "")
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t\r\f\v]+", " ", line).strip()
        if line:
            lines.append(line)
    if lines:
        return "\n".join(lines)
    return re.sub(r"\s+", " ", text).strip()


def parse_int_list(value: Any) -> List[int]:
    if value is None:
        return []
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        out: List[int] = []
        for item in value:
            out.extend(parse_int_list(item))
        return out
    return [int(x) for x in re.findall(r"-?\d+", str(value))]


def unique_preserve_order(items: Sequence[int]) -> List[int]:
    seen, out = set(), []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def unique_nonempty_strings(items: Sequence[Any]) -> List[str]:
    seen, out = set(), []
    for item in items:
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def copy_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return json_safe(copy.deepcopy(record))


# =============================================================================
# 2. Image schema helpers
# =============================================================================

def infer_image_description(caption: str, dialogue_text: str = "") -> Tuple[str, str]:
    """Caption/dialogue-only image description (never pixel-grounded)."""
    caption = (caption or "").strip()
    if caption:
        return caption, "caption"
    return "not_stated", "not_stated"


def normalize_images(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Canonical images list from either a new `images` list or a legacy single
    `image` dict. Returns [] when there is no image evidence.

    Every returned item is GUARANTEED to be a dict: sampled manager outputs
    sometimes write a bare id/path string where an image object belongs, and
    downstream consumers (legacy mirror, prompt rendering, phantom checks,
    encoders) all call .get() on items — GRPO run 11845283 died on 'str'.get.
    Bare strings are coerced to an img_id-only dict (preserving the reference
    for the phantom-image penalty to judge); other non-dict items are dropped.
    """
    if isinstance(record, dict) and isinstance(record.get("images"), list):
        images: List[Dict[str, Any]] = []
        for item in record["images"]:
            if isinstance(item, dict):
                images.append(item)
            elif isinstance(item, str) and item.strip():
                images.append({"img_id": item.strip(), "path": "", "caption": ""})
        return images

    image = record.get("image") if isinstance(record, dict) else None
    if isinstance(image, dict) and any(image.get(k) for k in ("path", "caption", "img_id")):
        caption = image.get("caption", "") or ""
        desc, desc_src = infer_image_description(caption)
        return [
            {
                "img_id": image.get("img_id", ""),
                "path": image.get("path", ""),
                "caption": caption,
                "description": image.get("description") or desc,
                "description_source": image.get("description_source") or desc_src,
                "source_dialogue_id": record.get("dialogue_id", ""),
                "source_turn_index": record.get("turn_index", "not_stated"),
                "source_observation_index": record.get("observation_index", "not_stated"),
                "timestamp": record.get("timestamp", ""),
                "image_index_in_observation": 0,
                "role": image.get("role", "primary"),
            }
        ]
    return []


def primary_image_for_legacy(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    One legacy {path, caption, img_id} dict for code that still reads
    record["image"] (GME/CLIP encoder, MMMemory answer path). Prefers role order
    primary > supporting > previous > corrected, then first image.
    """
    images = normalize_images(record)
    if not images:
        return None
    for preferred in ("primary", "supporting", "previous", "corrected"):
        for img in images:
            if img.get("role") == preferred and (img.get("path") or img.get("img_id") or img.get("caption")):
                return {"path": img.get("path", ""), "caption": img.get("caption", ""),
                        "img_id": img.get("img_id", "")}
    img = images[0]
    return {"path": img.get("path", ""), "caption": img.get("caption", ""),
            "img_id": img.get("img_id", "")}


def is_nonempty_image(image: Any) -> bool:
    if not isinstance(image, dict):
        return False
    return bool(image.get("path") or image.get("img_id") or image.get("caption"))


# =============================================================================
# 3. JSON extraction
# =============================================================================

def iter_json_objects(text: str) -> List[Dict[str, Any]]:
    """All balanced JSON objects found in text, in scan order."""
    text = str(text or "").strip()
    objects: List[Dict[str, Any]] = []

    text_clean = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    text_clean = re.sub(r"```$", "", text_clean).strip()
    try:
        obj = json.loads(text_clean)
        if isinstance(obj, dict):
            objects.append(obj)
    except Exception:
        pass

    for start in [m.start() for m in re.finditer(r"\{", text)]:
        depth = 0
        in_string = False
        escape = False
        for end in range(start, len(text)):
            ch = text[end]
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
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start: end + 1]
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            objects.append(obj)
                    except Exception:
                        break
    return objects


def _first_wrapped_batch(objects: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """First object with a top-level `actions` list."""
    for obj in objects:
        if isinstance(obj.get("actions"), list):
            return obj
    return None


_ACTION_KEYS = ("operation", "action", "op", "memory_operation")


def _first_single_action(objects: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """First object that looks like a bare single action."""
    for obj in objects:
        if any(k in obj for k in _ACTION_KEYS):
            return obj
    return None


def _all_action_like(objects: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every balanced object that looks like an action (not nested memory/metadata)."""
    return [obj for obj in objects if any(k in obj for k in _ACTION_KEYS)]


def _dedup_action_dicts(
    action_dicts: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Drop exact-duplicate actions, keyed on (operation, memory text, targets).
    Identical ADDs contribute nothing; identical UPDATE/DELETE are idempotent.
    Degenerate decoding loops emit the same action many times, so this is the
    salvage-side guard against duplicate-record bank pollution.
    """
    seen: set = set()
    unique: List[Dict[str, Any]] = []
    for obj in action_dicts:
        memory = obj.get("memory")
        text = clean_text(memory.get("text", "")) if isinstance(memory, dict) else ""
        key = (
            normalize_operation(
                obj.get("operation") or obj.get("action") or obj.get("op")
                or obj.get("memory_operation")
            ),
            text,
            tuple(sorted(parse_int_list(obj.get("target_memory_indices")))),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(obj)
    return unique, len(action_dicts) - len(unique)


def has_complete_actions_json(text: str) -> bool:
    """
    True iff a balanced top-level {"actions": [...]} object is present. Used by
    the session-mode stop-after-JSON criterion (a bare inner action object must
    NOT prematurely stop a long multi-action batch).
    """
    return _first_wrapped_batch(iter_json_objects(text)) is not None


# =============================================================================
# 4. Action dataclasses + parser
# =============================================================================

@dataclass
class ManagerAction:
    """One ADD/UPDATE/DELETE/NOOP action in the entity-memory schema."""
    operation: str = "NOOP"
    target_memory_indices: List[int] = field(default_factory=list)
    memory: Optional[Dict[str, Any]] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    valid: bool = True
    parse_error: Optional[str] = None
    # Set on the representative action returned by parse_manager_action() so that
    # apply_manager_action() can recover the FULL batch from a single-action API.
    batch: Optional["ManagerActionBatch"] = None

    @property
    def text(self) -> str:
        if isinstance(self.memory, dict):
            return clean_text(self.memory.get("text", ""))
        return ""

    @property
    def metadata(self) -> Dict[str, Any]:
        if isinstance(self.memory, dict) and isinstance(self.memory.get("metadata"), dict):
            return self.memory["metadata"]
        return {}

    @property
    def images(self) -> List[Dict[str, Any]]:
        if isinstance(self.memory, dict) and isinstance(self.memory.get("images"), list):
            return self.memory["images"]
        return []


@dataclass
class ManagerActionBatch:
    """A parsed batch of manager actions."""
    actions: List[ManagerAction] = field(default_factory=list)
    valid: bool = True
    parse_error: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    is_wrapped: bool = False  # came from a top-level {"actions": [...]} object
    # Output opened {"actions": [ but never closed it (generation hit the token
    # cap); actions were salvaged from the balanced prefix. Reward code must be
    # able to penalize this, so it is a first-class flag, not a parse_error.
    truncated: bool = False
    duplicates_dropped: int = 0


def normalize_operation(op: Any) -> str:
    op = str(op or "").strip().upper()
    aliases = {
        "NONE": "NOOP", "NO_OP": "NOOP", "NO-OP": "NOOP",
        "DO_NOTHING": "NOOP", "DO NOTHING": "NOOP",
        "INSERT": "ADD", "CREATE": "ADD",
        "MERGE": "UPDATE", "MODIFY": "UPDATE",
        "REMOVE": "DELETE",
    }
    return aliases.get(op, op)


def _coerce_memory(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Extract the `memory` object. Accepts the new nested `memory` field and, for
    temporary backward compatibility, the old updated_memory/new_memory fields.
    """
    memory = obj.get("memory", None)
    if isinstance(memory, str):
        return {"text": memory, "metadata": {}, "images": []}
    if isinstance(memory, dict):
        return memory
    # Legacy single-action fallback (old schema): updated_memory / new_memory.
    legacy_new = obj.get("new_memory") if isinstance(obj.get("new_memory"), dict) else {}
    legacy_text = obj.get("updated_memory") or obj.get("updated_text") or legacy_new.get("text", "")
    if legacy_text:
        return {"text": legacy_text, "metadata": {}, "images": []}
    return None


def _parse_one_action(obj: Dict[str, Any]) -> ManagerAction:
    raw_op = obj.get("operation") or obj.get("action") or obj.get("op") or obj.get("memory_operation")
    operation = normalize_operation(raw_op)

    raw_targets = (
        obj.get("target_memory_indices")
        if "target_memory_indices" in obj
        else obj.get("target_indices")
        if "target_indices" in obj
        else obj.get("target_mids")
        if "target_mids" in obj
        else obj.get("target_ids")
        if "target_ids" in obj
        else obj.get("target")
    )
    targets = unique_preserve_order(parse_int_list(raw_targets))

    memory = _coerce_memory(obj)

    valid = True
    err: Optional[str] = None

    if raw_op is None:
        valid, err, operation = False, "missing operation field", "NOOP"
    elif operation not in VALID_OPERATIONS:
        valid, err, operation = False, f"invalid operation: {raw_op}", "NOOP"

    if operation in {"ADD", "UPDATE"}:
        if not (isinstance(memory, dict) and clean_text(memory.get("text", ""))):
            valid = False
            err = (err + "; " if err else "") + f"{operation} requires memory.text"
    if operation in {"UPDATE", "DELETE"} and not targets:
        valid = False
        err = (err + "; " if err else "") + f"{operation} requires target_memory_indices"

    if operation in {"DELETE", "NOOP"}:
        memory = None  # schema: memory must be null for DELETE/NOOP

    return ManagerAction(
        operation=operation,
        target_memory_indices=targets,
        memory=memory,
        raw=obj,
        valid=valid,
        parse_error=err,
    )


def parse_manager_batch(text: Any) -> ManagerActionBatch:
    """
    Parse a manager completion into a ManagerActionBatch.

    Accepts:
      * NEW: {"actions": [ {operation, target_memory_indices, memory}, ... ]}
      * legacy single-action object {"operation": ..., ...} (wrapped to 1 action).

    An empty {"actions": []} is VALID (whole-segment NOOP). A completion with no
    parseable action JSON is INVALID.
    """
    text_str = str(text or "")
    objects = iter_json_objects(text_str)

    wrapped = _first_wrapped_batch(objects)
    if wrapped is not None:
        action_dicts = [a for a in wrapped["actions"] if isinstance(a, dict)]
        action_dicts, dropped = _dedup_action_dicts(action_dicts)
        actions = [_parse_one_action(a) for a in action_dicts]
        valid = all(a.valid for a in actions)  # empty list -> valid (True)
        err = None if valid else "; ".join(
            a.parse_error for a in actions if a.parse_error
        )
        return ManagerActionBatch(actions=actions, valid=valid, parse_error=err,
                                  raw=wrapped, is_wrapped=True,
                                  duplicates_dropped=dropped)

    # A {"actions": [ that opened but never balanced = the completion was cut
    # off (token cap). Salvage EVERY complete action in the prefix instead of
    # letting the legacy single-action path keep only the first one.
    if re.search(r'"actions"\s*:\s*\[', text_str):
        salvaged, dropped = _dedup_action_dicts(_all_action_like(objects))
        if salvaged:
            actions = [_parse_one_action(a) for a in salvaged]
            valid = all(a.valid for a in actions)
            err = None if valid else "; ".join(
                a.parse_error for a in actions if a.parse_error
            )
            return ManagerActionBatch(actions=actions, valid=valid,
                                      parse_error=err,
                                      raw={"actions": salvaged},
                                      is_wrapped=True, truncated=True,
                                      duplicates_dropped=dropped)

    single = _first_single_action(objects)
    if single is not None:
        action = _parse_one_action(single)
        return ManagerActionBatch(actions=[action], valid=action.valid,
                                  parse_error=action.parse_error, raw=single,
                                  is_wrapped=False)

    return ManagerActionBatch(actions=[], valid=False,
                              parse_error="No valid manager JSON found.",
                              raw={}, is_wrapped=False)


def validate_manager_batch(
    batch: ManagerActionBatch,
    related_memory_count: Optional[int] = None,
    strict_schema: bool = False,
) -> List[str]:
    """
    Validate action semantics in addition to JSON parsing.

    ``strict_schema`` is intended for expert/SFT targets. It rejects aliases,
    missing metadata, and extra fields that the permissive inference parser
    intentionally continues to accept for backward compatibility.
    """
    errors: List[str] = []
    raw = batch.raw if isinstance(batch.raw, dict) else {}

    if strict_schema:
        if set(raw) != {"actions"}:
            errors.append(
                "top-level object must contain exactly one field: actions"
            )
        raw_actions = raw.get("actions")
        if not isinstance(raw_actions, list):
            errors.append("actions must be a list")
            raw_actions = []
        elif len(raw_actions) != len(batch.actions):
            errors.append("every actions item must be an object")
    else:
        raw_actions = raw.get("actions") if isinstance(raw.get("actions"), list) else []

    if not batch.valid and batch.parse_error:
        errors.append(batch.parse_error)

    claimed_targets: Dict[int, int] = {}
    for index, action in enumerate(batch.actions):
        prefix = f"actions[{index}]"
        raw_action = (
            raw_actions[index]
            if index < len(raw_actions) and isinstance(raw_actions[index], dict)
            else action.raw
        )
        if strict_schema and set(raw_action) != {
            "operation", "target_memory_indices", "memory"
        }:
            errors.append(
                f"{prefix} must contain exactly operation, "
                "target_memory_indices, and memory"
            )
        if strict_schema and raw_action.get("operation") not in VALID_OPERATIONS:
            errors.append(
                f"{prefix}.operation must be one of "
                f"{sorted(VALID_OPERATIONS)} with exact uppercase spelling"
            )

        raw_targets = raw_action.get("target_memory_indices")
        if strict_schema and (
            not isinstance(raw_targets, list)
            or any(not isinstance(value, int) or isinstance(value, bool)
                   for value in raw_targets)
        ):
            errors.append(f"{prefix}.target_memory_indices must be a list of integers")
        if (
            isinstance(raw_targets, list)
            and all(isinstance(value, int) and not isinstance(value, bool)
                    for value in raw_targets)
            and len(raw_targets) != len(set(raw_targets))
        ):
            errors.append(f"{prefix}.target_memory_indices contains duplicates")
        if any(target < 0 for target in action.target_memory_indices):
            errors.append(f"{prefix}.target_memory_indices contains a negative index")
        if related_memory_count is not None and any(
            target >= related_memory_count for target in action.target_memory_indices
        ):
            errors.append(
                f"{prefix}.target_memory_indices contains an index outside the "
                f"{related_memory_count} related memories shown"
            )

        if action.operation in {"ADD", "NOOP"} and action.target_memory_indices:
            errors.append(f"{prefix}: {action.operation} requires an empty target list")
        if action.operation in {"UPDATE", "DELETE"} and not action.target_memory_indices:
            errors.append(f"{prefix}: {action.operation} requires at least one target")
        if (
            strict_schema
            and action.operation == "UPDATE"
            and len(action.target_memory_indices) != 1
        ):
            errors.append(f"{prefix}: UPDATE requires exactly one target")
        if strict_schema and action.operation in {"UPDATE", "DELETE"}:
            for target in action.target_memory_indices:
                if target in claimed_targets:
                    errors.append(
                        f"{prefix}: target {target} is already claimed by "
                        f"actions[{claimed_targets[target]}]"
                    )
                else:
                    claimed_targets[target] = index

        raw_memory = raw_action.get("memory")
        if action.operation in {"ADD", "UPDATE"}:
            if not isinstance(raw_memory, dict):
                errors.append(f"{prefix}: {action.operation} requires a memory object")
            elif strict_schema:
                errors.extend(
                    f"{prefix}.memory: {error}"
                    for error in validate_memory_record(raw_memory, strict=True)
                )
        elif raw_memory is not None:
            errors.append(f"{prefix}: {action.operation} requires memory=null")

    return unique_preserve_order(errors)


def parse_manager_batch_strict(
    text: Any,
    related_memory_count: Optional[int] = None,
) -> ManagerActionBatch:
    """
    Parse a canonical expert/SFT target.

    Unlike ``parse_manager_batch``, this parser requires the entire completion
    to be exactly one ``{"actions": [...]}`` object and applies full metadata
    and operation validation. The permissive parser remains available for
    legacy inference outputs.
    """
    try:
        raw = json.loads(str(text or "").strip())
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return ManagerActionBatch(
            actions=[],
            valid=False,
            parse_error=f"completion is not exactly one JSON object: {exc}",
            raw={},
            is_wrapped=False,
        )
    if not isinstance(raw, dict):
        return ManagerActionBatch(
            actions=[],
            valid=False,
            parse_error="completion JSON must be an object",
            raw={},
            is_wrapped=False,
        )

    batch = parse_manager_batch(json.dumps(raw, ensure_ascii=False))
    batch.raw = raw
    errors = validate_manager_batch(
        batch,
        related_memory_count=related_memory_count,
        strict_schema=True,
    )
    batch.valid = not errors
    batch.parse_error = "; ".join(errors) if errors else None
    return batch


def parse_manager_action(text: Any) -> ManagerAction:
    """
    Backward-compatible SINGLE-action view of a manager completion.

    Returns a representative ManagerAction whose `.valid` reflects the WHOLE
    batch and whose `.batch` carries the full ManagerActionBatch (so
    apply_manager_action can apply every action). Existing call sites that only
    read `.valid` / `.operation` keep working; multi-action batches report
    operation == "BATCH".
    """
    batch = parse_manager_batch(text)
    if len(batch.actions) == 1:
        rep = ManagerAction(
            operation=batch.actions[0].operation,
            target_memory_indices=list(batch.actions[0].target_memory_indices),
            memory=batch.actions[0].memory,
            raw=batch.raw, valid=batch.valid, parse_error=batch.parse_error,
        )
    else:
        rep = ManagerAction(
            operation=("NOOP" if not batch.actions else "BATCH"),
            target_memory_indices=[],
            memory=None,
            raw=batch.raw, valid=batch.valid, parse_error=batch.parse_error,
        )
    rep.batch = batch
    return rep


# =============================================================================
# 5. Target-index resolution (related-memory local index -> global record index)
# =============================================================================

def record_dialogue_id(record: Dict[str, Any]) -> str:
    return str(record.get("dialogue_id", "") or "")


def get_candidate_global_index(candidate: Dict[str, Any],
                               records: Sequence[Dict[str, Any]]) -> Optional[int]:
    for key in ("record_index", "_record_index", "global_index", "_global_index",
                "_mid", "mid", "memory_id"):
        if candidate.get(key) is None:
            continue
        try:
            idx = int(candidate[key])
            if 0 <= idx < len(records):
                return idx
        except Exception:
            pass
    cand_id = record_dialogue_id(candidate)
    if cand_id:
        matches = [i for i, rec in enumerate(records) if record_dialogue_id(rec) == cand_id]
        if len(matches) == 1:
            return matches[0]
    return None


def resolve_target_record_indices(
    target_memory_indices: Sequence[int],
    records: Sequence[Dict[str, Any]],
    related_old_memories: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[int]:
    resolved: List[int] = []
    related_old_memories = list(related_old_memories or [])
    for target in parse_int_list(target_memory_indices):
        target = int(target)
        global_idx: Optional[int] = None
        if 0 <= target < len(related_old_memories):
            candidate = related_old_memories[target]
            if isinstance(candidate, dict):
                global_idx = get_candidate_global_index(candidate, records)
        if global_idx is None and 0 <= target < len(records):
            global_idx = target
        if global_idx is not None:
            resolved.append(global_idx)
    return unique_preserve_order(resolved)


# =============================================================================
# 6. Record construction (entity-memory schema)
# =============================================================================

def _legacy_mirror_fields(record: Dict[str, Any],
                          fallback_observation: Optional[Dict[str, Any]]) -> None:
    """Fill record['image'] / timestamp / dialogue_id for legacy consumers."""
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    record["image"] = primary_image_for_legacy(record)

    # timestamp = metadata.timestamp; dialogue_id = first source_dialogue_id
    # (slim schema; falls back to the observation's fields).
    ts = str(metadata.get("timestamp", "") or "")
    src_ids = metadata.get("source_dialogue_ids")
    did = ""
    if isinstance(src_ids, list) and src_ids:
        did = str(src_ids[0] or "")
    if fallback_observation:
        ts = ts or str(fallback_observation.get("timestamp", "") or "")
        did = did or str(fallback_observation.get("dialogue_id", "") or "")
    record["timestamp"] = ts
    record["dialogue_id"] = did

    # Expose all source dialogue ids so retrieval/clue crediting can see merged
    # provenance (used by retrieved_ids_from_memories / last_retrieved_ids).
    src_ids = metadata.get("source_dialogue_ids")
    if isinstance(src_ids, list) and src_ids:
        ids = unique_nonempty_strings(([did] if did else []) + src_ids)
        record["_merged_from_dialogue_ids"] = ids
        record["merged_dialogue_ids"] = ids


_IMAGE_FILL_KEYS = ("path", "caption", "description", "dialogue_id", "date", "timestamp")


def image_sources_by_id(observations: Sequence[Dict[str, Any]],
                        related_old_memories: Optional[Sequence[Dict[str, Any]]] = None
                        ) -> Dict[str, Dict[str, Any]]:
    """
    img_id -> canonical stored-format image fields, for every image the manager could cite in
    this decision: the incoming observation(s) (authoritative) and the related memories shown
    in the prompt. Used only in pixel_instruction mode, where the manager emits {img_id, role}.
    """
    sources: Dict[str, Dict[str, Any]] = {}
    for rec in related_old_memories or []:
        if isinstance(rec, dict):
            for im in normalize_images(rec):
                if im.get("img_id"):
                    sources[str(im["img_id"])] = {k: str(im.get(k, "") or "") for k in _IMAGE_FILL_KEYS}
    for obs in observations or []:
        if not isinstance(obs, dict):
            continue
        for im in normalize_images(obs):
            if not im.get("img_id"):
                continue
            ts = str(im.get("timestamp", "") or obs.get("timestamp", "") or "")
            sources[str(im["img_id"])] = {
                "path": str(im.get("path", "") or ""),
                "caption": str(im.get("caption", "") or ""),
                "description": str(im.get("description", "") or ""),
                "dialogue_id": str(im.get("dialogue_id", "") or im.get("source_dialogue_id", "")
                                   or obs.get("dialogue_id", "") or ""),
                "date": str(im.get("date", "") or ts[:10]),
                "timestamp": ts,
            }
    return sources


def fill_image_objects(images: Sequence[Dict[str, Any]],
                       sources: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Complete id-only image objects from their source by img_id. Source values always win for
    the fill keys, so the caption can never be altered and a path can never be fabricated; an
    unknown img_id is left as emitted (the phantom-image penalty and guard already handle it).
    """
    out: List[Dict[str, Any]] = []
    for im in images:
        src = sources.get(str(im.get("img_id", "") or ""))
        if src is None:
            out.append(im)
            continue
        merged = dict(im)
        merged.update({k: v for k, v in src.items() if v})
        merged.setdefault("role", "primary")
        out.append(merged)
    return out


def build_record_from_action(action: ManagerAction,
                             fallback_observation: Optional[Dict[str, Any]] = None,
                             max_text_chars: int = 4000,
                             image_sources: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Build a final {text, metadata, images, +legacy} record from an ADD/UPDATE."""
    memory = action.memory if isinstance(action.memory, dict) else {}

    text = clean_text(memory.get("text", ""))
    if not text and fallback_observation:
        text = clean_text(fallback_observation.get("text", ""))

    metadata = memory.get("metadata") if isinstance(memory.get("metadata"), dict) else {}
    # normalize_images sanitizes non-dict items, so stored records never carry
    # a bare-string image regardless of what the sampled JSON contained.
    images = normalize_images(memory)
    if image_sources:            # pixel_instruction mode only (None otherwise -> unchanged path)
        images = fill_image_objects(images, image_sources)
    if not images and fallback_observation:
        images = normalize_images(fallback_observation)

    record: Dict[str, Any] = {
        "text": truncate_text(text, max_chars=max_text_chars),
        "metadata": json_safe(metadata),
        "images": json_safe(images),
    }
    _legacy_mirror_fields(record, fallback_observation)
    return json_safe(record)


def build_record_from_observation(observation: Dict[str, Any],
                                  max_text_chars: int = 4000) -> Dict[str, Any]:
    """Minimal record straight from an observation (invalid-action fallback ADD)."""
    record: Dict[str, Any] = {
        "text": truncate_text(clean_text(observation.get("text", "")), max_chars=max_text_chars),
        "metadata": json_safe(observation.get("metadata", {}) or {}),
        "images": json_safe(normalize_images(observation)),
    }
    _legacy_mirror_fields(record, observation)
    return json_safe(record)


def validate_memory_record(record: Dict[str, Any], strict: bool = False) -> List[str]:
    """
    Structural validation of an entity-memory record.

    The default remains tolerant of legacy runtime mirror fields. ``strict`` is
    used for new expert/SFT targets and enforces the complete prompt contract.
    """
    errors: List[str] = []
    if not isinstance(record, dict):
        return ["record must be dict"]
    if strict and set(record) != _MEMORY_FIELDS:
        errors.append("record must contain exactly text, metadata, and images")
    if not clean_text(record.get("text", "")):
        errors.append("missing text")

    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        errors.append("metadata must be dict")
        metadata = {}

    images = record.get("images")
    if not isinstance(images, list):
        errors.append("images must be list")
        images = []

    required_metadata = (
        sorted(_METADATA_FIELDS)
        if strict
        else [
            "memory_type", "topic", "main_subject",
            "source_dialogue_ids", "source_image_ids", "retrieval_keywords",
        ]
    )
    for key in required_metadata:
        if key not in metadata:
            errors.append(f"missing metadata.{key}")

    if strict:
        if set(metadata) != _METADATA_FIELDS:
            errors.append("metadata fields do not exactly match the manager contract")
        memory_type = metadata.get("memory_type")
        if not isinstance(memory_type, str) or memory_type not in _VALID_MEMORY_TYPES:
            errors.append(f"invalid metadata.memory_type {memory_type!r}")
        if not clean_text(metadata.get("topic", "")):
            errors.append("metadata.topic must be non-empty")
        if not clean_text(metadata.get("main_subject", "")):
            errors.append("metadata.main_subject must be non-empty")
        for key in (
            "date", "timestamp", "session_id", "temporal_status", "previous_state"
        ):
            if key in metadata and not isinstance(metadata.get(key), str):
                errors.append(f"metadata.{key} must be a string")
        temporal_status = metadata.get("temporal_status")
        if (
            not isinstance(temporal_status, str)
            or temporal_status not in _VALID_TEMPORAL_STATUSES
        ):
            errors.append(
                f"invalid metadata.temporal_status {temporal_status!r}"
            )
        for key in (
            "participants", "source_dialogue_ids", "source_image_ids",
            "retrieval_keywords",
        ):
            value = metadata.get(key)
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                errors.append(f"metadata.{key} must be a list of strings")
        event_time = metadata.get("event_time")
        if not isinstance(event_time, dict):
            errors.append("metadata.event_time must be an object")
        else:
            if set(event_time) != {"value", "type"}:
                errors.append("metadata.event_time must contain exactly value and type")
            if not isinstance(event_time.get("value"), str):
                errors.append("metadata.event_time.value must be a string")
            event_time_type = event_time.get("type")
            if (
                not isinstance(event_time_type, str)
                or event_time_type not in _VALID_EVENT_TIME_TYPES
            ):
                errors.append(
                    f"invalid metadata.event_time.type {event_time_type!r}"
                )

    image_ids = [
        str(img.get("img_id", "")).strip()
        for img in images
        if isinstance(img, dict) and img.get("img_id")
    ]
    source_image_ids = [str(x).strip() for x in (metadata.get("source_image_ids") or [])]
    for img_id in image_ids:
        if img_id not in source_image_ids:
            errors.append(f"image {img_id} missing from metadata.source_image_ids")

    for img in images:
        if not isinstance(img, dict):
            errors.append("every images item must be an object")
            continue
        if strict:
            if set(img) != _IMAGE_FIELDS:
                errors.append("image fields do not exactly match the manager contract")
            for key in _IMAGE_FIELDS:
                if key in img and not isinstance(img.get(key), str):
                    errors.append(f"image.{key} must be a string")
        role = img.get("role")
        if (strict or role is not None) and role not in _VALID_IMAGE_ROLES:
            errors.append(f"invalid image role {role} for image {img.get('img_id', '')}")

    return unique_preserve_order(errors)


# =============================================================================
# 7. Batch executor
# =============================================================================

def _coerce_batch(action: Union[ManagerActionBatch, ManagerAction, dict, str, None]
                  ) -> ManagerActionBatch:
    if isinstance(action, ManagerActionBatch):
        return action
    if isinstance(action, ManagerAction):
        if action.batch is not None:
            return action.batch
        return ManagerActionBatch(actions=[action], valid=action.valid,
                                  parse_error=action.parse_error, raw=action.raw)
    if isinstance(action, dict):
        return parse_manager_batch(json.dumps(action, ensure_ascii=False))
    return parse_manager_batch(str(action or ""))


def apply_manager_action(
    records: Sequence[Dict[str, Any]],
    new_observation: Union[Dict[str, Any], Sequence[Dict[str, Any]]],
    action: Union[ManagerActionBatch, ManagerAction, dict, str],
    related_old_memories: Optional[Sequence[Dict[str, Any]]] = None,
    max_text_chars: int = 4000,
    inplace: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Apply a manager action BATCH to a memory-record list.

    `new_observation` may be a single observation (episode mode) or a list of
    observations (the whole session segment). It is used only for provenance and
    for the invalid-action ADD fallback; valid ADD/UPDATE build their record
    from the manager's own `memory` object.

    Index resolution: every UPDATE/DELETE target is resolved against the ORIGINAL
    records (so a batch's indices never shift mid-apply). Then: UPDATEs replace in
    place, DELETEs remove (descending), ADDs append.
    """
    batch = _coerce_batch(action)
    observations: List[Dict[str, Any]] = (
        list(new_observation) if isinstance(new_observation, (list, tuple))
        else [new_observation]
    )

    old_count = len(records)
    new_records = list(records) if inplace else [copy_record(r) for r in records]

    log: Dict[str, Any] = {
        "valid_action": bool(batch.valid),
        "parse_error": batch.parse_error,
        "truncated": bool(getattr(batch, "truncated", False)),
        "duplicates_dropped": int(getattr(batch, "duplicates_dropped", 0)),
        "old_count": old_count,
        "new_count": old_count,
        "delta": 0,
        "applied": False,
        "actions": [],
        "applied_operations": [],
    }

    # --- invalid / unparseable batch -> fallback ADD each observation ----------
    if not batch.valid:
        for obs in observations:
            new_records.append(build_record_from_observation(obs, max_text_chars))
        log["applied_operations"] = ["ADD"] * len(observations)
        log["applied_operation"] = "ADD"
        log["valid_action"] = False
        log["fallback_applied"] = "ADD"
        log["applied"] = True
        log["new_count"] = len(new_records)
        log["delta"] = len(new_records) - old_count
        return json_safe(new_records), log

    # --- valid batch (possibly empty == whole-segment NOOP) --------------------
    updates: Dict[int, Dict[str, Any]] = {}
    deletes: set = set()
    additions: List[Dict[str, Any]] = []
    fallback_obs = observations[0] if len(observations) == 1 else None
    # Image ids are the trusted join key in every prompt mode.  Even when the
    # original prompt asks the manager to echo a full image object, generated
    # paths/captions are not authoritative: a one-character path typo would
    # otherwise survive validation and silently become a blank encoder image.
    # Known ids are therefore canonicalized from the incoming observations or
    # displayed related memories in all modes.  Unknown ids remain untouched
    # so the existing phantom-image validation/reward can still detect them.
    img_src = image_sources_by_id(observations, related_old_memories)

    for act in batch.actions:
        sub: Dict[str, Any] = {
            "operation": act.operation,
            "target_memory_indices": list(act.target_memory_indices),
            "resolved_target_record_indices": [],
            "valid": act.valid,
        }
        op = act.operation

        if op == "NOOP":
            pass
        elif op == "ADD":
            additions.append(build_record_from_action(act, fallback_obs, max_text_chars, img_src))
        elif op in {"UPDATE", "DELETE"}:
            resolved = resolve_target_record_indices(
                act.target_memory_indices, records, related_old_memories
            )
            sub["resolved_target_record_indices"] = resolved
            if not resolved:
                # UPDATE with unresolvable target -> ADD fallback; DELETE -> skip.
                sub["valid"] = False
                if op == "UPDATE":
                    additions.append(build_record_from_action(act, fallback_obs, max_text_chars, img_src))
                    sub["fallback"] = "ADD"
                else:
                    sub["fallback"] = "SKIP"
            elif op == "UPDATE":
                updates[resolved[0]] = build_record_from_action(act, fallback_obs, max_text_chars, img_src)
            else:  # DELETE
                deletes.update(resolved)

        log["actions"].append(sub)
        log["applied_operations"].append(op)

    # apply: UPDATE in place (no shift), DELETE descending, ADD append.
    for idx, rec in updates.items():
        if idx in deletes:
            continue
        if 0 <= idx < len(new_records):
            new_records[idx] = rec
    for idx in sorted(deletes, reverse=True):
        if 0 <= idx < len(new_records):
            del new_records[idx]
    new_records.extend(additions)

    ops = log["applied_operations"]
    log["applied_operation"] = ops[0] if len(ops) == 1 else ("NOOP" if not ops else "BATCH")
    log["valid_action"] = bool(batch.valid) and all(s.get("valid", True) for s in log["actions"])
    log["applied"] = True
    log["new_count"] = len(new_records)
    log["delta"] = len(new_records) - old_count
    return json_safe(new_records), log


# =============================================================================
# 8. Prompt construction
# =============================================================================

def _fmt_kv(label: str, value: Any) -> str:
    return f"{label}: {value}"


def format_image_block(img: Dict[str, Any], indent: str = "  ") -> List[str]:
    # Captions/descriptions are rendered CAPPED: every dataset caption fits
    # (measured max 440 chars), but manager-written records can carry runaway
    # captions that inflated a related-memory block past the 16k prompt budget
    # (GRPO run 11796682 died at 18.7k tokens). Record text is already capped
    # by max_text_chars; these two fields were the uncapped leak.
    lines = [f"{indent}img_id: {img.get('img_id', '')}"]
    if img.get("path"):
        lines.append(f"{indent}path: {img.get('path')}")
    caption = img.get("caption", "") or "not_stated"
    lines.append(f"{indent}caption: {truncate_text(caption, 500)}")
    if img.get("description"):
        lines.append(f"{indent}description: {truncate_text(img.get('description'), 500)}")
    if img.get("description_source"):
        lines.append(f"{indent}description_source: {img.get('description_source')}")
    for k in ("source_dialogue_id", "source_turn_index", "source_observation_index",
              "timestamp", "role"):
        if img.get(k) not in (None, ""):
            lines.append(f"{indent}{k}: {img.get(k)}")
    return lines


def _compact_metadata_for_prompt(metadata: Dict[str, Any]) -> List[str]:
    """A compact, retrieval-relevant view of a stored memory's metadata."""
    if not isinstance(metadata, dict) or not metadata:
        return []
    keys = ["memory_type", "topic", "main_subject", "participants",
            "temporal_status", "source_dialogue_ids", "source_image_ids",
            "image_summary"]
    lines = ["metadata:"]
    any_field = False
    for k in keys:
        v = metadata.get(k)
        if v in (None, "", [], {}):
            continue
        lines.append(f"  {k}: {v}")
        any_field = True
    return lines if any_field else []


def format_observation_block(observation: Dict[str, Any], index: Optional[int] = None,
                             max_text_chars: int = 700) -> str:
    """Render one incoming observation (new evidence) for the manager prompt."""
    meta = observation.get("metadata") if isinstance(observation.get("metadata"), dict) else {}
    header = f"Observation {index}" if index is not None else "Observation"
    lines = [header, "metadata:"]
    for label, key in (("session_id", "session_id"), ("episode_id", "episode_id"),
                       ("observation_index", "observation_index"),
                       ("dialogue_id", "dialogue_id"), ("turn_index", "turn_index"),
                       ("timestamp", "timestamp")):
        val = meta.get(key, observation.get(key, ""))
        if val not in (None, ""):
            lines.append(f"  {label}: {val}")
    lines.append("text:")
    lines.append(f"  {truncate_text(observation.get('text', ''), max_text_chars)}")

    images = normalize_images(observation)
    if images:
        lines.append("images:")
        for j, img in enumerate(images):
            lines.append(f"  Image {index if index is not None else 0}.{j}:")
            lines.extend(format_image_block(img, indent="    "))
    return "\n".join(lines)


def record_memory_type(record: Dict[str, Any]) -> str:
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        return str(metadata.get("memory_type", "") or "").strip()
    return ""


def pin_entity_overviews(
    related: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
    cap: int = 12,
) -> List[Dict[str, Any]]:
    """
    Append the bank's entity_overview records to a similarity-retrieved related
    list so overviews are ALWAYS visible and UPDATE-targetable in the manager
    prompt (top-k alone routinely misses them, which structurally blocks the
    cross-session "living overview" UPDATE). Most recent overviews first, up to
    `cap` pinned additions; records already in `related` are not duplicated.

    Call this ABOVE the raw similarity retrieval (never inside it): the training
    environment's EpisodeBank.related must stay index-by-index identical to the
    real retrieval class, so the raw functions must stay untouched.
    """
    pinned = [copy_record(r) for r in related]
    seen = set()
    for rec in pinned:
        idx = rec.get("_record_index", rec.get("_mid"))
        if idx is not None:
            seen.add(int(idx))

    next_rank = len(pinned)
    added = 0
    for idx in range(len(records) - 1, -1, -1):
        if added >= max(0, int(cap)):
            break
        if idx in seen:
            continue
        if record_memory_type(records[idx]) != "entity_overview":
            continue
        rec = copy_record(records[idx])
        rec["_record_index"] = idx
        rec["_mid"] = idx
        rec["_rank"] = next_rank
        rec["_pinned_overview"] = True
        pinned.append(json_safe(rec))
        seen.add(idx)
        next_rank += 1
        added += 1
    return pinned


def known_entities_block(related_old_memories: Sequence[Dict[str, Any]]) -> str:
    """
    Render the "Known entities" registry block from the related list shown to
    the manager: one line per entity_overview with its exact main_subject and
    its prompt index (so UPDATE can target it). Returns "" when there are none.
    """
    lines: List[str] = []
    for i, rec in enumerate(related_old_memories or []):
        if not isinstance(rec, dict):
            continue
        if record_memory_type(rec) != "entity_overview":
            continue
        metadata = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
        subject = clean_text(metadata.get("main_subject", "")) or "not_stated"
        ts = clean_text(metadata.get("timestamp", ""))
        suffix = f" (last updated {ts})" if ts else ""
        lines.append(f'- "{subject}" -> existing overview at index [{i}]{suffix}')
    if not lines:
        return ""
    return "Known entities (entities that already have an entity_overview memory):\n" + "\n".join(lines)


def format_memory_block(record: Dict[str, Any], index: int,
                        max_text_chars: int = 700) -> str:
    """Render one existing memory record (context) for the manager prompt."""
    lines = [f"[{index}]", "text: " + truncate_text(record.get("text", ""), max_text_chars)]
    lines.extend(_compact_metadata_for_prompt(
        record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    ))
    images = normalize_images(record)
    if images:
        lines.append("images:")
        for j, img in enumerate(images):
            lines.append(f"  Image {index}.{j}:")
            lines.extend(format_image_block(img, indent="    "))
    else:
        lines.append("images: []")
    return "\n".join(lines)


# Opt-in manager-only decision aid proposed by the Qwen Round-2 search.  This
# must stay separate from stored records and the final answer/retrieval path.
_RECONCILIATION_PACKET_ENV = "MEMORY_R1_RECONCILIATION_PACKET"
_RECONCILIATION_PACKET_MODE = "related_v1"
_RECONCILIATION_PACKET_RECORD_CAP = 5
_RECONCILIATION_PACKET_PER_RECORD_BYTES = 1100
_RECONCILIATION_PACKET_TOTAL_BYTES = 4600

_RECONCILIATION_PACKET_INSTRUCTION = """Write-time reconciliation aid (read-only):
The packet below is a bounded view of retrieved existing memories. Its
prompt_index values are the exact indices in Existing memories. Use it only to
check whether the new session explicitly corrects, directly completes, or
changes the same specific fact or mutable current-state slot.
- UPDATE only when exactly one candidate is the same exact memory thread and
  the incoming evidence explicitly warrants replacement under the normal rules.
- Same entity, broad topic, similarity, or a later date is not enough. If
  multiple candidates are plausible or the relationship is ambiguous, do not
  UPDATE on the packet's basis; follow the ordinary ADD/NOOP rules.
- The packet is context, not new evidence. Never copy its labels into stored
  text or invent facts, relations, images, or provenance from it."""


def reconciliation_packet_mode() -> Optional[str]:
    """Return the opt-in packet mode; reject misspelled non-empty modes."""
    raw = os.environ.get(_RECONCILIATION_PACKET_ENV, "").strip()
    if raw.casefold() in {"", "0", "false", "off", "none"}:
        return None
    if raw != _RECONCILIATION_PACKET_MODE:
        raise ValueError(
            f"{_RECONCILIATION_PACKET_ENV}={raw!r}; expected "
            f"{_RECONCILIATION_PACKET_MODE!r} or an off value"
        )
    return raw


def _bounded_utf8(value: Any, max_bytes: int) -> str:
    """NFKC/whitespace-normalize one prompt-only value under a UTF-8 cap."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = "".join(" " if unicodedata.category(ch).startswith("C") else ch for ch in text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text or text.casefold() in {"none", "null", "not_stated"}:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = "…"
    keep = max(0, max_bytes - len(suffix.encode("utf-8")))
    clipped = encoded[:keep].decode("utf-8", errors="ignore").rstrip()
    return clipped + suffix if clipped else ""


def _bounded_string_list(value: Any, *, max_items: int, max_item_bytes: int) -> List[str]:
    if not isinstance(value, (list, tuple)):
        return []
    result: List[str] = []
    seen = set()
    for item in value:
        text = _bounded_utf8(item, max_item_bytes)
        key = text.casefold()
        if not text or key in seen:
            continue
        seen.add(key)
        result.append(text)
        if len(result) >= max_items:
            break
    return result


def _json_utf8_size(value: Any) -> int:
    return len(json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=False
    ).encode("utf-8"))


def _reconciliation_entry(record: Dict[str, Any], prompt_index: int) -> Dict[str, Any]:
    """Losslessly select existing fields without semantic inference."""
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    event_time = metadata.get("event_time") if isinstance(metadata.get("event_time"), dict) else {}
    source_provenance = {
        "dialogue_ids": _bounded_string_list(
            metadata.get("source_dialogue_ids"), max_items=8, max_item_bytes=64
        ),
        "image_ids": _bounded_string_list(
            metadata.get("source_image_ids"), max_items=8, max_item_bytes=64
        ),
    }
    candidates: List[Tuple[str, Any]] = [
        ("text", _bounded_utf8(record.get("text", ""), 320)),
        ("main_subject", _bounded_utf8(metadata.get("main_subject", ""), 96)),
        ("event_time", {
            "value": _bounded_utf8(event_time.get("value", ""), 96),
            "type": _bounded_utf8(event_time.get("type", ""), 24),
        }),
        ("temporal_status", _bounded_utf8(metadata.get("temporal_status", ""), 32)),
        ("participants", _bounded_string_list(
            metadata.get("participants"), max_items=6, max_item_bytes=48
        )),
        ("retrieval_keywords", _bounded_string_list(
            metadata.get("retrieval_keywords"), max_items=8, max_item_bytes=48
        )),
        ("source_provenance", source_provenance),
    ]
    entry: Dict[str, Any] = {"prompt_index": int(prompt_index)}
    for key, value in candidates:
        if isinstance(value, dict):
            value = {k: v for k, v in value.items() if v not in ("", [], {}, None)}
        if value in ("", [], {}, None):
            continue
        proposed = dict(entry)
        proposed[key] = value
        if _json_utf8_size(proposed) <= _RECONCILIATION_PACKET_PER_RECORD_BYTES:
            entry = proposed
    return entry


def _reconciliation_packet_payload(
    related_old_memories: Sequence[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    mode = reconciliation_packet_mode()
    telemetry: Dict[str, Any] = {
        "mode": mode or "off",
        "eligible_records": min(
            len(related_old_memories or []), _RECONCILIATION_PACKET_RECORD_CAP
        ),
        "rendered_records": 0,
        "packet_bytes": 0,
        "total_truncated": False,
    }
    if mode is None or not related_old_memories:
        return None, telemetry

    payload: Dict[str, Any] = {"candidates": []}
    for prompt_index, record in enumerate(
        list(related_old_memories)[:_RECONCILIATION_PACKET_RECORD_CAP]
    ):
        if not isinstance(record, dict):
            continue
        entry = _reconciliation_entry(record, prompt_index)
        proposed = {"candidates": [*payload["candidates"], entry]}
        if _json_utf8_size(proposed) > _RECONCILIATION_PACKET_TOTAL_BYTES:
            telemetry["total_truncated"] = True
            break
        payload = proposed

    telemetry["rendered_records"] = len(payload["candidates"])
    telemetry["packet_bytes"] = _json_utf8_size(payload)
    return payload, telemetry


def render_reconciliation_packet(
    related_old_memories: Sequence[Dict[str, Any]],
) -> str:
    payload, _ = _reconciliation_packet_payload(related_old_memories)
    if payload is None or not payload["candidates"]:
        return ""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def reconciliation_packet_telemetry(
    related_old_memories: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Observed prompt-only telemetry; never enters manager output or records."""
    _, telemetry = _reconciliation_packet_payload(related_old_memories)
    return telemetry


def build_manager_prompt(
    new_observation: Union[Dict[str, Any], Sequence[Dict[str, Any]]],
    related_old_memories: Sequence[Dict[str, Any]],
    max_text_chars: int = 700,
) -> str:
    """
    Build the manager prompt. `new_observation` may be a single observation
    (episode mode) or a list of observations = the whole session segment
    (session mode). The prompt is the SAME for inference, GRPO, and the expert.
    """
    observations: List[Dict[str, Any]] = (
        list(new_observation) if isinstance(new_observation, (list, tuple))
        else [new_observation]
    )

    if related_old_memories:
        mem_text = "\n\n".join(
            format_memory_block(m, i, max_text_chars)
            for i, m in enumerate(related_old_memories)
        )
    else:
        mem_text = "None"

    obs_text = "\n\n".join(
        format_observation_block(obs, i, max_text_chars)
        for i, obs in enumerate(observations)
    )

    entities_block = known_entities_block(related_old_memories or [])
    entities_text = f"{entities_block}\n\n" if entities_block else ""

    reconciliation_packet = render_reconciliation_packet(related_old_memories or [])
    reconciliation_text = (
        f"{_RECONCILIATION_PACKET_INSTRUCTION}\n"
        f"Reconciliation packet:\n{reconciliation_packet}\n\n"
        if reconciliation_packet else ""
    )

    return (
        f"{MANAGER_SYSTEM_PROMPT}\n\n"
        f"{reconciliation_text}"
        f"{entities_text}"
        f"Existing memories:\n{mem_text}\n\n"
        f"New incoming conversation:\n{obs_text}\n\n"
        f"Return JSON only."
    )
