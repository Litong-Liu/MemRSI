#!/usr/bin/env python3
"""Audited expert-response contract for manager SFT trajectory generation.

The expert returns actions plus a concise evidence certificate.  Only the
canonical ``{"actions": [...]}`` object becomes the student's SFT completion;
the certificate and scenario tags remain trajectory-side audit metadata.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from memory_ops import (
    MANAGER_BATCH_JSON_SCHEMA,
    iter_json_objects,
    json_safe,
    parse_manager_batch_strict,
)


GENERATION_FORMAT_VERSION = 4
TRAJECTORY_STORAGE_FORMAT = "audited_expert_v2"

SAMPLE_FAMILIES = (
    "natural",
    "decision_boundary",
    "stress",
    "recovery",
)

# Initial cold-start mixture. Recovery is deliberately absent until a first
# student exists and can supply realistic failure states.
INITIAL_SFT_MIXTURE_PERCENT = {
    "natural": 80,
    "decision_boundary": 15,
    "stress": 5,
}

SCENARIO_TAGS = (
    "routine",
    "new_fact",
    "duplicate",
    "state_transition",
    "correction",
    "deletion",
    "no_durable_information",
    "multi_action",
    "entity_resolution",
    "temporal_reasoning",
    "visual_evidence",
    "conflicting_evidence",
    "retrieval_distractors",
    "long_context",
    "incomplete_evidence",
    "prompt_injection",
    "other",
)


def _strict_object_schema(properties: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_REJECTED_OPERATION_SCHEMA = _strict_object_schema({
    "operation": {
        "type": "string",
        "enum": ["ADD", "UPDATE", "DELETE", "NOOP"],
    },
    "reason_code": {"type": "string"},
})

DECISION_CERTIFICATE_JSON_SCHEMA = _strict_object_schema({
    "evidence_observation_ids": {
        "type": "array",
        "items": {"type": "string"},
        "minItems": 1,
    },
    "evidence_memory_indices": {
        "type": "array",
        "items": {"type": "integer", "minimum": 0},
    },
    "decision_factors": {
        "type": "array",
        "items": {"type": "string"},
        "minItems": 1,
    },
    "rejected_operations": {
        "type": "array",
        "items": _REJECTED_OPERATION_SCHEMA,
    },
    "decision_summary": {"type": "string"},
    "confidence": {
        "type": "string",
        "enum": ["low", "medium", "high"],
    },
})

EXPERT_TRAJECTORY_JSON_SCHEMA = _strict_object_schema({
    "actions": copy.deepcopy(
        MANAGER_BATCH_JSON_SCHEMA["properties"]["actions"]
    ),
    "scenario_tags": {
        "type": "array",
        "items": {"type": "string", "enum": list(SCENARIO_TAGS)},
        "minItems": 1,
    },
    "decision_certificate": DECISION_CERTIFICATE_JSON_SCHEMA,
})


EXPERT_AUDIT_SYSTEM_MESSAGE = (
    "You are a Memory-R1 memory manager creating auditable expert data. "
    "Follow the complete manager policy in the user prompt. Return JSON only "
    "matching the supplied schema. The actions field is the deployable answer. "
    "The decision_certificate is a concise evidence audit, not chain-of-thought: "
    "cite observation IDs and related-memory indices, use short decision "
    "factors and reason codes, and do not reveal hidden reasoning."
)

EXPERT_AUDIT_USER_SUFFIX = """
EXPERT-DATA RESPONSE ENVELOPE
Return exactly these top-level fields:
{
  "actions": <the exact actions array required by the manager policy above>,
  "scenario_tags": [<one or more controlled tags>],
  "decision_certificate": {
    "evidence_observation_ids": [<dialogue_id values shown in observations>],
    "evidence_memory_indices": [<related-memory prompt indices used>],
    "decision_factors": [<short reason codes>],
    "rejected_operations": [
      {"operation": "ADD|UPDATE|DELETE|NOOP", "reason_code": "<short code>"}
    ],
    "decision_summary": "<one concise evidence-grounded sentence>",
    "confidence": "low|medium|high"
  }
}
Allowed scenario_tags: %s.
The certificate is an audit record, not a chain-of-thought. Do not add prose
outside the JSON object.
""".strip() % ", ".join(SCENARIO_TAGS)


@dataclass
class ExpertTrajectoryParse:
    valid: bool
    completion: Optional[str] = None
    scenario_tags: List[str] = field(default_factory=list)
    decision_certificate: Dict[str, Any] = field(default_factory=dict)
    parse_error: str = ""


def _unique(values: Sequence[Any]) -> bool:
    normalized = [
        json.dumps(value, sort_keys=True, ensure_ascii=False)
        if isinstance(value, (dict, list))
        else str(value)
        for value in values
    ]
    return len(normalized) == len(set(normalized))


def validate_decision_certificate(
    certificate: Any,
    allowed_observation_ids: Optional[Sequence[str]] = None,
    related_memory_count: Optional[int] = None,
) -> List[str]:
    """Return all certificate errors; an empty list means valid."""
    errors: List[str] = []
    required = set(DECISION_CERTIFICATE_JSON_SCHEMA["properties"])
    if not isinstance(certificate, dict):
        return ["decision_certificate must be an object"]
    actual = set(certificate)
    if actual != required:
        missing = sorted(required - actual)
        extra = sorted(actual - required)
        if missing:
            errors.append(f"decision_certificate missing fields: {missing}")
        if extra:
            errors.append(f"decision_certificate extra fields: {extra}")

    observation_ids = certificate.get("evidence_observation_ids")
    if not isinstance(observation_ids, list) or not observation_ids or not all(
        isinstance(value, str) and value.strip() for value in observation_ids
    ):
        errors.append("evidence_observation_ids must be non-empty strings")
        observation_ids = []
    elif not _unique(observation_ids):
        errors.append("evidence_observation_ids contains duplicates")
    if allowed_observation_ids is not None:
        allowed = {str(value) for value in allowed_observation_ids if str(value)}
        unknown = sorted(set(observation_ids) - allowed)
        if unknown:
            errors.append(f"unknown evidence_observation_ids: {unknown}")

    memory_indices = certificate.get("evidence_memory_indices")
    if not isinstance(memory_indices, list) or not all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for value in memory_indices
    ):
        errors.append("evidence_memory_indices must be non-negative integers")
        memory_indices = []
    elif not _unique(memory_indices):
        errors.append("evidence_memory_indices contains duplicates")
    if related_memory_count is not None:
        out_of_range = [
            value for value in memory_indices
            if value >= int(related_memory_count)
        ]
        if out_of_range:
            errors.append(
                f"evidence_memory_indices out of range for "
                f"{related_memory_count} related memories: {out_of_range}"
            )

    factors = certificate.get("decision_factors")
    if not isinstance(factors, list) or not factors or not all(
        isinstance(value, str) and value.strip() for value in factors
    ):
        errors.append("decision_factors must contain non-empty strings")
    elif not _unique(factors):
        errors.append("decision_factors contains duplicates")

    rejected = certificate.get("rejected_operations")
    rejected_fields = set(_REJECTED_OPERATION_SCHEMA["properties"])
    if not isinstance(rejected, list):
        errors.append("rejected_operations must be an array")
        rejected = []
    else:
        for index, item in enumerate(rejected):
            if not isinstance(item, dict) or set(item) != rejected_fields:
                errors.append(
                    f"rejected_operations[{index}] must contain exactly "
                    "operation and reason_code"
                )
                continue
            if item.get("operation") not in {"ADD", "UPDATE", "DELETE", "NOOP"}:
                errors.append(
                    f"rejected_operations[{index}].operation is invalid"
                )
            if not isinstance(item.get("reason_code"), str) or not item[
                "reason_code"
            ].strip():
                errors.append(
                    f"rejected_operations[{index}].reason_code is empty"
                )
        if not _unique(rejected):
            errors.append("rejected_operations contains duplicates")

    summary = certificate.get("decision_summary")
    if not isinstance(summary, str) or not summary.strip():
        errors.append("decision_summary must be a non-empty string")
    confidence = certificate.get("confidence")
    if confidence not in {"low", "medium", "high"}:
        errors.append("confidence must be low, medium, or high")
    return errors


def validate_visual_memory_convention(
    actions: Sequence[Any],
    required_observation_image_ids: Optional[Sequence[str]] = None,
) -> List[str]:
    """Enforce semantic subject/topic fields and exact image-ID provenance."""
    errors: List[str] = []
    required_ids = [
        str(value).strip()
        for value in (required_observation_image_ids or [])
        if str(value).strip()
    ]
    required_counts = {image_id: 0 for image_id in required_ids}
    generic_semantic_values = {
        "image",
        "photo",
        "picture",
        "visual",
        "visual observation",
        "diagram",
    }

    for action_index, action in enumerate(actions):
        if getattr(action, "operation", "") not in {"ADD", "UPDATE"}:
            continue
        memory = getattr(action, "memory", None)
        if not isinstance(memory, dict):
            continue
        metadata = (
            memory.get("metadata")
            if isinstance(memory.get("metadata"), dict)
            else {}
        )
        if metadata.get("memory_type") != "visual_observation":
            continue
        prefix = f"actions[{action_index}] visual_observation"
        images = memory.get("images") or []
        if getattr(action, "operation", "") == "ADD" and len(images) != 1:
            errors.append(f"{prefix}: ADD must retain exactly one image")
        image_ids = [
            str(image.get("img_id", "") or "").strip()
            for image in images
            if isinstance(image, dict)
        ]
        if len(image_ids) != len(images) or not all(image_ids):
            errors.append(f"{prefix}: every image must have a non-empty img_id")
        if not _unique(image_ids):
            errors.append(f"{prefix}: duplicate image IDs")
        source_ids = metadata.get("source_image_ids") or []
        if source_ids != image_ids:
            errors.append(
                f"{prefix}: metadata.source_image_ids must exactly match "
                "images[].img_id in order"
            )
        text = str(memory.get("text", "") or "").strip()
        if image_ids and not text.startswith(image_ids[0]):
            errors.append(f"{prefix}: text must start with its img_id")
        missing_text_ids = [image_id for image_id in image_ids if image_id not in text]
        if missing_text_ids:
            errors.append(
                f"{prefix}: text does not name image IDs {missing_text_ids}"
            )

        main_subject = str(metadata.get("main_subject", "") or "").strip()
        topic = str(metadata.get("topic", "") or "").strip()
        image_id_set = set(image_ids)
        if (
            not main_subject
            or main_subject in image_id_set
            or main_subject.casefold() in generic_semantic_values
        ):
            errors.append(
                f"{prefix}: main_subject must be a semantic depicted subject, "
                "not an img_id or generic image label"
            )
        if (
            not topic
            or topic in image_id_set
            or topic.casefold() in generic_semantic_values
        ):
            errors.append(
                f"{prefix}: topic must be a specific semantic visual aspect, "
                "not an img_id or generic image label"
            )
        if main_subject.casefold() == topic.casefold():
            errors.append(
                f"{prefix}: topic must describe an aspect distinct from main_subject"
            )
        for image_id in image_ids:
            if image_id in required_counts:
                required_counts[image_id] += 1

    missing_required = sorted(
        image_id for image_id, count in required_counts.items() if count == 0
    )
    duplicate_required = sorted(
        image_id for image_id, count in required_counts.items() if count > 1
    )
    if missing_required:
        errors.append(
            f"incoming images missing a visual_observation: {missing_required}"
        )
    if duplicate_required:
        errors.append(
            "incoming images appear in multiple visual_observation actions: "
            f"{duplicate_required}"
        )
    return errors


def validate_certificate_action_alignment(
    certificate: Dict[str, Any],
    actions: Sequence[Any],
) -> List[str]:
    """Require every UPDATE/DELETE target to appear in the evidence audit."""
    audited_indices = set(certificate.get("evidence_memory_indices") or [])
    targeted_indices = {
        int(index)
        for action in actions
        if getattr(action, "operation", "") in {"UPDATE", "DELETE"}
        for index in getattr(action, "target_memory_indices", [])
    }
    missing = sorted(targeted_indices - audited_indices)
    if missing:
        return [
            "decision_certificate does not cite targeted related-memory "
            f"indices: {missing}"
        ]
    return []


def validate_action_source_grounding(
    actions: Sequence[Any],
    allowed_source_dialogue_ids: Sequence[str],
    allowed_source_image_ids: Sequence[str],
) -> List[str]:
    """Verify generated memory provenance refers only to visible evidence."""
    errors: List[str] = []
    allowed_dialogues = {
        str(value) for value in allowed_source_dialogue_ids if str(value)
    }
    allowed_images = {
        str(value) for value in allowed_source_image_ids if str(value)
    }
    for action_index, action in enumerate(actions):
        if getattr(action, "operation", "") not in {"ADD", "UPDATE"}:
            continue
        memory = getattr(action, "memory", None)
        if not isinstance(memory, dict):
            continue
        metadata = (
            memory.get("metadata")
            if isinstance(memory.get("metadata"), dict)
            else {}
        )
        dialogue_ids = metadata.get("source_dialogue_ids") or []
        if not dialogue_ids:
            errors.append(
                f"actions[{action_index}] has no source_dialogue_ids"
            )
        unknown_dialogues = sorted(set(dialogue_ids) - allowed_dialogues)
        if unknown_dialogues:
            errors.append(
                f"actions[{action_index}] has ungrounded source_dialogue_ids: "
                f"{unknown_dialogues}"
            )
        image_ids = metadata.get("source_image_ids") or []
        unknown_images = sorted(set(image_ids) - allowed_images)
        if unknown_images:
            errors.append(
                f"actions[{action_index}] has ungrounded source_image_ids: "
                f"{unknown_images}"
            )
        for image_index, image in enumerate(memory.get("images") or []):
            if not isinstance(image, dict):
                continue
            image_id = str(image.get("img_id", "") or "")
            if image_id and image_id not in allowed_images:
                errors.append(
                    f"actions[{action_index}].images[{image_index}] has "
                    f"ungrounded img_id: {image_id}"
                )
            dialogue_id = str(image.get("dialogue_id", "") or "")
            if dialogue_id and dialogue_id not in allowed_dialogues:
                errors.append(
                    f"actions[{action_index}].images[{image_index}] has "
                    f"ungrounded dialogue_id: {dialogue_id}"
                )
    return errors


def validate_evidence_scope(scope: Any) -> List[str]:
    required = {"source_dialogue_ids", "source_image_ids"}
    if not isinstance(scope, dict) or set(scope) != required:
        return [
            "evidence_scope must contain exactly source_dialogue_ids and "
            "source_image_ids"
        ]
    errors: List[str] = []
    for field_name in sorted(required):
        values = scope[field_name]
        if not isinstance(values, list) or not all(
            isinstance(value, str) and value.strip() for value in values
        ):
            errors.append(f"evidence_scope.{field_name} must be non-empty strings")
        elif not _unique(values):
            errors.append(f"evidence_scope.{field_name} contains duplicates")
    return errors


def parse_expert_trajectory_response(
    expert_text: str,
    related_memory_count: Optional[int] = None,
    allowed_observation_ids: Optional[Sequence[str]] = None,
    allowed_source_dialogue_ids: Optional[Sequence[str]] = None,
    allowed_source_image_ids: Optional[Sequence[str]] = None,
    required_observation_image_ids: Optional[Sequence[str]] = None,
    allow_json_extraction: bool = False,
) -> ExpertTrajectoryParse:
    """Validate the audited wrapper and return the action-only SFT completion."""
    if (
        allowed_source_dialogue_ids is not None
        and allowed_source_image_ids is not None
    ):
        scope_errors = validate_evidence_scope({
            "source_dialogue_ids": list(allowed_source_dialogue_ids),
            "source_image_ids": list(allowed_source_image_ids),
        })
        if scope_errors:
            return ExpertTrajectoryParse(
                valid=False,
                parse_error="; ".join(scope_errors),
            )
    text = str(expert_text or "").strip()
    candidates: List[Dict[str, Any]] = []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            candidates.append(parsed)
    except json.JSONDecodeError:
        if allow_json_extraction:
            candidates.extend(iter_json_objects(text))

    if not candidates:
        return ExpertTrajectoryParse(
            valid=False,
            parse_error="expert response is not one JSON object",
        )

    expected_top_level = set(EXPERT_TRAJECTORY_JSON_SCHEMA["properties"])
    last_error = ""
    for obj in candidates:
        if set(obj) != expected_top_level:
            last_error = (
                "expert response must contain exactly actions, scenario_tags, "
                "and decision_certificate"
            )
            continue

        scenario_tags = obj.get("scenario_tags")
        if not isinstance(scenario_tags, list) or not scenario_tags or not all(
            isinstance(value, str) and value in SCENARIO_TAGS
            for value in scenario_tags
        ):
            last_error = "scenario_tags is empty or contains unsupported tags"
            continue
        if not _unique(scenario_tags):
            last_error = "scenario_tags contains duplicates"
            continue

        certificate_errors = validate_decision_certificate(
            obj.get("decision_certificate"),
            allowed_observation_ids=allowed_observation_ids,
            related_memory_count=related_memory_count,
        )
        if certificate_errors:
            last_error = "; ".join(certificate_errors)
            continue

        action_object = {"actions": obj.get("actions")}
        batch = parse_manager_batch_strict(
            json.dumps(action_object, ensure_ascii=False),
            related_memory_count=related_memory_count,
        )
        if not batch.valid:
            last_error = batch.parse_error or "strict manager action validation failed"
            continue
        alignment_errors = validate_certificate_action_alignment(
            obj["decision_certificate"],
            batch.actions,
        )
        if alignment_errors:
            last_error = "; ".join(alignment_errors)
            continue
        visual_errors = validate_visual_memory_convention(
            batch.actions,
            required_observation_image_ids=required_observation_image_ids,
        )
        if visual_errors:
            last_error = "; ".join(visual_errors)
            continue
        if (
            allowed_source_dialogue_ids is not None
            and allowed_source_image_ids is not None
        ):
            grounding_errors = validate_action_source_grounding(
                batch.actions,
                allowed_source_dialogue_ids,
                allowed_source_image_ids,
            )
            if grounding_errors:
                last_error = "; ".join(grounding_errors)
                continue

        canonical_actions = {
            "actions": [
                {
                    "operation": action.operation,
                    "target_memory_indices": list(
                        action.target_memory_indices
                    ),
                    "memory": json_safe(copy.deepcopy(action.memory)),
                }
                for action in batch.actions
            ]
        }
        return ExpertTrajectoryParse(
            valid=True,
            completion=json.dumps(
                canonical_actions,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            scenario_tags=list(scenario_tags),
            decision_certificate=json_safe(
                copy.deepcopy(obj["decision_certificate"])
            ),
        )

    return ExpertTrajectoryParse(
        valid=False,
        parse_error=last_error or "audited expert response validation failed",
    )
