#!/usr/bin/env python3
"""
memory_ops.py — training-side ENTRY POINT to the canonical memory-manager logic.

The parse/apply/schema/prompt implementation lives in ONE place:
    benchmark/memengine/operation/memory_manager.py
This module is a thin re-export shim so the training imports
(`from memory_ops import parse_manager_action, apply_manager_action, json_safe,
truncate_text, ...`) share that single executor with inference.

SCHEMA (entity_memory_v1), batch actions:
    {"actions": [{"operation": ADD|UPDATE|DELETE|NOOP,
                  "target_memory_indices": [...],
                  "memory": {"text":..., "metadata":..., "images":[...]} | null}]}

Run the self-test:
    python benchmark/train_memr1/memory_ops.py --self_test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

# --- path setup so `memengine` is importable from train_memr1 ----------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_BENCHMARK_DIR = os.path.dirname(_THIS_DIR)
for _p in (_BENCHMARK_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Re-export the canonical implementation.
from memengine.operation.memory_manager import (  # noqa: E402,F401
    MANAGER_BATCH_JSON_SCHEMA,
    MANAGER_SYSTEM_PROMPT,
    MEMORY_RECORD_JSON_SCHEMA,
    SCHEMA_VERSION,
    VALID_OPERATIONS,
    ManagerAction,
    ManagerActionBatch,
    apply_manager_action,
    build_manager_prompt,
    build_record_from_action,
    build_record_from_observation,
    clean_text,
    has_complete_actions_json,
    infer_image_description,
    is_nonempty_image,
    iter_json_objects,
    json_safe,
    known_entities_block,
    normalize_images,
    normalize_operation,
    parse_int_list,
    parse_manager_action,
    pin_entity_overviews,
    parse_manager_batch,
    parse_manager_batch_strict,
    primary_image_for_legacy,
    reconciliation_packet_mode,
    reconciliation_packet_telemetry,
    render_reconciliation_packet,
    resolve_target_record_indices,
    truncate_text,
    unique_nonempty_strings,
    unique_preserve_order,
    validate_manager_batch,
    validate_memory_record,
)


# =============================================================================
# Helpers used by build_manager_rollouts.py
# =============================================================================

def record_provenance_dialogue_ids(record: Dict[str, Any]) -> List[str]:
    """Every dialogue id represented by a record (incl. merged provenance)."""
    ids: List[Any] = []
    dialogue_id = record.get("dialogue_id")
    if isinstance(dialogue_id, list):
        ids.extend(dialogue_id)
    else:
        ids.append(dialogue_id)
    for key in ("merged_dialogue_ids", "_merged_from_dialogue_ids", "source_dialogue_ids"):
        value = record.get(key)
        if isinstance(value, list):
            ids.extend(value)
        elif value:
            ids.append(value)
    # also surface metadata.source_dialogue_ids for new-schema records
    meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    sids = meta.get("source_dialogue_ids")
    if isinstance(sids, list):
        ids.extend(sids)
    return unique_nonempty_strings(ids)


def compact_record_for_prompt(record: Dict[str, Any], memory_index: int,
                              max_text_chars: int = 700) -> Dict[str, Any]:
    """Compact a record for the build_manager_rollouts prompt builder."""
    images = normalize_images(record)
    primary = primary_image_for_legacy(record) or {}
    return {
        "memory_index": int(memory_index),
        "dialogue_id": record.get("dialogue_id", ""),
        "merged_dialogue_ids": record_provenance_dialogue_ids(record),
        "timestamp": record.get("timestamp", ""),
        "last_updated_timestamp": record.get("last_updated_timestamp", ""),
        "text": truncate_text(record.get("text", ""), max_text_chars),
        "image": {
            "img_id": primary.get("img_id", ""),
            "caption": primary.get("caption", ""),
            "path": primary.get("path", ""),
        },
        "images": images,
    }


# =============================================================================
# Self-test (new entity-memory batch schema)
# =============================================================================

def _self_test() -> None:
    records = [
        {"text": "Maya uses regular white sugar for baking.",
         "metadata": {"source_dialogue_ids": ["D1:2"],
                      "conversation_span": {"start_dialogue_id": "D1:2"}},
         "images": [], "image": None, "timestamp": "2024-01-02", "dialogue_id": "D1:2"},
    ]
    obs = {
        "text": "user (Maya): this is the coconut sugar I bought.",
        "image": {"path": "/tmp/D2_IMG_003.jpg", "caption": "A bag of coconut sugar.",
                  "img_id": "D2:IMG_003"},
        "timestamp": "2024-01-03", "dialogue_id": "D2:4",
        "turn_index": 4, "observation_index": 12,
    }
    related = [{"_record_index": 0, "_mid": 0, "dialogue_id": "D1:2",
                "text": "Maya uses regular white sugar for baking."}]

    # Batch: UPDATE memory 0 + ADD a new atomic memory.
    batch = json.dumps({"actions": [
        {"operation": "UPDATE", "target_memory_indices": [0],
         "memory": {"text": "Maya now considers coconut sugar, previously used white sugar.",
                    "metadata": {"schema_version": "entity_memory_v1",
                                 "source_dialogue_ids": ["D1:2", "D2:4"],
                                 "source_image_ids": ["D2:IMG_003"],
                                 "conversation_span": {"start_dialogue_id": "D1:2"},
                                 "mention_time": {"start_timestamp": "2024-01-03"}},
                    "images": [{"img_id": "D2:IMG_003", "path": "/tmp/D2_IMG_003.jpg",
                                "caption": "A bag of coconut sugar.",
                                "description": "A bag of coconut sugar.",
                                "description_source": "caption", "role": "primary"}]}},
        {"operation": "ADD", "target_memory_indices": [],
         "memory": {"text": "Maya is interested in healthier baking.",
                    "metadata": {}, "images": []}},
    ]})
    out, log = apply_manager_action(records, obs, batch, related_old_memories=related)
    assert log["valid_action"] is True, log
    assert log["applied_operations"] == ["UPDATE", "ADD"], log
    assert len(out) == 2, log                                  # 1 updated in place + 1 added
    assert "coconut sugar" in out[0]["text"].lower(), out[0]
    assert out[0]["image"]["img_id"] == "D2:IMG_003", out[0]   # image survives UPDATE (list)
    assert len(out[0]["images"]) == 1, out[0]
    assert out[0]["dialogue_id"] == "D1:2", out[0]             # legacy mirror from span

    # DELETE
    out, log = apply_manager_action(
        records, obs,
        json.dumps({"actions": [{"operation": "DELETE", "target_memory_indices": [0],
                                 "memory": None}]}),
        related_old_memories=related)
    assert log["applied_operations"] == ["DELETE"], log
    assert len(out) == 0, log

    # Empty actions == valid whole-segment NOOP
    out, log = apply_manager_action(records, obs, '{"actions": []}', related_old_memories=related)
    assert log["valid_action"] is True and len(out) == 1, log
    assert log["applied_operation"] == "NOOP", log

    # Invalid JSON -> fallback ADD of the observation, valid False
    out, log = apply_manager_action(records, obs, "not json")
    assert log["valid_action"] is False and len(out) == 2, log
    assert out[-1]["image"]["img_id"] == "D2:IMG_003", out[-1]

    # Session-mode: list of observations, invalid -> ADD each
    out, log = apply_manager_action([], [obs, obs], "garbage")
    assert len(out) == 2 and log["applied_operations"] == ["ADD", "ADD"], log

    # Back-compat single-action parse_manager_action carries the full batch.
    rep = parse_manager_action(batch)
    assert rep.valid and rep.batch is not None and len(rep.batch.actions) == 2, rep

    print("memory_ops.py self-test passed (entity_memory_v1 batch schema).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
    else:
        print("memory_ops.py loaded (re-exports memengine.operation.memory_manager). "
              "Run with --self_test.")


if __name__ == "__main__":
    main()
