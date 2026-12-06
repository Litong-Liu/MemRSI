"""Opt-in, behavior-preserving artifacts for the Retrieval Stage 0 baseline."""

from __future__ import annotations

import copy
import datetime as _datetime
import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


TRACE_SCHEMA_VERSION = "mem-gallery-retrieval-stage0-v1"
SNAPSHOT_SCHEMA_VERSION = "mem-gallery-memory-bank-v1"


def json_safe(value: Any) -> Any:
    """Convert common model/runtime values to deterministic JSON-compatible data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, set):
        return [json_safe(v) for v in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    return str(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def memory_bank_snapshot_id(records: Sequence[Dict[str, Any]]) -> str:
    """Content hash for the ordered, current-schema bank (no schema conversion)."""
    digest = hashlib.sha256(_canonical_json(list(records)).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _unique_strings(values: Iterable[Any]) -> List[str]:
    out: List[str] = []
    seen = set()
    for value in values:
        if isinstance(value, list):
            candidates = value
        else:
            candidates = [value]
        for candidate in candidates:
            candidate = str(candidate or "").strip()
            if candidate and candidate not in seen:
                seen.add(candidate)
                out.append(candidate)
    return out


def record_dialogue_ids(record: Dict[str, Any]) -> List[str]:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return _unique_strings(
        [
            record.get("dialogue_id"),
            record.get("merged_dialogue_ids"),
            record.get("_merged_from_dialogue_ids"),
            metadata.get("source_dialogue_ids"),
        ]
    )


def _record_images(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    images = record.get("images")
    if isinstance(images, list):
        return [image for image in images if isinstance(image, dict)]
    image = record.get("image")
    return [image] if isinstance(image, dict) else []


def record_image_ids(record: Dict[str, Any]) -> List[str]:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return _unique_strings(
        [
            [image.get("img_id") for image in _record_images(record)],
            metadata.get("source_image_ids"),
        ]
    )


def attached_image_ids(record: Dict[str, Any]) -> List[str]:
    """IDs of image objects actually attached to this delivered record copy."""
    return _unique_strings(
        [[image.get("img_id") for image in _record_images(record)]]
    )


def _record_summary(
    record: Dict[str, Any],
    record_index: Optional[int],
    *,
    delivered: bool = False,
) -> Dict[str, Any]:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return {
        "record_index": record_index,
        "dialogue_ids": record_dialogue_ids(record),
        # Ranked candidates retain source-image provenance. Delivered results
        # count only image objects actually present after retrieval projection.
        "image_ids": attached_image_ids(record) if delivered else record_image_ids(record),
        "source_image_ids": record_image_ids(record),
        "memory_type": metadata.get("memory_type", ""),
        "main_subject": metadata.get("main_subject", ""),
        "topic": metadata.get("topic", ""),
        "timestamp": metadata.get("timestamp", record.get("timestamp", "")),
        "retrieval_keywords": metadata.get("retrieval_keywords", []),
    }


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def build_retrieval_trace(
    *,
    context: str,
    query: Any,
    records: Sequence[Dict[str, Any]],
    retriever: Any,
    selected_records: Optional[Sequence[Dict[str, Any]]] = None,
    trace_context: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build one trace event without invoking or changing retrieval."""
    state = copy.deepcopy(getattr(retriever, "last_retrieval", {}) or {})
    indices = [int(x) for x in _as_list(state.get("indices"))]
    scores = [float(x) for x in _as_list(state.get("scores"))]

    ranked_results = []
    for rank, record_index in enumerate(indices):
        if record_index < 0 or record_index >= len(records):
            summary = {"record_index": record_index, "invalid_record_index": True}
        else:
            summary = _record_summary(records[record_index], record_index)
        summary["rank"] = rank
        summary["score"] = scores[rank] if rank < len(scores) else None
        ranked_results.append(summary)

    delivered_results = []
    for rank, record in enumerate(selected_records or []):
        record_index = record.get("_record_index", record.get("_mid"))
        if record_index is None and rank < len(indices):
            record_index = indices[rank]
        if record_index is not None:
            record_index = int(record_index)
        summary = _record_summary(record, record_index, delivered=True)
        summary.update(
            {
                "delivered_rank": rank,
                "retrieval_rank": record.get("_rank", rank if rank < len(indices) else None),
                "score": scores[rank] if rank < len(scores) and not record.get("_pinned_overview") else None,
                "pinned_overview": bool(record.get("_pinned_overview", False)),
            }
        )
        delivered_results.append(summary)

    encoder = getattr(retriever, "encoder", None)
    retriever_config = getattr(retriever, "config", None)
    encoder_config = getattr(retriever_config, "encoder", None)
    event = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "event_id": str(uuid.uuid4()),
        "recorded_at_utc": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
        "context": str(context),
        "run": json_safe(trace_context or {}),
        "query": json_safe(query),
        "bank": {
            "record_count": len(records),
            "snapshot_id": memory_bank_snapshot_id(records),
        },
        "retriever": {
            "class": type(retriever).__name__,
            "encoder_class": type(encoder).__name__ if encoder is not None else None,
            "encoder_method": getattr(encoder_config, "method", None),
            "encoder_name": getattr(encoder_config, "name", None),
            "encoder_path": getattr(encoder_config, "path", None),
            "encoder_checkpoint_load_report": json_safe(
                getattr(encoder, "checkpoint_load_report", None)
            ),
            "method": getattr(retriever_config, "method", type(retriever).__name__),
            "mode": getattr(retriever_config, "mode", None),
            "requested_topk": state.get("requested_topk"),
            "sort": state.get("sort"),
            "latency_seconds": state.get("latency_seconds"),
            "retrieval_mode": state.get("retrieval_mode"),
            "base_record_indices": json_safe(state.get("base_record_indices")),
            "base_record_scores": json_safe(state.get("base_record_scores")),
            "planner_plan": json_safe(state.get("planner_plan")),
            "planner_raw_output": state.get("planner_raw_output"),
            "planner_fallback": state.get("planner_fallback"),
            "planner_error": state.get("planner_error"),
            "planner_cached": state.get("planner_cached"),
            "planner_latency_seconds": state.get("planner_latency_seconds"),
            "hybrid_stage": state.get("hybrid_stage"),
            "hybrid_output_source": state.get("hybrid_output_source"),
            "hybrid_output_preserved": state.get("hybrid_output_preserved"),
            "hybrid_weights": json_safe(state.get("hybrid_weights")),
            "hybrid_weights_active": state.get("hybrid_weights_active"),
            "gme_latency_seconds": state.get("gme_latency_seconds"),
            "structured_analysis": json_safe(state.get("structured_analysis")),
            "lexical_query_terms": json_safe(state.get("lexical_query_terms")),
            "shadow_routes": json_safe(state.get("shadow_routes")),
            "metadata_weight": state.get("metadata_weight"),
            "metadata_scores": json_safe(state.get("metadata_scores")),
            "image_candidate_count": state.get("image_candidate_count"),
            "image_budget": state.get("image_budget"),
            "image_safety_cap": state.get("image_safety_cap"),
            "image_intent": state.get("image_intent"),
            "selected_images": json_safe(state.get("selected_images", [])),
        },
        "ranked_results": ranked_results,
        "delivered_results": delivered_results,
        "extra": json_safe(extra or {}),
    }
    return json_safe(event)


def write_retrieval_trace(
    *,
    context: str,
    query: Any,
    records: Sequence[Dict[str, Any]],
    retriever: Any,
    selected_records: Optional[Sequence[Dict[str, Any]]] = None,
    trace_context: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Append one event when a trace path is configured; otherwise do nothing."""
    trace_context = trace_context or {}
    path = trace_context.get("trace_path") or os.environ.get("MEMORY_R1_RETRIEVAL_TRACE_PATH", "")
    if not path:
        return None
    strict = bool(trace_context.get("strict")) or os.environ.get(
        "MEMORY_R1_RETRIEVAL_TRACE_STRICT", "0"
    ).lower() in {"1", "true", "yes"}
    try:
        event = build_retrieval_trace(
            context=context,
            query=query,
            records=records,
            retriever=retriever,
            selected_records=selected_records,
            trace_context=trace_context,
            extra=extra,
        )
        path = os.path.abspath(os.path.expanduser(str(path)))
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        return event
    except Exception:
        if strict:
            raise
        return None


def write_memory_snapshot(
    path: str,
    records: Sequence[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Atomically write an exact ordered copy of the current memory bank."""
    safe_records = json_safe(list(records))
    payload = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "snapshot_id": memory_bank_snapshot_id(safe_records),
        "record_count": len(safe_records),
        "metadata": json_safe(metadata or {}),
        "records": safe_records,
    }
    path = os.path.abspath(os.path.expanduser(str(path)))
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(prefix=".snapshot-", suffix=".json", dir=parent or None)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary_path, path)
    except Exception:
        try:
            os.unlink(temporary_path)
        except OSError:
            pass
        raise
    return payload
