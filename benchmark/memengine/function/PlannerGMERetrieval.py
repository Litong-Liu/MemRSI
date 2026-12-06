"""Opt-in planner-assisted GME retrieval over the existing memory schema.

The planner is deliberately bounded: it analyzes a query and emits metadata
hints, but it never sees the memory bank, chooses record IDs, edits memories,
or answers the query.  The untouched :class:`MultiModalRetrieval` supplies the
base GME ranking.  Deterministic code then applies a small metadata/text-hint
bonus and packages a bounded set of existing images for the consumer.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from memengine.function.MultiModalRetrieval import MultiModalRetrieval


ORIGINAL_GME_MODE = "original_gme"
PLANNER_GME_MODE = "planner_gme"

_PLANNER_FIELDS = ("subject", "participants", "topic", "event")
_IMPORTANCE = {"none": 0.0, "low": 0.5, "medium": 0.75, "high": 1.0}
_BASIS = {"none": 0.0, "inferred": 0.5, "explicit": 1.0}


def _cfg(config: Any, name: str, default: Any) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(_text(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return " ".join(_text(item) for item in value)
    return str(value).strip()


def _images(record: Any) -> List[Dict[str, Any]]:
    if not isinstance(record, dict):
        return []
    images = record.get("images")
    if isinstance(images, list):
        return [image for image in images if isinstance(image, dict)]
    image = record.get("image")
    if isinstance(image, dict) and any(
        image.get(key) for key in ("path", "img_id", "caption", "description")
    ):
        return [image]
    return []


def _primary_image(images: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not images:
        return None
    for role in ("primary", "supporting", "previous", "corrected"):
        for image in images:
            if image.get("role") == role:
                return {
                    "path": image.get("path", ""),
                    "caption": image.get("caption", ""),
                    "img_id": image.get("img_id", ""),
                }
    image = images[0]
    return {
        "path": image.get("path", ""),
        "caption": image.get("caption", ""),
        "img_id": image.get("img_id", ""),
    }


def _normalize(value: Any) -> str:
    value = unicodedata.normalize("NFKC", _text(value)).casefold()
    return " ".join(value.split())


def _tokens(value: Any) -> set:
    return set(re.findall(r"[\w.-]+", _normalize(value), flags=re.UNICODE))


def _match(query_value: Any, candidate_value: Any) -> float:
    """Small deterministic phrase/token match in [0, 1]."""
    query = _normalize(query_value)
    candidate = _normalize(candidate_value)
    if not query or not candidate:
        return 0.0
    if query == candidate:
        return 1.0
    if query in candidate or candidate in query:
        return 0.9
    query_tokens = _tokens(query)
    candidate_tokens = _tokens(candidate)
    if not query_tokens or not candidate_tokens:
        return 0.0
    overlap = len(query_tokens & candidate_tokens) / len(query_tokens)
    if overlap >= 0.8:
        return 0.8
    if overlap >= 0.5:
        return 0.6
    if overlap > 0:
        return 0.3
    return 0.0


class PlannerGMERetrieval(MultiModalRetrieval):
    """Original record-level GME plus one constrained metadata planner."""

    _IMAGE_WORDS = re.compile(
        r"\b(image|images|photo|photos|picture|pictures|photograph|photographs|"
        r"screenshot|screenshots|visible|visually|look|looks|appearance)\b",
        flags=re.IGNORECASE,
    )
    _ALL_WORDS = re.compile(
        r"\b(all|every)\b.{0,40}\b(images?|photos?|pictures?|memories|records)\b",
        flags=re.IGNORECASE,
    )
    _MULTIPLE_WORDS = re.compile(
        r"\b(multiple|several|different|list|compare|history)\b",
        flags=re.IGNORECASE,
    )

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        if type(self.encoder).__name__ != "GMEEncoder":
            raise RuntimeError(
                "planner_gme requires GMEEncoder; CLIP is not supported in the "
                "new experimental mode"
            )
        self._records: List[Any] = []
        self._planner_client = None
        self._plan_cache: Dict[str, Tuple[Dict[str, Any], str]] = {}

        prompt_path = Path(__file__).with_name("retrieval_planner_system_prompt.txt")
        self._planner_system_prompt = prompt_path.read_text(encoding="utf-8").strip()

    def reset(self) -> None:
        super().reset()
        self._records = []
        # Query plans do not depend on the bank and are safe to reuse.

    def add(self, obj: Any) -> torch.Tensor:
        embedding = super().add(obj)
        self._records.append(copy.deepcopy(obj))
        return embedding

    def update(self, index: int, obj: Any) -> None:
        super().update(index, obj)
        self._records[index] = copy.deepcopy(obj)

    def delete(self, index: int) -> None:
        super().delete(index)
        self._records.pop(index)

    def _context_mode(self, context: str) -> str:
        if context == "manager_write":
            return str(_cfg(self.config, "manager_retrieval_mode", PLANNER_GME_MODE))
        return str(_cfg(self.config, "answer_retrieval_mode", PLANNER_GME_MODE))

    @staticmethod
    def _query_payload(query: Any) -> Dict[str, Any]:
        query = query if isinstance(query, dict) else {"text": query}
        image = query.get("image") if isinstance(query.get("image"), dict) else {}
        return {
            "user_query": str(query.get("text", "") or ""),
            "has_query_image": bool(image.get("path")),
            "query_image_caption": str(image.get("caption", "") or ""),
        }

    def _fallback_plan(self, query: Any) -> Dict[str, Any]:
        payload = self._query_payload(query)
        query_text = payload["user_query"]
        has_image = payload["has_query_image"]
        wants_image = has_image or bool(self._IMAGE_WORDS.search(query_text))
        if self._ALL_WORDS.search(query_text):
            result_intent = "all_relevant"
        elif self._MULTIPLE_WORDS.search(query_text):
            result_intent = "multiple"
        elif wants_image:
            result_intent = "single"
        else:
            result_intent = "unspecified"
        empty_field = {"values": [], "importance": "none", "basis": "none"}
        return {
            "semantic_query": query_text.strip() or "relevant memory",
            "target_modality": "mixed" if has_image else ("image" if wants_image else "text"),
            "result_intent": result_intent,
            "metadata": {
                field: copy.deepcopy(empty_field) for field in _PLANNER_FIELDS
            },
            "selection_confidence": "low",
        }

    @staticmethod
    def _extract_json(raw: str) -> Dict[str, Any]:
        raw = str(raw or "").strip()
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            start, end = raw.find("{"), raw.rfind("}")
            if start < 0 or end <= start:
                raise ValueError("planner response does not contain a JSON object")
            value = json.loads(raw[start : end + 1])
        if not isinstance(value, dict):
            raise ValueError("planner response must be a JSON object")
        return value

    @staticmethod
    def _validate_plan(value: Dict[str, Any]) -> Dict[str, Any]:
        allowed_top_level = {
            "semantic_query",
            "target_modality",
            "result_intent",
            "metadata",
            "selection_confidence",
        }
        unexpected = set(value) - allowed_top_level
        if unexpected:
            raise ValueError(f"unexpected planner fields: {sorted(unexpected)}")
        semantic_query = str(value.get("semantic_query", "") or "").strip()
        if not semantic_query:
            raise ValueError("semantic_query must be non-empty")
        target_modality = value.get("target_modality")
        if target_modality not in {"text", "image", "mixed"}:
            raise ValueError("target_modality must be text, image, or mixed")
        result_intent = value.get("result_intent")
        if result_intent not in {"single", "multiple", "all_relevant", "unspecified"}:
            raise ValueError("invalid result_intent")
        confidence = value.get("selection_confidence", "medium")
        if confidence not in {"low", "medium", "high"}:
            raise ValueError("invalid selection_confidence")

        raw_metadata = value.get("metadata")
        if not isinstance(raw_metadata, dict):
            raise ValueError("metadata must be an object")
        unexpected_metadata = set(raw_metadata) - set(_PLANNER_FIELDS)
        if unexpected_metadata:
            raise ValueError(
                f"unexpected metadata fields: {sorted(unexpected_metadata)}"
            )
        metadata: Dict[str, Dict[str, Any]] = {}
        for field in _PLANNER_FIELDS:
            item = raw_metadata.get(field)
            if not isinstance(item, dict):
                raise ValueError(f"metadata.{field} must be an object")
            unexpected_item = set(item) - {"values", "importance", "basis"}
            if unexpected_item:
                raise ValueError(
                    f"unexpected metadata.{field} fields: {sorted(unexpected_item)}"
                )
            values = item.get("values")
            importance = item.get("importance")
            basis = item.get("basis")
            if not isinstance(values, list) or len(values) > 10:
                raise ValueError(f"metadata.{field}.values must be a list of at most 10")
            values = [str(entry).strip() for entry in values if str(entry).strip()]
            if importance not in _IMPORTANCE or basis not in _BASIS:
                raise ValueError(f"invalid importance/basis for metadata.{field}")
            if importance == "none" or basis == "none":
                if importance != "none" or basis != "none" or values:
                    raise ValueError(
                        f"metadata.{field}: none requires empty values and both labels none"
                    )
            elif not values:
                raise ValueError(f"metadata.{field}: active field requires values")
            metadata[field] = {
                "values": values,
                "importance": importance,
                "basis": basis,
            }
        return {
            "semantic_query": semantic_query,
            "target_modality": target_modality,
            "result_intent": result_intent,
            "metadata": metadata,
            "selection_confidence": confidence,
        }

    def _planner_request(self, payload: Dict[str, Any]) -> str:
        model = str(
            _cfg(
                self.config,
                "planner_model",
                os.environ.get("MEMORY_R1_PLANNER_MODEL", ""),
            )
            or ""
        )
        if not model:
            raise RuntimeError("planner model is not configured")
        if self._planner_client is None:
            from openai import OpenAI

            base_url = str(
                _cfg(
                    self.config,
                    "planner_base_url",
                    os.environ.get("MEMORY_R1_PLANNER_BASE_URL", ""),
                )
                or ""
            )
            configured_api_key = str(
                _cfg(
                    self.config,
                    "planner_api_key",
                    os.environ.get("MEMORY_R1_PLANNER_API_KEY", ""),
                )
                or ""
            )
            timeout = float(_cfg(self.config, "planner_timeout", 120))
            kwargs: Dict[str, Any] = {"timeout": timeout}
            if base_url:
                kwargs["base_url"] = base_url
                # Local OpenAI-compatible endpoints commonly require a
                # non-empty placeholder even though they do not authenticate.
                kwargs["api_key"] = configured_api_key or "EMPTY"
            elif configured_api_key:
                kwargs["api_key"] = configured_api_key
            # With no custom endpoint/key, let the official SDK read
            # OPENAI_API_KEY normally instead of overriding it with "EMPTY".
            self._planner_client = OpenAI(**kwargs)

        messages = [
            {"role": "system", "content": self._planner_system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        request = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": int(_cfg(self.config, "planner_max_tokens", 700)),
        }
        try:
            response = self._planner_client.chat.completions.create(
                **request, response_format={"type": "json_object"}
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            message = str(exc).casefold()
            format_unsupported = status == 400 and any(
                marker in message
                for marker in (
                    "response_format",
                    "json object",
                    "unsupported",
                    "unknown parameter",
                )
            )
            if not format_unsupported:
                raise
            response = self._planner_client.chat.completions.create(**request)
        return response.choices[0].message.content or ""

    def _make_plan(self, query: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        payload = self._query_payload(query)
        max_chars = max(1, int(_cfg(self.config, "planner_query_max_chars", 6000)))
        payload["user_query"] = payload["user_query"][:max_chars]
        payload["query_image_caption"] = payload["query_image_caption"][:2000]
        cache_key = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        started = time.perf_counter()
        cached = self._plan_cache.get(cache_key)
        if cached is not None:
            plan, raw = cached
            return copy.deepcopy(plan), {
                "raw_output": raw,
                "fallback": False,
                "error": None,
                "cached": True,
                "latency_seconds": time.perf_counter() - started,
            }

        error: Optional[str] = None
        raw = ""
        retries = max(0, int(_cfg(self.config, "planner_validation_retries", 1)))
        for _ in range(retries + 1):
            try:
                raw = self._planner_request(payload)
                plan = self._validate_plan(self._extract_json(raw))
                self._plan_cache[cache_key] = (copy.deepcopy(plan), raw)
                return plan, {
                    "raw_output": raw,
                    "fallback": False,
                    "error": None,
                    "cached": False,
                    "latency_seconds": time.perf_counter() - started,
                }
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

        if bool(_cfg(self.config, "planner_required", False)):
            raise RuntimeError(f"retrieval planner failed validation: {error}")
        return self._fallback_plan(query), {
            "raw_output": raw,
            "fallback": True,
            "error": error,
            "cached": False,
            "latency_seconds": time.perf_counter() - started,
        }

    @staticmethod
    def _metadata_values(record: Dict[str, Any], field: str) -> List[str]:
        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        mapping = {
            "subject": ("main_subject", "subject", "participants", "retrieval_keywords"),
            "participants": ("participants", "main_subject", "retrieval_keywords"),
            "topic": ("topic", "retrieval_keywords"),
            "event": ("event", "previous_state", "retrieval_keywords"),
        }
        values: List[str] = []
        for key in mapping[field]:
            value = metadata.get(key)
            if isinstance(value, (list, tuple, set)):
                values.extend(_text(item) for item in value)
            elif value is not None:
                values.append(_text(value))
        return [value for value in values if value]

    @staticmethod
    def _support_text(record: Dict[str, Any]) -> str:
        parts = [record.get("text")]
        for image in _images(record):
            parts.extend((image.get("caption"), image.get("description")))
        return "\n".join(value for value in (_text(part) for part in parts) if value)

    def _hint_score(
        self, record: Dict[str, Any], plan: Dict[str, Any]
    ) -> Tuple[float, Dict[str, float]]:
        support = self._support_text(record)
        numerator = 0.0
        denominator = 0.0
        breakdown: Dict[str, float] = {}
        for field in _PLANNER_FIELDS:
            spec = plan["metadata"][field]
            factor = _IMPORTANCE[spec["importance"]] * _BASIS[spec["basis"]]
            if factor <= 0:
                breakdown[field] = 0.0
                continue
            candidates = self._metadata_values(record, field)
            metadata_match = max(
                (_match(value, candidate) for value in spec["values"] for candidate in candidates),
                default=0.0,
            )
            # Pure-ADD records only have source metadata. Matching planner hints
            # against their existing text/captions is a bounded compatibility
            # fallback, not a new index or schema mutation.
            support_match = max(
                (_match(value, support) for value in spec["values"]), default=0.0
            )
            field_score = max(metadata_match, 0.7 * support_match)
            breakdown[field] = field_score
            numerator += factor * field_score
            denominator += factor
        return (numerator / denominator if denominator else 0.0), breakdown

    @staticmethod
    def _resolved_topk(topk: Any, configured: int, bank_size: int) -> int:
        if topk is False:
            return bank_size
        if topk == "config":
            return min(int(configured), bank_size)
        if isinstance(topk, int):
            return min(max(0, topk), bank_size)
        return bank_size

    def _image_budget(self, query: Any, plan: Dict[str, Any]) -> Tuple[int, str]:
        if plan["target_modality"] == "text":
            return 0, "text_only"
        safety = max(0, int(_cfg(self.config, "safety_max_images", 5)))
        payload = self._query_payload(query)
        if plan["result_intent"] == "all_relevant":
            return safety, "all_relevant"
        if plan["result_intent"] == "multiple":
            return safety, "multiple"
        if payload["has_query_image"]:
            return min(safety, max(0, int(_cfg(self.config, "query_image_max_images", 3)))), "query_image"
        return min(safety, max(0, int(_cfg(self.config, "single_image_max_images", 3)))), "single_or_unspecified"

    @staticmethod
    def _image_key(image: Dict[str, Any], record_index: int, image_index: int) -> str:
        return str(
            image.get("img_id")
            or image.get("path")
            or f"position:{record_index}:{image_index}"
        )

    def _select_images(
        self,
        query: Any,
        plan: Dict[str, Any],
        ranked_indices: Sequence[int],
        final_scores: Dict[int, float],
        hint_scores: Dict[int, float],
    ) -> Tuple[List[Dict[str, Any]], int, str, int]:
        budget, intent = self._image_budget(query, plan)
        candidates: List[Dict[str, Any]] = []
        active_hints = any(
            plan["metadata"][field]["importance"] != "none" for field in _PLANNER_FIELDS
        )
        planner_values = [
            value
            for field in _PLANNER_FIELDS
            for value in plan["metadata"][field]["values"]
        ]
        planner_values.append(plan["semantic_query"])
        for record_index in ranked_indices:
            if record_index < 0 or record_index >= len(self._records):
                continue
            for image_index, image in enumerate(_images(self._records[record_index])):
                caption = " ".join(
                    part
                    for part in (_text(image.get("caption")), _text(image.get("description")))
                    if part
                )
                caption_hint = max(
                    (_match(value, caption) for value in planner_values), default=0.0
                )
                candidates.append(
                    {
                        "record_index": int(record_index),
                        "image_index": int(image_index),
                        "image_key": self._image_key(image, record_index, image_index),
                        "img_id": str(image.get("img_id", "") or ""),
                        "path": str(image.get("path", "") or ""),
                        "parent_score": float(final_scores[record_index]),
                        "record_hint_score": float(hint_scores[record_index]),
                        "caption_hint_score": float(caption_hint),
                        "score": float(final_scores[record_index] + 0.05 * caption_hint),
                    }
                )
        candidate_count = len(candidates)
        if budget <= 0:
            return [], budget, intent, candidate_count

        if plan["result_intent"] in {"multiple", "all_relevant"} and active_hints:
            matched = [candidate for candidate in candidates if candidate["record_hint_score"] > 0]
            if matched:
                candidates = matched
        candidates.sort(
            key=lambda item: (
                item["score"],
                item["record_hint_score"],
                -item["record_index"],
                -item["image_index"],
            ),
            reverse=True,
        )
        selected: List[Dict[str, Any]] = []
        seen = set()
        for candidate in candidates:
            if candidate["image_key"] in seen:
                continue
            seen.add(candidate["image_key"])
            selected.append(candidate)
            if len(selected) >= budget:
                break
        return selected, budget, intent, candidate_count

    def __call__(
        self,
        query: Any,
        topk: Any = "config",
        with_score: bool = False,
        sort: bool = True,
        context: str = "answer_read",
    ):
        if self._context_mode(context) != PLANNER_GME_MODE:
            result = super().__call__(query, topk=topk, with_score=with_score, sort=sort)
            self.last_retrieval.update(
                {
                    "retrieval_mode": ORIGINAL_GME_MODE,
                    "planner_plan": None,
                    "selected_images": [],
                }
            )
            return result

        started = time.perf_counter()
        if self.tensorstore is None or self.tensorstore.size(0) == 0:
            empty = torch.tensor([], dtype=torch.long)
            self.last_retrieval = {
                "requested_topk": topk,
                "sort": bool(sort),
                "bank_size": 0,
                "scores": [],
                "indices": [],
                "latency_seconds": time.perf_counter() - started,
                "retrieval_mode": PLANNER_GME_MODE,
                "selected_images": [],
            }
            return (torch.tensor([]), empty) if with_score else empty

        plan, planner_state = self._make_plan(query)
        # The base ranking is exactly the original query and original GME code.
        base_scores_tensor, base_indices_tensor = super().__call__(
            query, topk=False, with_score=True, sort=True
        )
        base_indices = [int(value) for value in base_indices_tensor.detach().cpu().tolist()]
        base_scores = [float(value) for value in base_scores_tensor.detach().cpu().tolist()]
        base_score_by_index = dict(zip(base_indices, base_scores))
        base_rank = {index: rank for rank, index in enumerate(base_indices)}

        metadata_weight = max(0.0, min(0.5, float(_cfg(self.config, "metadata_weight", 0.15))))
        hint_scores: Dict[int, float] = {}
        hint_breakdowns: Dict[int, Dict[str, float]] = {}
        final_score_by_index: Dict[int, float] = {}
        for index in base_indices:
            record = self._records[index] if index < len(self._records) else {}
            hint, breakdown = self._hint_score(record, plan)
            hint_scores[index] = hint
            hint_breakdowns[index] = breakdown
            final_score_by_index[index] = base_score_by_index[index] + metadata_weight * hint

        reranked_indices = sorted(
            base_indices,
            key=lambda index: (final_score_by_index[index], -base_rank[index]),
            reverse=True,
        )
        selected_images, image_budget, image_intent, image_candidate_count = self._select_images(
            query, plan, reranked_indices, final_score_by_index, hint_scores
        )
        bank_size = len(base_indices)
        k = self._resolved_topk(topk, int(self.config.topk), bank_size)
        final_indices: List[int] = []
        for image in selected_images:
            parent = int(image["record_index"])
            if parent not in final_indices:
                final_indices.append(parent)
        for index in reranked_indices:
            if index not in final_indices:
                final_indices.append(index)
            if len(final_indices) >= k:
                break
        final_indices = final_indices[:k]
        final_scores = [final_score_by_index[index] for index in final_indices]

        self.last_retrieval = {
            "requested_topk": topk,
            "sort": bool(sort),
            "bank_size": bank_size,
            "scores": final_scores,
            "indices": final_indices,
            "latency_seconds": time.perf_counter() - started,
            "retrieval_mode": PLANNER_GME_MODE,
            "base_record_indices": base_indices[:k],
            "base_record_scores": base_scores[:k],
            "planner_plan": plan,
            "planner_raw_output": planner_state["raw_output"],
            "planner_fallback": planner_state["fallback"],
            "planner_error": planner_state["error"],
            "planner_cached": planner_state["cached"],
            "planner_latency_seconds": planner_state["latency_seconds"],
            "metadata_weight": metadata_weight,
            "metadata_scores": [
                {
                    "record_index": index,
                    "hint_score": hint_scores[index],
                    "field_scores": hint_breakdowns[index],
                }
                for index in final_indices
            ],
            "image_candidate_count": image_candidate_count,
            "image_budget": image_budget,
            "image_safety_cap": max(0, int(_cfg(self.config, "safety_max_images", 5))),
            "image_intent": image_intent,
            "selected_images": selected_images,
        }

        device = base_scores_tensor.device
        indices_tensor = torch.tensor(final_indices, dtype=torch.long, device=device)
        scores_tensor = torch.tensor(final_scores, dtype=base_scores_tensor.dtype, device=device)
        return (scores_tensor, indices_tensor) if with_score else indices_tensor

    def _selected_image_indices(self) -> Dict[int, set]:
        selected: Dict[int, set] = {}
        for image in self.last_retrieval.get("selected_images", []):
            selected.setdefault(int(image["record_index"]), set()).add(
                int(image["image_index"])
            )
        return selected

    def _project_record(
        self, record: Dict[str, Any], record_index: int, context: str
    ) -> Dict[str, Any]:
        projected = copy.deepcopy(record)
        if self._context_mode(context) != PLANNER_GME_MODE:
            return projected
        keep = self._selected_image_indices().get(record_index, set())
        source = self._records[record_index] if record_index < len(self._records) else record
        projected_images = [
            copy.deepcopy(image)
            for image_index, image in enumerate(_images(source))
            if image_index in keep
        ]
        projected["images"] = projected_images
        projected["image"] = _primary_image(projected_images)
        return projected

    def select_records(
        self,
        query: Any,
        records: Sequence[Dict[str, Any]],
        topk: Any = "config",
        context: str = "answer_read",
    ) -> List[Dict[str, Any]]:
        indices = self(query, topk=topk, context=context)
        index_list = [int(value) for value in indices.detach().cpu().tolist()]
        return [
            self._project_record(records[index], index, context)
            for index in index_list
            if 0 <= index < len(records)
        ]

    def project_annotated_records(
        self, records: Sequence[Dict[str, Any]], context: str
    ) -> List[Dict[str, Any]]:
        output = []
        for record in records:
            index = record.get("_record_index", record.get("_mid"))
            if index is None:
                output.append(copy.deepcopy(record))
            else:
                output.append(self._project_record(record, int(index), context))
        return output


__all__ = ["ORIGINAL_GME_MODE", "PLANNER_GME_MODE", "PlannerGMERetrieval"]
