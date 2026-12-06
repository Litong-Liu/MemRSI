"""Shadow-only multi-way retrieval over the existing memory-bank schema.

``hybrid_gme`` is deliberately isolated from the legacy retriever.  In the
first stage it calls :class:`MultiModalRetrieval` for the exact returned
records, scores two additional routes for observation, and records those
rankings in ``last_retrieval``.  It does not fuse rankings, remove images, or
change stored records yet.
"""

from __future__ import annotations

import copy
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from memengine.function.MultiModalRetrieval import MultiModalRetrieval
from memengine.function.PlannerGMERetrieval import (
    ORIGINAL_GME_MODE,
    PlannerGMERetrieval,
    _BASIS,
    _IMPORTANCE,
    _PLANNER_FIELDS,
    _cfg,
    _images,
    _match,
    _normalize,
    _text,
)


HYBRID_GME_MODE = "hybrid_gme"
HYBRID_STAGE = "shadow"

_ROUTE_WEIGHTS = {
    "gme": 0.65,
    "structured": 0.25,
    "lexical": 0.10,
}
_STRUCTURED_FIELD_WEIGHTS = {
    "subject": 0.35,
    "participants": 0.25,
    "topic": 0.25,
    "event": 0.15,
}
_TEMPORAL_RELATIONS = {
    "none",
    "at",
    "before",
    "after",
    "between",
    "earliest",
    "latest",
}
_GENERIC_ENTITY_VALUES = {
    "animal",
    "assistant",
    "dog",
    "dog breed",
    "dog in picture",
    "dog in the picture",
    "image",
    "person",
    "picture",
    "photo",
    "user",
}
_LEXICAL_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "please",
    "search",
    "show",
    "shows",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "which",
    "who",
    "with",
}
_TOKEN_PATTERN = re.compile(r"[\w]+(?:[:.-][\w]+)*", flags=re.UNICODE)
_ISO_DATE_PATTERN = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b")


def _unique_text(values: Iterable[Any]) -> List[str]:
    output: List[str] = []
    seen = set()
    for value in values:
        value = _text(value)
        normalized = _normalize(value)
        if value and normalized not in seen:
            seen.add(normalized)
            output.append(value)
    return output


def _term_tokens(value: Any) -> List[str]:
    return [
        token
        for token in _TOKEN_PATTERN.findall(_normalize(value))
        if len(token) > 1 and token not in _LEXICAL_STOPWORDS
    ]


def _stable_ranking(scores: Sequence[float]) -> List[int]:
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))


class HybridGMERetrieval(PlannerGMERetrieval):
    """Compute three retrieval routes while returning untouched original GME."""

    def __init__(self, config: Any) -> None:
        try:
            super().__init__(config)
        except RuntimeError as exc:
            if str(exc).startswith("planner_gme requires GMEEncoder"):
                raise RuntimeError(
                    "hybrid_gme requires GMEEncoder; CLIP is not supported in "
                    "the new experimental mode"
                ) from exc
            raise
        self._hybrid_plan_cache: Dict[str, Tuple[Dict[str, Any], str]] = {}
        prompt_path = Path(__file__).with_name(
            "hybrid_retrieval_planner_system_prompt.txt"
        )
        self._hybrid_system_prompt = prompt_path.read_text(encoding="utf-8").strip()

    def _fallback_hybrid_plan(self, query: Any) -> Dict[str, Any]:
        plan = super()._fallback_plan(query)
        plan["temporal"] = {
            "relation": "none",
            "values": [],
            "importance": "none",
            "basis": "none",
        }
        return plan

    @staticmethod
    def _validate_hybrid_plan(value: Dict[str, Any]) -> Dict[str, Any]:
        allowed = {
            "semantic_query",
            "target_modality",
            "result_intent",
            "metadata",
            "temporal",
            "selection_confidence",
        }
        unexpected = set(value) - allowed
        if unexpected:
            raise ValueError(f"unexpected hybrid planner fields: {sorted(unexpected)}")

        base_value = {key: value.get(key) for key in allowed if key != "temporal"}
        plan = PlannerGMERetrieval._validate_plan(base_value)

        temporal = value.get("temporal")
        if not isinstance(temporal, dict):
            raise ValueError("temporal must be an object")
        unexpected_temporal = set(temporal) - {
            "relation",
            "values",
            "importance",
            "basis",
        }
        if unexpected_temporal:
            raise ValueError(
                f"unexpected temporal fields: {sorted(unexpected_temporal)}"
            )
        relation = temporal.get("relation")
        values = temporal.get("values")
        importance = temporal.get("importance")
        basis = temporal.get("basis")
        if relation not in _TEMPORAL_RELATIONS:
            raise ValueError("invalid temporal relation")
        if not isinstance(values, list) or len(values) > 4:
            raise ValueError("temporal.values must be a list of at most 4")
        values = [str(entry).strip() for entry in values if str(entry).strip()]
        if importance not in _IMPORTANCE or basis not in _BASIS:
            raise ValueError("invalid temporal importance/basis")
        if relation == "none":
            if values or importance != "none" or basis != "none":
                raise ValueError(
                    "temporal relation none requires empty values and none labels"
                )
        else:
            if importance == "none" or basis == "none":
                raise ValueError("active temporal relation requires active labels")
            if relation in {"at", "before", "after", "between"} and not values:
                raise ValueError(
                    f"temporal relation {relation} requires at least one value"
                )
            if relation == "between" and len(values) < 2:
                raise ValueError("temporal relation between requires two values")
        plan["temporal"] = {
            "relation": relation,
            "values": values,
            "importance": importance,
            "basis": basis,
        }
        return plan

    def _make_hybrid_plan(
        self, query: Any
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        payload = self._query_payload(query)
        max_chars = max(1, int(_cfg(self.config, "planner_query_max_chars", 6000)))
        payload["user_query"] = payload["user_query"][:max_chars]
        payload["query_image_caption"] = payload["query_image_caption"][:2000]
        cache_key = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        started = time.perf_counter()
        cached = self._hybrid_plan_cache.get(cache_key)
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
            original_prompt = self._planner_system_prompt
            try:
                self._planner_system_prompt = self._hybrid_system_prompt
                raw = self._planner_request(payload)
                plan = self._validate_hybrid_plan(self._extract_json(raw))
                self._hybrid_plan_cache[cache_key] = (copy.deepcopy(plan), raw)
                return plan, {
                    "raw_output": raw,
                    "fallback": False,
                    "error": None,
                    "cached": False,
                    "latency_seconds": time.perf_counter() - started,
                }
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            finally:
                self._planner_system_prompt = original_prompt

        if bool(_cfg(self.config, "planner_required", False)):
            raise RuntimeError(f"hybrid retrieval planner failed validation: {error}")
        return self._fallback_hybrid_plan(query), {
            "raw_output": raw,
            "fallback": True,
            "error": error,
            "cached": False,
            "latency_seconds": time.perf_counter() - started,
        }

    @staticmethod
    def _metadata(record: Dict[str, Any]) -> Dict[str, Any]:
        value = record.get("metadata")
        return value if isinstance(value, dict) else {}

    @classmethod
    def _strict_metadata_values(
        cls, record: Dict[str, Any], field: str
    ) -> List[str]:
        metadata = cls._metadata(record)
        mapping = {
            "subject": ("main_subject", "subject"),
            "participants": ("participants",),
            "topic": ("topic", "retrieval_keywords"),
            "event": ("event", "previous_state", "retrieval_keywords"),
        }
        values: List[Any] = []
        for key in mapping[field]:
            value = metadata.get(key)
            if isinstance(value, (list, tuple, set)):
                values.extend(value)
            elif value is not None:
                values.append(value)
        return _unique_text(values)

    @classmethod
    def _session_keys(cls, record: Dict[str, Any]) -> List[str]:
        metadata = cls._metadata(record)
        values: List[Any] = [
            metadata.get("session_id"),
            metadata.get("dialogue_id"),
            metadata.get("source_dialogue_ids"),
            record.get("dialogue_id"),
            record.get("merged_dialogue_ids"),
            record.get("_merged_from_dialogue_ids"),
        ]
        keys: List[str] = []
        for value in values:
            candidates = value if isinstance(value, (list, tuple, set)) else [value]
            for candidate in candidates:
                candidate = str(candidate or "").strip()
                if not candidate:
                    continue
                key = candidate.split(":", 1)[0].strip()
                if key and key not in keys:
                    keys.append(key)
        return keys

    @classmethod
    def _record_document(cls, record: Dict[str, Any]) -> str:
        metadata = cls._metadata(record)
        parts: List[Any] = [
            record.get("text"),
            record.get("timestamp"),
            record.get("dialogue_id"),
            record.get("merged_dialogue_ids"),
            record.get("_merged_from_dialogue_ids"),
        ]
        for image in _images(record):
            parts.extend(
                (
                    image.get("img_id"),
                    image.get("caption"),
                    image.get("description"),
                    image.get("source_dialogue_id"),
                    image.get("timestamp"),
                )
            )
        for key in (
            "session_id",
            "dialogue_id",
            "source_dialogue_ids",
            "source_image_ids",
            "main_subject",
            "subject",
            "participants",
            "topic",
            "event",
            "previous_state",
            "retrieval_keywords",
            "timestamp",
        ):
            parts.append(metadata.get(key))
        return "\n".join(part for part in (_text(item) for item in parts) if part)

    @staticmethod
    def _query_document(query: Any, plan: Dict[str, Any]) -> str:
        payload = PlannerGMERetrieval._query_payload(query)
        parts: List[Any] = [
            payload["user_query"],
            payload["query_image_caption"],
            plan["semantic_query"],
        ]
        for field in _PLANNER_FIELDS:
            parts.extend(plan["metadata"][field]["values"])
        parts.extend(plan["temporal"]["values"])
        return "\n".join(part for part in (_text(item) for item in parts) if part)

    @staticmethod
    def _bm25_scores(
        documents: Sequence[str], query_text: str
    ) -> Tuple[List[float], List[float], List[str]]:
        document_tokens = [_term_tokens(document) for document in documents]
        query_tokens = _term_tokens(query_text)
        if not documents or not query_tokens:
            zeros = [0.0] * len(documents)
            return zeros, zeros, query_tokens

        document_frequencies: Counter = Counter()
        for tokens in document_tokens:
            document_frequencies.update(set(tokens))
        query_frequencies = Counter(query_tokens)
        lengths = [len(tokens) for tokens in document_tokens]
        average_length = sum(lengths) / max(1, len(lengths))
        k1 = 1.2
        b = 0.75
        raw_scores: List[float] = []
        bank_size = len(documents)
        for tokens, length in zip(document_tokens, lengths):
            frequencies = Counter(tokens)
            score = 0.0
            for term, query_frequency in query_frequencies.items():
                frequency = frequencies.get(term, 0)
                if frequency <= 0:
                    continue
                document_frequency = document_frequencies[term]
                inverse_document_frequency = math.log(
                    1.0
                    + (bank_size - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = frequency + k1 * (
                    1.0 - b + b * length / max(1.0, average_length)
                )
                score += (
                    inverse_document_frequency
                    * frequency
                    * (k1 + 1.0)
                    / denominator
                    * (1.0 + math.log(max(1, query_frequency)))
                )
            raw_scores.append(float(score))

        maximum = max(raw_scores, default=0.0)
        normalized = [
            score / maximum if maximum > 0 else 0.0 for score in raw_scores
        ]
        return raw_scores, normalized, query_tokens

    @staticmethod
    def _specific_entity_values(plan: Dict[str, Any], field: str) -> List[str]:
        values = []
        for value in plan["metadata"][field]["values"]:
            normalized = _normalize(value)
            if (
                normalized
                and normalized not in _GENERIC_ENTITY_VALUES
                and not normalized.startswith("dog in ")
            ):
                values.append(value)
        return _unique_text(values)

    @classmethod
    def _session_anchor_scores(
        cls,
        records: Sequence[Dict[str, Any]],
        documents: Sequence[str],
        values: Sequence[str],
    ) -> Tuple[List[float], Dict[str, float]]:
        if not values:
            return [0.0] * len(records), {}
        session_strengths: Dict[str, float] = defaultdict(float)
        for record, document in zip(records, documents):
            match_score = max(
                (_match(value, document) for value in values),
                default=0.0,
            )
            if match_score <= 0:
                continue
            for session_key in cls._session_keys(record):
                session_strengths[session_key] += match_score
        maximum = max(session_strengths.values(), default=0.0)
        if maximum <= 0:
            return [0.0] * len(records), {}
        normalized_strengths = {
            key: value / maximum for key, value in session_strengths.items()
        }
        scores = [
            max(
                (normalized_strengths.get(key, 0.0) for key in cls._session_keys(record)),
                default=0.0,
            )
            for record in records
        ]
        return scores, normalized_strengths

    @classmethod
    def _record_timestamp(cls, record: Dict[str, Any]) -> Optional[float]:
        metadata = cls._metadata(record)
        candidates = (
            metadata.get("timestamp"),
            metadata.get("date"),
            metadata.get("event_time"),
            record.get("timestamp"),
        )
        for candidate in candidates:
            value = str(candidate or "").strip()
            if not value:
                continue
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
            except (TypeError, ValueError, OverflowError):
                match = _ISO_DATE_PATTERN.search(value)
                if match:
                    try:
                        return datetime.strptime(match.group(0), "%Y-%m-%d").timestamp()
                    except ValueError:
                        pass
        return None

    @staticmethod
    def _temporal_targets(values: Sequence[str]) -> List[float]:
        targets: List[float] = []
        for value in values:
            try:
                targets.append(
                    datetime.fromisoformat(
                        str(value).strip().replace("Z", "+00:00")
                    ).timestamp()
                )
                continue
            except (TypeError, ValueError, OverflowError):
                pass
            match = _ISO_DATE_PATTERN.search(str(value))
            if match:
                try:
                    targets.append(
                        datetime.strptime(match.group(0), "%Y-%m-%d").timestamp()
                    )
                except ValueError:
                    pass
        return targets

    @classmethod
    def _temporal_scores(
        cls,
        records: Sequence[Dict[str, Any]],
        temporal: Dict[str, Any],
        relevance_scores: Sequence[float],
    ) -> List[float]:
        relation = temporal["relation"]
        timestamps = [cls._record_timestamp(record) for record in records]
        if relation == "none" or not any(value is not None for value in timestamps):
            return [0.0] * len(records)

        # Time refines already relevant candidates; it is never a stand-alone
        # route that can make an unrelated record relevant.
        relevance_threshold = max(0.05, 0.25 * max(relevance_scores, default=0.0))
        eligible = [
            index
            for index, (timestamp, relevance) in enumerate(
                zip(timestamps, relevance_scores)
            )
            if timestamp is not None and relevance >= relevance_threshold
        ]
        if not eligible:
            return [0.0] * len(records)
        scores = [0.0] * len(records)
        eligible_times = [timestamps[index] for index in eligible]
        minimum = min(eligible_times)
        maximum = max(eligible_times)
        span = max(1.0, maximum - minimum)
        targets = cls._temporal_targets(temporal["values"])
        for index in eligible:
            timestamp = timestamps[index]
            if relation == "latest":
                scores[index] = (timestamp - minimum) / span
            elif relation == "earliest":
                scores[index] = (maximum - timestamp) / span
            elif relation == "at" and targets:
                scores[index] = max(
                    0.0,
                    1.0 - min(abs(timestamp - target) for target in targets) / span,
                )
            elif relation == "before" and targets:
                scores[index] = float(timestamp < targets[0])
            elif relation == "after" and targets:
                scores[index] = float(timestamp > targets[0])
            elif relation == "between" and len(targets) >= 2:
                lower, upper = sorted(targets[:2])
                scores[index] = float(lower <= timestamp <= upper)
        return scores

    @classmethod
    def _structured_scores(
        cls,
        records: Sequence[Dict[str, Any]],
        documents: Sequence[str],
        plan: Dict[str, Any],
        lexical_scores: Sequence[float],
    ) -> Tuple[List[float], List[Dict[str, float]], Dict[str, Any]]:
        subject_values = cls._specific_entity_values(plan, "subject")
        participant_values = cls._specific_entity_values(plan, "participants")
        subject_session, subject_sessions = cls._session_anchor_scores(
            records, documents, subject_values
        )
        participant_session, participant_sessions = cls._session_anchor_scores(
            records, documents, participant_values
        )

        base_scores: List[float] = []
        details: List[Dict[str, float]] = []
        for index, record in enumerate(records):
            numerator = 0.0
            denominator = 0.0
            components: Dict[str, float] = {}
            for field in _PLANNER_FIELDS:
                spec = plan["metadata"][field]
                factor = (
                    _STRUCTURED_FIELD_WEIGHTS[field]
                    * _IMPORTANCE[spec["importance"]]
                    * _BASIS[spec["basis"]]
                )
                candidates = cls._strict_metadata_values(record, field)
                direct = max(
                    (
                        _match(value, candidate)
                        for value in spec["values"]
                        for candidate in candidates
                    ),
                    default=0.0,
                )
                session = 0.0
                if field == "subject":
                    session = subject_session[index]
                elif field == "participants":
                    session = participant_session[index]
                score = max(direct, session)
                components[f"{field}_direct"] = float(direct)
                components[f"{field}_session"] = float(session)
                components[field] = float(score)
                if factor > 0:
                    numerator += factor * score
                    denominator += factor
            base = numerator / denominator if denominator else 0.0
            components["metadata_relevance"] = float(base)
            base_scores.append(float(base))
            details.append(components)

        relevance = [
            max(base, lexical)
            for base, lexical in zip(base_scores, lexical_scores)
        ]
        temporal_scores = cls._temporal_scores(
            records, plan["temporal"], relevance
        )
        temporal_factor = (
            _IMPORTANCE[plan["temporal"]["importance"]]
            * _BASIS[plan["temporal"]["basis"]]
        )
        final_scores: List[float] = []
        for index, base in enumerate(base_scores):
            if temporal_factor > 0:
                score = (base + 0.20 * temporal_factor * temporal_scores[index]) / (
                    1.0 + 0.20 * temporal_factor
                )
            else:
                score = base
            details[index]["temporal"] = float(temporal_scores[index])
            details[index]["score"] = float(score)
            final_scores.append(float(score))
        return final_scores, details, {
            "subject_values": subject_values,
            "participant_values": participant_values,
            "subject_session_strengths": subject_sessions,
            "participant_session_strengths": participant_sessions,
            "temporal": copy.deepcopy(plan["temporal"]),
        }

    @staticmethod
    def _top_route(
        indices: Sequence[int],
        scores: Sequence[float],
        depth: int,
        details: Optional[Sequence[Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        selected = list(indices[:depth])
        output: Dict[str, Any] = {
            "indices": [int(index) for index in selected],
            "scores": [float(scores[index]) for index in selected],
        }
        if details is not None:
            output["details"] = [
                {"record_index": int(index), **details[index]} for index in selected
            ]
        return output

    def __call__(
        self,
        query: Any,
        topk: Any = "config",
        with_score: bool = False,
        sort: bool = True,
        context: str = "answer_read",
    ):
        mode = self._context_mode(context)
        if mode != HYBRID_GME_MODE:
            return super().__call__(
                query,
                topk=topk,
                with_score=with_score,
                sort=sort,
                context=context,
            )

        started = time.perf_counter()
        # This is the only call that determines returned records. Calling the
        # original class explicitly prevents subclass reranking from entering
        # the shadow-stage output path.
        result = MultiModalRetrieval.__call__(
            self, query, topk=topk, with_score=with_score, sort=sort
        )
        original_state = copy.deepcopy(self.last_retrieval)
        original_indices = [
            int(index) for index in original_state.get("indices", [])
        ]
        original_scores = [
            float(score) for score in original_state.get("scores", [])
        ]

        if not self._records:
            original_state.update(
                {
                    "retrieval_mode": HYBRID_GME_MODE,
                    "hybrid_stage": HYBRID_STAGE,
                    "hybrid_output_source": ORIGINAL_GME_MODE,
                    "hybrid_output_preserved": True,
                    "planner_plan": None,
                    "selected_images": [],
                    "shadow_routes": {
                        "gme": {"indices": [], "scores": []},
                        "structured": {"indices": [], "scores": []},
                        "lexical": {"indices": [], "scores": []},
                    },
                    "latency_seconds": time.perf_counter() - started,
                }
            )
            self.last_retrieval = original_state
            return result

        plan, planner_state = self._make_hybrid_plan(query)
        documents = [
            self._record_document(record if isinstance(record, dict) else {})
            for record in self._records
        ]
        lexical_raw, lexical_scores, lexical_terms = self._bm25_scores(
            documents, self._query_document(query, plan)
        )
        structured_scores, structured_details, structured_analysis = (
            self._structured_scores(
                [
                    record if isinstance(record, dict) else {}
                    for record in self._records
                ],
                documents,
                plan,
                lexical_scores,
            )
        )
        structured_indices = _stable_ranking(structured_scores)
        lexical_indices = _stable_ranking(lexical_scores)
        trace_depth = min(
            len(self._records),
            max(1, int(_cfg(self.config, "hybrid_trace_topk", 20))),
        )
        weights = {
            "gme": float(_cfg(self.config, "hybrid_gme_weight", _ROUTE_WEIGHTS["gme"])),
            "structured": float(
                _cfg(
                    self.config,
                    "hybrid_structured_weight",
                    _ROUTE_WEIGHTS["structured"],
                )
            ),
            "lexical": float(
                _cfg(
                    self.config,
                    "hybrid_lexical_weight",
                    _ROUTE_WEIGHTS["lexical"],
                )
            ),
        }
        original_state.update(
            {
                "retrieval_mode": HYBRID_GME_MODE,
                "hybrid_stage": HYBRID_STAGE,
                "hybrid_output_source": ORIGINAL_GME_MODE,
                "hybrid_output_preserved": True,
                "hybrid_weights": weights,
                "hybrid_weights_active": False,
                "base_record_indices": original_indices,
                "base_record_scores": original_scores,
                "planner_plan": plan,
                "planner_raw_output": planner_state["raw_output"],
                "planner_fallback": planner_state["fallback"],
                "planner_error": planner_state["error"],
                "planner_cached": planner_state["cached"],
                "planner_latency_seconds": planner_state["latency_seconds"],
                "structured_analysis": structured_analysis,
                "lexical_query_terms": lexical_terms,
                "shadow_routes": {
                    "gme": {
                        "indices": original_indices,
                        "scores": original_scores,
                        "coverage": "original_return_depth",
                    },
                    "structured": self._top_route(
                        structured_indices,
                        structured_scores,
                        trace_depth,
                        structured_details,
                    ),
                    "lexical": {
                        **self._top_route(
                            lexical_indices,
                            lexical_scores,
                            trace_depth,
                        ),
                        "raw_scores": [
                            float(lexical_raw[index])
                            for index in lexical_indices[:trace_depth]
                        ],
                    },
                },
                # Shadow mode delivers the original full records/images.
                "image_candidate_count": None,
                "image_budget": None,
                "image_intent": None,
                "selected_images": [],
                "gme_latency_seconds": original_state.get("latency_seconds"),
                "latency_seconds": time.perf_counter() - started,
            }
        )
        self.last_retrieval = original_state
        return result


__all__ = ["HYBRID_GME_MODE", "HYBRID_STAGE", "HybridGMERetrieval"]
