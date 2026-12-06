"""Strict, provider-independent evaluation for baseline prediction JSONL files.

Prediction files are append-only and contain one canonical row per test QA.  A
file is not scoreable until every ``(dataset, method, model_id)`` run has exact
coverage of the QA keys exposed by its :class:`LoadedDataset`.  This prevents a
partial or failed run from quietly acquiring a smaller denominator.

The lexical metrics intentionally match the repository's deployed evaluator:
lower-casing, article/``and`` and punctuation removal (while preserving decimal
points and underscores), followed by NLTK Porter stemming for multiset token
F1.  Exact match compares the normalized, unstemmed strings.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import json
import math
import os
import re
import string
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

from nltk.stem import PorterStemmer

from .datasets import LoadedDataset, load_dataset


PREDICTION_SCHEMA_VERSION = 1
SUMMARY_SCHEMA_VERSION = 1
DEFAULT_RUBRIC_PATH = (
    Path(__file__).resolve().parents[1] / "memengine" / "evaluate" / "llm_judge.txt"
)

_PREDICTION_REQUIRED_FIELDS = frozenset(
    {
        "schema_version",
        "dataset",
        "data_name",
        "qa_index",
        "qa_key",
        "method",
        "model_id",
        "status",
        "question",
        "gold_answer",
        "category",
        "system_answer",
        "context_hash",
        "generation",
    }
)
_GENERATION_ALLOWED_FIELDS = frozenset(
    {
        "usage",
        "stop_reason",
        "resolved_model_id",
        "latency",
        "attempts",
        "request_id",
    }
)
_CHOICE_RE = re.compile(r"[A-Fa-f]")
_VALID_VERDICTS = frozenset({0.0, 0.25, 0.5, 0.75, 1.0})
_PORTER = PorterStemmer()

class EvaluationError(RuntimeError):
    """Base class for a fail-closed evaluation error."""


class PredictionAuditError(EvaluationError):
    """The prediction JSONL is malformed, partial, duplicated, or off-registry."""


class JudgeEvaluationError(EvaluationError):
    """At least one requested judgment is missing or invalid."""


@dataclass(frozen=True, slots=True)
class Prediction:
    schema_version: int
    dataset: str
    data_name: str
    qa_index: int
    qa_key: str
    method: str
    model_id: str
    question: str
    gold_answer: str
    category: str
    system_answer: str
    context_hash: str
    generation: Mapping[str, Any]
    line_number: int


@dataclass(frozen=True, slots=True)
class JudgeRequest:
    """Public information supplied to a provider-specific judge callback."""

    dataset: str
    qa_key: str
    question: str
    gold_answer: str
    system_answer: str
    prompt: str
    judge_model: str
    judge_config: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class JudgeVerdict:
    """Persistable judge output; hidden reasoning has no representation here."""

    verdict: float
    reason: str


@runtime_checkable
class JudgeCallback(Protocol):
    """Provider-neutral judge call shape.

    Implementations may call Bedrock, an OpenAI-compatible endpoint, or a test
    fake.  They must return a public verdict and short reason, never hidden
    model reasoning.
    """

    def __call__(self, request: JudgeRequest) -> JudgeVerdict | Mapping[str, Any] | None:
        ...


@dataclass(frozen=True, slots=True)
class _ExpectedQA:
    dataset: str
    data_name: str
    qa_index: int
    qa_key: str
    question: str
    answer: str
    category: str


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_json(value: Any, *, label: str) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise JudgeEvaluationError(f"{label} must be finite JSON data: {exc}") from exc


def _config_hash(config: Mapping[str, Any]) -> str:
    if not isinstance(config, Mapping):
        raise JudgeEvaluationError("judge_config must be a mapping")
    return _sha256_text(_canonical_json(dict(config), label="judge_config"))


def build_judge_cache_key(
    *,
    judge_model: str,
    rubric_hash: str,
    question: str,
    gold_answer: str,
    system_answer: str,
    judge_config: Mapping[str, Any],
) -> str:
    """Return a content-addressed key containing every judge input dimension."""

    identity = _judge_identity(
        judge_model=judge_model,
        rubric_hash=rubric_hash,
        question=question,
        gold_answer=gold_answer,
        system_answer=system_answer,
        judge_config=judge_config,
    )
    return _sha256_text(_canonical_json(identity, label="judge cache identity"))


def _judge_identity(
    *,
    judge_model: str,
    rubric_hash: str,
    question: str,
    gold_answer: str,
    system_answer: str,
    judge_config: Mapping[str, Any],
) -> dict[str, str]:
    if not isinstance(judge_model, str) or not judge_model.strip():
        raise JudgeEvaluationError("judge_model must be a non-empty string")
    if not isinstance(rubric_hash, str) or not rubric_hash:
        raise JudgeEvaluationError("rubric_hash must be a non-empty string")
    return {
        "judge_model": judge_model,
        "rubric_hash": rubric_hash,
        "question_hash": _sha256_text(str(question)),
        "gold_answer_hash": _sha256_text(str(gold_answer)),
        "system_answer_hash": _sha256_text(str(system_answer)),
        "judge_config_hash": _config_hash(judge_config),
    }


def normalize_answer(value: Any) -> str:
    """Apply the repository evaluator's universal answer normalization."""

    text = str(value).lower()
    dot_placeholder = "DOTPLACEHOLDER"
    underscore_placeholder = "UNDERSCOREPLACEHOLDER"
    text = re.sub(r"(?<=\d)\.(?=\d)", dot_placeholder, text)
    text = text.replace("_", underscore_placeholder)
    text = re.sub(r"\b(a|an|the|and)\b", " ", text)
    punctuation = set(string.punctuation)
    text = "".join(char if char not in punctuation else " " for char in text)
    text = text.replace(dot_placeholder, ".")
    text = text.replace(underscore_placeholder, "_")
    return " ".join(text.split())


def exact_match(prediction: Any, ground_truth: Any) -> float:
    """Normalized exact match as a numeric metric."""

    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def token_f1(prediction: Any, ground_truth: Any) -> float:
    """Porter-stemmed multiset token F1 used by repository training/eval."""

    prediction_tokens = [_PORTER.stem(token) for token in normalize_answer(prediction).split()]
    ground_truth_tokens = [
        _PORTER.stem(token) for token in normalize_answer(ground_truth).split()
    ]
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall)


def extract_choice_letter(answer: Any) -> str | None:
    """Extract only a bare, single A--F answer.

    Explanations, punctuation, markup, multiple letters, and empty answers are
    deliberately invalid rather than being searched for a convenient letter.
    """

    if not isinstance(answer, str):
        return None
    stripped = answer.strip()
    if not _CHOICE_RE.fullmatch(stripped):
        return None
    return stripped.upper()


def choice_letter_accuracy(prediction: Any, ground_truth: Any) -> float:
    predicted = extract_choice_letter(prediction)
    expected = extract_choice_letter(ground_truth)
    return float(predicted is not None and expected is not None and predicted == expected)


def _attribute(obj: Any, names: Sequence[str], *, label: str) -> Any:
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    raise PredictionAuditError(f"registry QA lacks {label} ({'/'.join(names)})")


def _expected_registry(
    datasets: LoadedDataset | Mapping[str, LoadedDataset],
) -> tuple[dict[str, dict[str, _ExpectedQA]], dict[str, int]]:
    values: Iterable[LoadedDataset]
    if isinstance(datasets, Mapping):
        values = datasets.values()
    else:
        values = (datasets,)

    expected: dict[str, dict[str, _ExpectedQA]] = {}
    counts: dict[str, int] = {}
    for loaded in values:
        spec = _attribute(loaded, ("spec",), label="dataset spec")
        dataset = str(_attribute(spec, ("name",), label="dataset name"))
        if not dataset or dataset in expected:
            raise PredictionAuditError(f"duplicate or empty loaded dataset name {dataset!r}")
        qas = tuple(_attribute(loaded, ("qas",), label="test QAs"))
        declared = getattr(getattr(spec, "expected", None), "qas", len(qas))
        if len(qas) != declared:
            raise PredictionAuditError(
                f"{dataset}: LoadedDataset has {len(qas)} QAs but registry declares {declared}"
            )
        by_key: dict[str, _ExpectedQA] = {}
        for qa in qas:
            qa_key = str(_attribute(qa, ("qa_key", "key"), label="QA key"))
            expected_qa = _ExpectedQA(
                dataset=dataset,
                data_name=str(_attribute(qa, ("data_name",), label="data_name")),
                qa_index=int(_attribute(qa, ("qa_index",), label="qa_index")),
                qa_key=qa_key,
                question=str(_attribute(qa, ("question",), label="question")),
                answer=str(_attribute(qa, ("answer", "gold_answer"), label="answer")),
                category=str(_attribute(qa, ("category",), label="category")),
            )
            if not qa_key or qa_key in by_key:
                raise PredictionAuditError(
                    f"{dataset}: duplicate or empty registry QA key {qa_key!r}"
                )
            if not expected_qa.answer.strip():
                raise PredictionAuditError(f"{dataset}/{qa_key}: registry gold answer is empty")
            by_key[qa_key] = expected_qa
        expected[dataset] = by_key
        counts[dataset] = len(by_key)
    if not expected:
        raise PredictionAuditError("no LoadedDataset test registry was supplied")
    return expected, counts


def _require_string(row: Mapping[str, Any], field: str, location: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise PredictionAuditError(f"{location}: {field} must be a non-empty string")
    return value


def _validate_generation(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise PredictionAuditError(f"{location}: generation must be an object")
    forbidden = set(value) - _GENERATION_ALLOWED_FIELDS
    if forbidden:
        raise PredictionAuditError(
            f"{location}: generation contains non-public/unknown fields {sorted(forbidden)}"
        )
    usage = value.get("usage")
    if usage is not None:
        if not isinstance(usage, dict) or any(
            not isinstance(key, str)
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
            for key, count in usage.items()
        ):
            raise PredictionAuditError(
                f"{location}: generation.usage must map strings to non-negative integers"
            )
    return MappingProxyType(dict(value))


def read_prediction_jsonl(
    path: os.PathLike[str] | str,
    datasets: LoadedDataset | Mapping[str, LoadedDataset],
    *,
    strict_schema: bool = True,
) -> tuple[Prediction, ...]:
    """Read and completely audit an append-only per-QA prediction file."""

    source = Path(path)
    expected, _ = _expected_registry(datasets)
    if not source.is_file():
        raise PredictionAuditError(f"prediction JSONL does not exist: {source}")

    predictions: list[Prediction] = []
    seen: set[tuple[str, str, str, str]] = set()
    groups: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    seen_datasets: set[str] = set()
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            location = f"{source}:{line_number}"
            if not line.strip():
                raise PredictionAuditError(f"{location}: blank JSONL row")
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError) as exc:
                raise PredictionAuditError(f"{location}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise PredictionAuditError(f"{location}: row must be an object")
            if strict_schema:
                missing_fields = _PREDICTION_REQUIRED_FIELDS - set(row)
                if missing_fields:
                    raise PredictionAuditError(
                        f"{location}: missing canonical fields {sorted(missing_fields)}"
                    )

            schema_version = row.get("schema_version", PREDICTION_SCHEMA_VERSION)
            if (
                not isinstance(schema_version, int)
                or isinstance(schema_version, bool)
                or schema_version != PREDICTION_SCHEMA_VERSION
            ):
                raise PredictionAuditError(
                    f"{location}: schema_version must be {PREDICTION_SCHEMA_VERSION}"
                )
            dataset = _require_string(row, "dataset", location)
            if dataset not in expected:
                raise PredictionAuditError(
                    f"{location}: dataset {dataset!r} is not in the supplied test registry"
                )
            data_name = _require_string(row, "data_name", location)
            qa_index = row.get("qa_index")
            if not isinstance(qa_index, int) or isinstance(qa_index, bool) or qa_index < 0:
                raise PredictionAuditError(f"{location}: qa_index must be a non-negative integer")
            qa_key = _require_string(row, "qa_key", location)
            method = _require_string(row, "method", location)
            model_id = _require_string(row, "model_id", location)
            status = row.get("status")
            if status != "ok":
                raise PredictionAuditError(
                    f"{location}: status must be 'ok', found {status!r}; "
                    "errored rows are not scoreable"
                )
            question = _require_string(row, "question", location)
            gold_field = "gold_answer" if "gold_answer" in row else "original_answer"
            answer_field = "system_answer" if "system_answer" in row else "answer"
            if strict_schema and gold_field != "gold_answer":
                raise PredictionAuditError(f"{location}: canonical gold_answer is required")
            if strict_schema and answer_field != "system_answer":
                raise PredictionAuditError(f"{location}: canonical system_answer is required")
            gold_answer = _require_string(row, gold_field, location)
            system_answer = _require_string(row, answer_field, location)
            category = _require_string(row, "category", location)
            context_hash = _require_string(row, "context_hash", location)
            generation = _validate_generation(row.get("generation", {}), location)

            registry_qa = expected[dataset].get(qa_key)
            if registry_qa is None:
                raise PredictionAuditError(f"{location}: unknown/non-test QA key {qa_key!r}")
            comparisons = {
                "data_name": (data_name, registry_qa.data_name),
                "qa_index": (qa_index, registry_qa.qa_index),
                "question": (question, registry_qa.question),
                "gold_answer": (gold_answer, registry_qa.answer),
                "category": (category, registry_qa.category),
            }
            for field, (observed, wanted) in comparisons.items():
                if observed != wanted:
                    raise PredictionAuditError(
                        f"{location}: {field} differs from registry for {qa_key!r}"
                    )

            duplicate_key = (dataset, method, model_id, qa_key)
            if duplicate_key in seen:
                raise PredictionAuditError(
                    f"{location}: duplicate per-QA result {duplicate_key!r}"
                )
            seen.add(duplicate_key)
            group = (dataset, method, model_id)
            groups[group].add(qa_key)
            seen_datasets.add(dataset)
            predictions.append(
                Prediction(
                    schema_version=schema_version,
                    dataset=dataset,
                    data_name=data_name,
                    qa_index=qa_index,
                    qa_key=qa_key,
                    method=method,
                    model_id=model_id,
                    question=question,
                    gold_answer=gold_answer,
                    category=category,
                    system_answer=system_answer,
                    context_hash=context_hash,
                    generation=generation,
                    line_number=line_number,
                )
            )

    if not predictions:
        raise PredictionAuditError(f"{source}: prediction JSONL is empty")
    missing_datasets = set(expected) - seen_datasets
    if missing_datasets:
        raise PredictionAuditError(
            f"{source}: no run was present for supplied datasets {sorted(missing_datasets)}"
        )
    for group, observed_keys in sorted(groups.items()):
        expected_keys = set(expected[group[0]])
        missing = sorted(expected_keys - observed_keys)
        extra = sorted(observed_keys - expected_keys)
        if missing or extra:
            raise PredictionAuditError(
                f"{source}: incomplete test QA coverage for {group}; "
                f"expected={len(expected_keys)}, observed={len(observed_keys)}, "
                f"missing={missing[:3]}, extra={extra[:3]}"
            )
    return tuple(predictions)


def load_judge_rubric(path: os.PathLike[str] | str = DEFAULT_RUBRIC_PATH) -> tuple[str, str]:
    """Load the repository's canonical five-level rubric without overrides."""

    rubric_path = Path(path)
    try:
        base = rubric_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise JudgeEvaluationError(f"cannot read judge rubric {rubric_path}: {exc}") from exc
    required = ("{{question}}", "{{ground_truth}}", "{{model_output}}")
    missing = [placeholder for placeholder in required if placeholder not in base]
    if missing:
        raise JudgeEvaluationError(
            f"judge rubric {rubric_path} lacks placeholders {missing}"
        )
    effective = base.rstrip() + "\n"
    return effective, _sha256_text(effective)


def render_judge_prompt(
    template: str, *, question: str, gold_answer: str, system_answer: str
) -> str:
    return (
        template.replace("{{question}}", question)
        .replace("{{ground_truth}}", gold_answer)
        .replace("{{model_output}}", system_answer)
    )


def parse_judge_json_response(response_text: str) -> JudgeVerdict:
    """Parse a strict public judge JSON response (no prose or fenced payloads)."""

    if not isinstance(response_text, str) or not response_text.strip():
        raise JudgeEvaluationError("judge returned an empty response")
    try:
        payload = json.loads(response_text)
    except ValueError as exc:
        raise JudgeEvaluationError(f"judge response is not strict JSON: {exc}") from exc
    return _coerce_verdict(payload)


def _coerce_verdict(value: JudgeVerdict | Mapping[str, Any] | None) -> JudgeVerdict:
    if isinstance(value, JudgeVerdict):
        verdict = value.verdict
        reason = value.reason
    elif isinstance(value, Mapping):
        verdict = value.get("verdict")
        reason = value.get("reason")
    else:
        raise JudgeEvaluationError("judge callback returned no judgment")
    if isinstance(verdict, bool) or not isinstance(verdict, (int, float)):
        raise JudgeEvaluationError(f"judge verdict must be numeric, found {verdict!r}")
    verdict = float(verdict)
    if not math.isfinite(verdict) or verdict not in _VALID_VERDICTS:
        raise JudgeEvaluationError(
            f"judge verdict must be exactly one of {sorted(_VALID_VERDICTS)}, found {verdict!r}"
        )
    if not isinstance(reason, str) or not reason.strip():
        raise JudgeEvaluationError("judge reason must be non-empty public text")
    return JudgeVerdict(verdict=verdict, reason=reason.strip())


def _read_locked_judge_cache(handle: Any, path: Path) -> dict[str, Mapping[str, Any]]:
    cache: dict[str, Mapping[str, Any]] = {}
    handle.seek(0)
    for line_number, line in enumerate(handle, start=1):
        location = f"{path}:{line_number}"
        if not line.strip():
            raise JudgeEvaluationError(f"{location}: blank judge-cache row")
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise JudgeEvaluationError(f"{location}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise JudgeEvaluationError(f"{location}: row must be an object")
        required = {
            "cache_key",
            "judge_model",
            "rubric_hash",
            "question_hash",
            "gold_answer_hash",
            "system_answer_hash",
            "judge_config_hash",
            "verdict",
            "reason",
        }
        missing = required - set(row)
        if missing:
            raise JudgeEvaluationError(f"{location}: missing cache fields {sorted(missing)}")
        identity = {field: row[field] for field in required if field.endswith("hash")}
        identity["judge_model"] = row["judge_model"]
        computed = _sha256_text(_canonical_json(identity, label="cached judge identity"))
        if row["cache_key"] != computed:
            raise JudgeEvaluationError(f"{location}: cache key does not match its identity")
        _coerce_verdict(row)
        if computed in cache:
            raise JudgeEvaluationError(f"{location}: duplicate judge cache key {computed}")
        cache[computed] = row
    return cache


def _load_judge_cache(path: Path) -> dict[str, Mapping[str, Any]]:
    if not path.exists():
        return {}
    if not path.is_file():
        raise JudgeEvaluationError(f"judge cache is not a file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        try:
            return _read_locked_judge_cache(handle, path)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _append_cache_rows(
    path: Path, rows: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, Mapping[str, Any]], int]:
    """Append novel rows under a process lock and return authoritative rows.

    Parallel evaluation processes can race after their initial cache read.  The
    second read under this exclusive lock ensures only one physical row is
    committed for a content key; a concurrent winner's verdict becomes the
    shared authoritative result.
    """

    if not rows:
        return {}, 0
    path.parent.mkdir(parents=True, exist_ok=True)
    authoritative: dict[str, Mapping[str, Any]] = {}
    appended = 0
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            current = _read_locked_judge_cache(handle, path)
            handle.seek(0, os.SEEK_END)
            for row in rows:
                cache_key = str(row["cache_key"])
                if cache_key in current:
                    authoritative[cache_key] = current[cache_key]
                    continue
                handle.write(
                    json.dumps(
                        dict(row), ensure_ascii=False, sort_keys=True, allow_nan=False
                    )
                    + "\n"
                )
                current[cache_key] = row
                authoritative[cache_key] = row
                appended += 1
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return authoritative, appended


def _judge_predictions(
    predictions: Sequence[Prediction],
    *,
    callback: JudgeCallback,
    judge_model: str,
    judge_config: Mapping[str, Any],
    rubric_path: os.PathLike[str] | str,
    cache_path: os.PathLike[str] | str,
    workers: int,
) -> tuple[dict[str, JudgeVerdict], dict[str, Any]]:
    if not callable(callback):
        raise JudgeEvaluationError("judge_callback must be callable")
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise JudgeEvaluationError("judge workers must be a positive integer")
    config = dict(judge_config)
    config_hash = _config_hash(config)
    template, rubric_hash = load_judge_rubric(rubric_path)
    cache_file = Path(cache_path)
    cache = _load_judge_cache(cache_file)

    row_keys: dict[tuple[str, str, str, str], str] = {}
    missing: dict[str, Prediction] = {}
    for prediction in predictions:
        identity = _judge_identity(
            judge_model=judge_model,
            rubric_hash=rubric_hash,
            question=prediction.question,
            gold_answer=prediction.gold_answer,
            system_answer=prediction.system_answer,
            judge_config=config,
        )
        cache_key = _sha256_text(_canonical_json(identity, label="judge cache identity"))
        row_key = (
            prediction.dataset,
            prediction.method,
            prediction.model_id,
            prediction.qa_key,
        )
        row_keys[row_key] = cache_key
        if cache_key not in cache:
            missing.setdefault(cache_key, prediction)

    def invoke(item: tuple[str, Prediction]) -> tuple[str, Mapping[str, Any]]:
        cache_key, prediction = item
        request = JudgeRequest(
            dataset=prediction.dataset,
            qa_key=prediction.qa_key,
            question=prediction.question,
            gold_answer=prediction.gold_answer,
            system_answer=prediction.system_answer,
            prompt=render_judge_prompt(
                template,
                question=prediction.question,
                gold_answer=prediction.gold_answer,
                system_answer=prediction.system_answer,
            ),
            judge_model=judge_model,
            judge_config=MappingProxyType(config),
        )
        verdict = _coerce_verdict(callback(request))
        identity = _judge_identity(
            judge_model=judge_model,
            rubric_hash=rubric_hash,
            question=prediction.question,
            gold_answer=prediction.gold_answer,
            system_answer=prediction.system_answer,
            judge_config=config,
        )
        record: dict[str, Any] = {
            "cache_key": cache_key,
            **identity,
            "verdict": verdict.verdict,
            "reason": verdict.reason,
        }
        return cache_key, record

    successes: list[Mapping[str, Any]] = []
    failures: list[str] = []
    if missing:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(invoke, item): item[0] for item in missing.items()}
            for future in as_completed(futures):
                cache_key = futures[future]
                try:
                    returned_key, record = future.result()
                    if returned_key != cache_key:
                        raise JudgeEvaluationError("judge worker returned the wrong cache key")
                    successes.append(record)
                except Exception as exc:  # all worker failures must close the evaluation
                    failures.append(f"{cache_key[:12]}: {type(exc).__name__}: {exc}")
    successes.sort(key=lambda row: str(row["cache_key"]))
    committed, appended = _append_cache_rows(cache_file, successes)
    cache.update(committed)
    if failures:
        raise JudgeEvaluationError(
            f"{len(failures)} judge worker(s) failed; no summary was written; "
            + " | ".join(failures[:3])
        )

    judgments: dict[str, JudgeVerdict] = {}
    for row_key, cache_key in row_keys.items():
        record = cache.get(cache_key)
        if record is None:
            raise JudgeEvaluationError(
                f"missing judgment after worker completion for {row_key!r}"
            )
        judgments["\x1f".join(map(str, row_key))] = _coerce_verdict(record)
    return judgments, {
        "judge_model": judge_model,
        "rubric_hash": rubric_hash,
        "judge_config_hash": config_hash,
        "cache_path": str(cache_file.resolve()),
        "cache_hits": len(predictions) - len(missing),
        "judge_calls": len(successes),
        "new_judgments": appended,
    }


def _row_identity(prediction: Prediction) -> str:
    return "\x1f".join(
        (prediction.dataset, prediction.method, prediction.model_id, prediction.qa_key)
    )


def _metric_entry(
    key: tuple[str, ...],
    rows: Sequence[Prediction],
    judgments: Mapping[str, JudgeVerdict] | None,
    *,
    category: str | None = None,
) -> dict[str, Any]:
    f1_values = [token_f1(row.system_answer, row.gold_answer) for row in rows]
    exact_values = [exact_match(row.system_answer, row.gold_answer) for row in rows]
    entry: dict[str, Any] = {
        "dataset": key[0],
        "method": key[1],
        "model_id": key[2],
        "count": len(rows),
        "token_f1": sum(f1_values) / len(f1_values),
        "exact_match": sum(exact_values) / len(exact_values),
    }
    if category is not None:
        entry["category"] = category

    if key[0] in {"memeye", "personamem"}:
        choice_rows = [row for row in rows if row.category.upper() == "MCQ"]
        if choice_rows:
            invalid_gold = [
                row.qa_key
                for row in choice_rows
                if extract_choice_letter(row.gold_answer) is None
            ]
            if invalid_gold:
                raise PredictionAuditError(
                    f"{key[0]} MCQ registry has invalid letter golds {invalid_gold[:3]}"
                )
            scores = [
                choice_letter_accuracy(row.system_answer, row.gold_answer)
                for row in choice_rows
            ]
            entry["choice_letter_count"] = len(choice_rows)
            entry["choice_letter_accuracy"] = sum(scores) / len(scores)

    if judgments is not None:
        verdicts = [judgments[_row_identity(row)].verdict for row in rows]
        entry["judge_mean"] = sum(verdicts) / len(verdicts)
        entry["judge_exact_1"] = sum(value == 1.0 for value in verdicts) / len(verdicts)
        entry["judge_distribution"] = {
            "0": sum(value == 0.0 for value in verdicts),
            "0.25": sum(value == 0.25 for value in verdicts),
            "0.5": sum(value == 0.5 for value in verdicts),
            "0.75": sum(value == 0.75 for value in verdicts),
            "1": sum(value == 1.0 for value in verdicts),
        }
        if sum(entry["judge_distribution"].values()) != len(verdicts):
            raise JudgeEvaluationError("judge distribution does not cover every verdict")
    return entry


def build_summary(
    predictions: Sequence[Prediction],
    *,
    registry_test_counts: Mapping[str, int],
    judgments: Mapping[str, JudgeVerdict] | None = None,
    judge_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate metrics by dataset/method/model and category."""

    overall_groups: dict[tuple[str, str, str], list[Prediction]] = defaultdict(list)
    category_groups: dict[tuple[str, str, str, str], list[Prediction]] = defaultdict(list)
    for prediction in predictions:
        overall_key = (prediction.dataset, prediction.method, prediction.model_id)
        overall_groups[overall_key].append(prediction)
        category_groups[(*overall_key, prediction.category)].append(prediction)

    overall = [
        _metric_entry(key, overall_groups[key], judgments)
        for key in sorted(overall_groups)
    ]
    by_category = [
        _metric_entry(key[:3], category_groups[key], judgments, category=key[3])
        for key in sorted(category_groups)
    ]
    summary: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "denominator_source": "LoadedDataset.qas (declared test registry only)",
        "registry_test_qa_counts": dict(sorted(registry_test_counts.items())),
        "prediction_rows": len(predictions),
        "run_count": len(overall),
        "overall": overall,
        "by_category": by_category,
    }
    if judge_metadata is not None:
        summary["judge"] = dict(judge_metadata)
    return summary


def atomic_write_summary(path: os.PathLike[str] | str, summary: Mapping[str, Any]) -> None:
    """Commit a complete summary with fsync + same-directory ``os.replace``."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(
                dict(summary),
                handle,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        except (AttributeError, OSError):  # pragma: no cover - non-POSIX fallback
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        try:
            Path(temporary_name).unlink()
        except FileNotFoundError:
            pass


def evaluate_prediction_jsonl(
    prediction_path: os.PathLike[str] | str,
    datasets: LoadedDataset | Mapping[str, LoadedDataset],
    *,
    summary_path: os.PathLike[str] | str | None = None,
    strict_schema: bool = True,
    judge_callback: JudgeCallback | None = None,
    judge_model: str | None = None,
    judge_config: Mapping[str, Any] | None = None,
    judge_rubric_path: os.PathLike[str] | str = DEFAULT_RUBRIC_PATH,
    judge_cache_path: os.PathLike[str] | str | None = None,
    judge_workers: int = 4,
) -> dict[str, Any]:
    """Audit, score, optionally judge, and atomically write one summary."""

    _, registry_counts = _expected_registry(datasets)
    predictions = read_prediction_jsonl(
        prediction_path, datasets, strict_schema=strict_schema
    )
    judgments: dict[str, JudgeVerdict] | None = None
    judge_metadata: Mapping[str, Any] | None = None
    if judge_callback is not None:
        if judge_model is None:
            raise JudgeEvaluationError("judge_model is required with judge_callback")
        if judge_cache_path is None:
            raise JudgeEvaluationError("judge_cache_path is required with judge_callback")
        judgments, judge_metadata = _judge_predictions(
            predictions,
            callback=judge_callback,
            judge_model=judge_model,
            judge_config=judge_config or {},
            rubric_path=judge_rubric_path,
            cache_path=judge_cache_path,
            workers=judge_workers,
        )
    elif any(value is not None for value in (judge_model, judge_cache_path)):
        raise JudgeEvaluationError(
            "judge_callback is required when judge_model or judge_cache_path is supplied"
        )

    summary = build_summary(
        predictions,
        registry_test_counts=registry_counts,
        judgments=judgments,
        judge_metadata=judge_metadata,
    )
    if summary_path is not None:
        atomic_write_summary(summary_path, summary)
    return summary


def _load_callback(reference: str) -> JudgeCallback:
    if ":" not in reference:
        raise JudgeEvaluationError("judge callback must use module:attribute syntax")
    module_name, attribute = reference.split(":", 1)
    try:
        callback: Any = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        raise JudgeEvaluationError(f"cannot import judge callback {reference!r}: {exc}") from exc
    if isinstance(callback, type):
        callback = callback()
    if not callable(callback):
        raise JudgeEvaluationError(f"judge callback {reference!r} is not callable")
    return callback


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--image-root")
    parser.add_argument("--dead-image-manifest")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--judge-callback", help="module:attribute implementing JudgeCallback")
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-config-json", default="{}")
    parser.add_argument("--judge-cache")
    parser.add_argument("--judge-rubric", default=str(DEFAULT_RUBRIC_PATH))
    parser.add_argument("--judge-workers", type=int, default=4)
    args = parser.parse_args(argv)

    try:
        config = json.loads(args.judge_config_json)
        if not isinstance(config, dict):
            raise ValueError("top level must be an object")
        loaded = load_dataset(
            args.dataset,
            data_root=args.data_root,
            image_root=args.image_root,
            dead_image_manifest=args.dead_image_manifest,
        )
        callback = _load_callback(args.judge_callback) if args.judge_callback else None
        summary = evaluate_prediction_jsonl(
            args.predictions,
            loaded,
            summary_path=args.summary,
            judge_callback=callback,
            judge_model=args.judge_model,
            judge_config=config,
            judge_rubric_path=args.judge_rubric,
            judge_cache_path=args.judge_cache,
            judge_workers=args.judge_workers,
        )
    except (EvaluationError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
