"""Fixed, reproducible Bedrock Llama 3.3 judge and evaluation CLI.

The answer-model matrix is judged by one model and one generation recipe:
``us.meta.llama3-3-70b-instruct-v1:0`` through Bedrock Converse in
``us-west-2`` (``--aws-region``) with the standard AWS credential chain
(``AWS_PROFILE`` or ``--aws-profile`` selects a named profile).  The callback maps the
repository rubric's public five-level score and short explanation into the
provider-neutral verdict object; Bedrock reasoning
blocks, if a provider ever sends one unexpectedly, are deliberately ignored.

Run ``python -m benchmark.baselines.judge_bedrock --help`` for the CLI.  The
``--lexical-only`` path never constructs a boto3 session or contacts AWS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .datasets import load_dataset
from .evaluation import (
    DEFAULT_RUBRIC_PATH,
    EvaluationError,
    JudgeEvaluationError,
    JudgeRequest,
    JudgeVerdict,
    evaluate_prediction_jsonl,
)
from .path_safety import read_bytes_nofollow


DEFAULT_JUDGE_MODEL_ID = "us.meta.llama3-3-70b-instruct-v1:0"
DEFAULT_AWS_PROFILE = None
DEFAULT_AWS_REGION = "us-west-2"
DEFAULT_MAX_OUTPUT_TOKENS = 256
DEFAULT_MAX_ATTEMPTS = 6
DEFAULT_TRANSPORT_MAX_ATTEMPTS = 3
DEFAULT_RETRY_BASE_SECONDS = 1.0
JUDGE_PROMPT_SCHEDULE_VERSION = "base-repair-repair-cycle-v1"
REPAIR_PROMPT_VERSION = "strict-score-reasoning-json-v1"
_PROMPT_CYCLE = ("base", "repair", "repair")
_REPAIR_SUFFIX = (
    "\n\nYour previous response failed local schema validation. "
    "Return only this JSON shape with no prose or markdown: "
    '{"score": <0, 0.25, 0.5, 0.75, or 1>, '
    '"reasoning": "<short explanation>"}'
)

_PROFILE_PREFIX = re.compile(r"^(?:us|eu|ap|global)\.")
_PROFILE_ARN = re.compile(
    r"^arn:(?:aws|aws-us-gov|aws-cn):bedrock:[^:]+:\d{12}:inference-profile/.+$"
)
_VALID_VERDICTS = frozenset({0.0, 0.25, 0.5, 0.75, 1.0})
_RETRYABLE_CODES = frozenset(
    {
        "InternalServerException",
        "ModelNotReadyException",
        "ModelTimeoutException",
        "ServiceUnavailableException",
        "ThrottlingException",
        "TooManyRequestsException",
    }
)
_RETRYABLE_EXCEPTION_NAMES = frozenset(
    {
        "ConnectTimeoutError",
        "ConnectionClosedError",
        "EndpointConnectionError",
        "ReadTimeoutError",
    }
)
_AWS_SESSION_LOCK = threading.Lock()


class BedrockJudgeError(JudgeEvaluationError):
    """A fixed-judge request failed or returned an invalid public verdict."""


class BedrockJudgeTransportError(BedrockJudgeError):
    """Retryable provider transport failed its independent finite budget."""


class BedrockJudgeOutputError(BedrockJudgeError):
    """The model exhausted the finite strict-public-output schedule."""


class _MalformedJudgeResponse(BedrockJudgeOutputError):
    """A provider response that may be repaired by a bounded retry."""


def resolve_judge_model_id(
    model_id: str,
    *,
    region_name: str,
    account_id: str | None,
) -> str:
    """Expand a cross-region inference-profile ID into its account ARN."""

    if model_id.startswith("arn:"):
        if not _PROFILE_ARN.fullmatch(model_id):
            raise ValueError(f"invalid Bedrock inference-profile ARN: {model_id!r}")
        return model_id
    if not _PROFILE_PREFIX.match(model_id):
        return model_id
    if account_id is None or re.fullmatch(r"\d{12}", account_id) is None:
        raise ValueError("a 12-digit AWS account_id is required for the judge profile")
    return (
        f"arn:aws:bedrock:{region_name}:{account_id}:"
        f"inference-profile/{model_id}"
    )


def _strict_public_verdict(text: str) -> JudgeVerdict:
    """Accept the canonical rubric's exact ``score``/``reasoning`` object."""

    if not isinstance(text, str) or not text.strip():
        raise _MalformedJudgeResponse("judge returned an empty final response")
    try:
        payload = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise _MalformedJudgeResponse(
            f"judge final response is not strict JSON: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise _MalformedJudgeResponse("judge final response must be one JSON object")
    if set(payload) != {"score", "reasoning"}:
        raise _MalformedJudgeResponse(
            "judge JSON must contain exactly the public fields 'score' and 'reasoning'"
        )
    verdict = payload["score"]
    reason = payload["reasoning"]
    if isinstance(verdict, bool) or not isinstance(verdict, (int, float)):
        raise _MalformedJudgeResponse(
            f"judge verdict must be numeric, found {verdict!r}"
        )
    score = float(verdict)
    if not math.isfinite(score) or score not in _VALID_VERDICTS:
        raise _MalformedJudgeResponse(
            f"judge verdict must be exactly one of {sorted(_VALID_VERDICTS)}, "
            f"found {score!r}"
        )
    if not isinstance(reason, str) or not reason.strip():
        raise _MalformedJudgeResponse("judge reason must be non-empty public text")
    return JudgeVerdict(verdict=score, reason=reason.strip())


class BedrockLlama33Judge:
    """Thread-safe callback for :func:`evaluate_prediction_jsonl`.

    Every worker thread owns its own boto3 session/client.  The cross-region
    profile ARN is resolved once under a lock, so the callback may safely be
    shared by the evaluator's thread pool.  Tests can inject ``client_factory``
    and ``account_id`` without importing boto3.
    """

    def __init__(
        self,
        *,
        profile_name: str | None = DEFAULT_AWS_PROFILE,
        region_name: str = DEFAULT_AWS_REGION,
        account_id: str | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        transport_max_attempts: int = DEFAULT_TRANSPORT_MAX_ATTEMPTS,
        retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
        connect_timeout: int = 10,
        read_timeout: int = 180,
        client_factory: Callable[[], Any] | None = None,
        account_id_factory: Callable[[], str] | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if type(max_output_tokens) is not int or max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        if type(transport_max_attempts) is not int or transport_max_attempts < 1:
            raise ValueError("transport_max_attempts must be a positive integer")
        if retry_base_seconds < 0:
            raise ValueError("retry_base_seconds must be non-negative")
        if account_id is not None and re.fullmatch(r"\d{12}", str(account_id)) is None:
            raise ValueError("account_id must contain exactly 12 digits")

        self.model_id = DEFAULT_JUDGE_MODEL_ID
        self.profile_name = profile_name
        self.region_name = region_name
        self.account_id = str(account_id) if account_id is not None else None
        self.max_output_tokens = max_output_tokens
        self.max_attempts = max_attempts
        self.transport_max_attempts = transport_max_attempts
        self.retry_base_seconds = float(retry_base_seconds)
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self._client_factory = client_factory
        self._account_id_factory = account_id_factory
        self._sleeper = sleeper
        self._thread_local = threading.local()
        self._identity_lock = threading.Lock()
        self._resolved_model_id: str | None = None
        self._repair_suffix = _REPAIR_SUFFIX
        implementation_sha256 = hashlib.sha256(
            read_bytes_nofollow(
                Path(__file__), label="Bedrock judge implementation"
            )
        ).hexdigest()

        self._evaluation_config_base = {
                "provider": "aws-bedrock-converse",
                "aws_profile": self.profile_name,
                "aws_region": self.region_name,
                "max_output_tokens": self.max_output_tokens,
                "temperature": 0.0,
                "max_attempts": self.max_attempts,
                "output_attempt_limit": self.max_attempts,
                "output_prompt_schedule": list(self.output_prompt_schedule),
                "prompt_schedule_version": JUDGE_PROMPT_SCHEDULE_VERSION,
                "repair_prompt_version": REPAIR_PROMPT_VERSION,
                "repair_prompt_sha256": hashlib.sha256(
                    self._repair_suffix.encode("utf-8")
                ).hexdigest(),
                "transport_max_attempts_per_output": self.transport_max_attempts,
                "sdk_retry_total_max_attempts": 1,
                "retry_base_seconds": self.retry_base_seconds,
                "retry_backoff_policy": "per_class_exponential_v1",
                "retry_classification_version": "bedrock-judge-retry-classes-v1",
                "retryable_provider_error_codes": sorted(_RETRYABLE_CODES),
                "retryable_exception_names": sorted(_RETRYABLE_EXCEPTION_NAMES),
                "implementation_source_sha256": implementation_sha256,
                "strict_json_schema": "score/reasoning-v1",
                "reasoning": False,
            }

    @property
    def output_prompt_schedule(self) -> tuple[str, ...]:
        return tuple(
            _PROMPT_CYCLE[index % len(_PROMPT_CYCLE)]
            for index in range(self.max_attempts)
        )

    @property
    def evaluation_config(self) -> Mapping[str, Any]:
        """Exact generation/config identity to include in the judge cache key."""

        return MappingProxyType({
            **self._evaluation_config_base,
            "requested_model_id": self.model_id,
            "resolved_model_id": self.resolved_model_id,
        })

    def _new_boto_session(self) -> Any:
        try:
            import boto3
        except ImportError as exc:  # pragma: no cover - runtime dependency
            raise BedrockJudgeError("boto3 is required for the Bedrock judge") from exc
        # Sessions are created lazily by concurrent evaluator threads.
        with _AWS_SESSION_LOCK:
            return boto3.Session(
                profile_name=self.profile_name,
                region_name=self.region_name,
            )

    def _thread_session(self) -> Any:
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = self._new_boto_session()
            self._thread_local.session = session
        return session

    def _client(self) -> Any:
        client = getattr(self._thread_local, "client", None)
        if client is not None:
            return client
        if self._client_factory is not None:
            client = self._client_factory()
        else:
            try:
                from botocore.config import Config
            except ImportError as exc:  # pragma: no cover - runtime dependency
                raise BedrockJudgeError("botocore is required for the Bedrock judge") from exc
            client = self._thread_session().client(
                "bedrock-runtime",
                region_name=self.region_name,
                config=Config(
                    connect_timeout=self.connect_timeout,
                    read_timeout=self.read_timeout,
                    max_pool_connections=1,
                    # Disable the SDK's hidden retry loop.  The explicit loop
                    # in __call__ is the only transport budget and is fully
                    # represented in evaluation_config/cache identity.
                    retries={"total_max_attempts": 1, "mode": "standard"},
                ),
            )
        self._thread_local.client = client
        return client

    def _account(self) -> str | None:
        if not _PROFILE_PREFIX.match(self.model_id):
            return self.account_id
        if self.account_id is not None:
            return self.account_id
        if self._account_id_factory is not None:
            account = str(self._account_id_factory())
        else:
            account = str(
                self._thread_session()
                .client("sts", region_name=self.region_name)
                .get_caller_identity()["Account"]
            )
        if re.fullmatch(r"\d{12}", account) is None:
            raise BedrockJudgeError("STS returned an invalid AWS account ID")
        self.account_id = account
        return account

    @property
    def resolved_model_id(self) -> str:
        if self._resolved_model_id is not None:
            return self._resolved_model_id
        with self._identity_lock:
            if self._resolved_model_id is None:
                self._resolved_model_id = resolve_judge_model_id(
                    self.model_id,
                    region_name=self.region_name,
                    account_id=self._account(),
                )
        return self._resolved_model_id

    @staticmethod
    def _response_text(response: Mapping[str, Any]) -> str:
        try:
            blocks = response["output"]["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise _MalformedJudgeResponse(
                "Bedrock response has no output message"
            ) from exc
        if not isinstance(blocks, list):
            raise _MalformedJudgeResponse("Bedrock response content is not a list")
        # Never inspect, return, or persist reasoningContent.  Only public final
        # text blocks participate in strict JSON parsing.
        parts = [
            block["text"]
            for block in blocks
            if isinstance(block, Mapping) and isinstance(block.get("text"), str)
        ]
        text = "\n".join(parts).strip()
        if not text:
            raise _MalformedJudgeResponse(
                "Bedrock response contains no public final text"
            )
        return text

    @staticmethod
    def _is_retryable_transport(exc: Exception) -> bool:
        # Output/schema failures have their own schedule and never consume the
        # provider-transport budget.
        if isinstance(exc, _MalformedJudgeResponse):
            return False
        response = getattr(exc, "response", None)
        if isinstance(response, Mapping):
            error = response.get("Error")
            if isinstance(error, Mapping) and error.get("Code") in _RETRYABLE_CODES:
                return True
        return exc.__class__.__name__ in _RETRYABLE_EXCEPTION_NAMES

    def _request(self, prompt: str) -> dict[str, Any]:
        return {
            "modelId": self.resolved_model_id,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {
                "maxTokens": self.max_output_tokens,
                "temperature": 0.0,
            },
        }

    def __call__(self, request: JudgeRequest) -> JudgeVerdict:
        if request.judge_model != self.resolved_model_id:
            raise BedrockJudgeError(
                f"judge request model {request.judge_model!r} does not match fixed "
                f"resolved model {self.resolved_model_id!r}"
            )
        if dict(request.judge_config) != dict(self.evaluation_config):
            raise BedrockJudgeError(
                "judge request config does not match the callback generation config"
            )

        last_output_error: _MalformedJudgeResponse | None = None
        for output_index, prompt_mode in enumerate(self.output_prompt_schedule):
            prompt = (
                request.prompt
                if prompt_mode == "base"
                else request.prompt + self._repair_suffix
            )
            response: Any = None
            for transport_attempt in range(1, self.transport_max_attempts + 1):
                try:
                    response = self._client().converse(**self._request(prompt))
                    break
                except Exception as exc:
                    if not self._is_retryable_transport(exc):
                        raise
                    if transport_attempt >= self.transport_max_attempts:
                        raise BedrockJudgeTransportError(
                            "judge transport retries exhausted: "
                            f"{type(exc).__name__}: {exc}"
                        ) from exc
                    self._sleeper(
                        self.retry_base_seconds * (2 ** (transport_attempt - 1))
                    )
            try:
                if not isinstance(response, Mapping):
                    raise _MalformedJudgeResponse(
                        "Bedrock Converse returned a non-object response"
                    )
                return _strict_public_verdict(self._response_text(response))
            except _MalformedJudgeResponse as exc:
                last_output_error = exc
                if output_index + 1 < self.max_attempts:
                    self._sleeper(self.retry_base_seconds * (2 ** output_index))
        raise BedrockJudgeOutputError(
            f"judge output retries exhausted: {last_output_error}"
        ) from last_output_error


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="complete canonical JSONL")
    parser.add_argument("--dataset", required=True, help="memgallery, memeye, or locomo")
    parser.add_argument("--data-root")
    parser.add_argument("--image-root")
    parser.add_argument("--dead-image-manifest")
    parser.add_argument("--image-availability-manifest")
    parser.add_argument("--summary", required=True, help="atomic output summary JSON")
    parser.add_argument(
        "--judge-cache",
        help="durable, locked JSONL judge cache (required unless --lexical-only)",
    )
    parser.add_argument("--judge-rubric", default=str(DEFAULT_RUBRIC_PATH))
    parser.add_argument("--judge-workers", type=int, default=4)
    parser.add_argument("--aws-profile", default=DEFAULT_AWS_PROFILE,
                        help="named AWS profile (default: the standard credential chain)")
    parser.add_argument("--aws-region", default=DEFAULT_AWS_REGION)
    parser.add_argument(
        "--lexical-only",
        action="store_true",
        help="compute F1/EM/choice accuracy without constructing an AWS client",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.lexical_only and not args.judge_cache:
        parser.error("--judge-cache is required unless --lexical-only is set")
    if args.lexical_only and args.judge_cache:
        parser.error("--judge-cache must be omitted with --lexical-only")

    try:
        loaded = load_dataset(
            args.dataset,
            data_root=args.data_root,
            image_root=args.image_root,
            dead_image_manifest=args.dead_image_manifest,
            image_availability_manifest=args.image_availability_manifest,
        )
        evaluation_kwargs: dict[str, Any] = {}
        if not args.lexical_only:
            judge = BedrockLlama33Judge(profile_name=args.aws_profile, region_name=args.aws_region)
            # Resolve the account-scoped inference-profile ARN in the main
            # thread before cache/summary identity is constructed or workers
            # are started.  The alias alone is not the actual provider target.
            resolved_judge_model = judge.resolved_model_id
            evaluation_kwargs = {
                "judge_callback": judge,
                "judge_model": resolved_judge_model,
                "judge_config": judge.evaluation_config,
                "judge_rubric_path": args.judge_rubric,
                "judge_cache_path": args.judge_cache,
                "judge_workers": args.judge_workers,
            }
        summary = evaluate_prediction_jsonl(
            args.predictions,
            loaded,
            summary_path=args.summary,
            **evaluation_kwargs,
        )
    except (EvaluationError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
