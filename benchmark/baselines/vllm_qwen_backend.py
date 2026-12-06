"""Persistent, offline vLLM backend for a local Qwen model directory."""

from __future__ import annotations

import base64
import os
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .backend import (
    ContextLengthError,
    HiddenReasoningError,
    MalformedModelResponse,
    MissingDependencyError,
)
from .images import DEFAULT_MAX_IMAGE_PIXELS, prepare_local_image
from .schema import (
    GenerationOptions,
    GenerationResult,
    LocalImageContent,
    Message,
    TextContent,
    validate_messages,
)


DEFAULT_VLLM_MAX_CONTEXT_TOKENS = 262_144
DEFAULT_VLLM_MAX_IMAGES_PER_PROMPT = 20


def _freeze(value: Any) -> Any:
    """Return a hashable identity for engine configuration values."""

    if isinstance(value, Mapping):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return tuple(sorted(_freeze(item) for item in value))
    if isinstance(value, Path):
        return str(value)
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


@dataclass(frozen=True, slots=True)
class _EngineKey:
    pid: int
    model_path: str
    max_context_tokens: int
    max_images_per_prompt: int
    dtype: str
    tensor_parallel_size: int
    gpu_memory_utilization: float
    seed: int
    engine_kwargs: Any


@dataclass(slots=True)
class _Runtime:
    engine: Any
    processor: Any
    sampling_params_cls: Any
    generation_lock: threading.RLock


class VLLMQwenBackend:
    """Qwen backend backed by one shared, long-lived vLLM engine per process.

    Images are normalized by the same repository helper used by the provider
    backends and embedded as local JPEG data URIs.  vLLM therefore never opens
    the original file and cannot bypass the common pixel cap.
    """

    _shared_runtimes: dict[_EngineKey, _Runtime] = {}
    _shared_runtime_lock = threading.RLock()

    def __init__(
        self,
        model_path: str | Path,
        *,
        max_context_tokens: int = DEFAULT_VLLM_MAX_CONTEXT_TOKENS,
        max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
        max_images_per_prompt: int = DEFAULT_VLLM_MAX_IMAGES_PER_PROMPT,
        strict_missing_images: bool = True,
        dtype: str = "bfloat16",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
        seed: int = 0,
        engine_kwargs: Mapping[str, Any] | None = None,
        eager_load: bool = False,
        engine: Any | None = None,
        processor: Any | None = None,
        sampling_params_cls: Any | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        if max_image_pixels <= 0:
            raise ValueError("max_image_pixels must be positive")
        if max_images_per_prompt <= 0:
            raise ValueError("max_images_per_prompt must be positive")
        if tensor_parallel_size <= 0:
            raise ValueError("tensor_parallel_size must be positive")
        if not 0 < gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        if not str(dtype).strip():
            raise ValueError("dtype must be non-empty")

        supplied = (engine is not None, processor is not None, sampling_params_cls is not None)
        if any(supplied) and not all(supplied):
            raise ValueError(
                "engine, processor, and sampling_params_cls must be supplied together"
            )

        self.max_context_tokens = int(max_context_tokens)
        self.max_image_pixels = int(max_image_pixels)
        self.max_images_per_prompt = int(max_images_per_prompt)
        self.strict_missing_images = bool(strict_missing_images)
        self.dtype = str(dtype)
        self.tensor_parallel_size = int(tensor_parallel_size)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.seed = int(seed)
        self.engine_kwargs = dict(engine_kwargs or {})
        self._clock = clock
        self._runtime: _Runtime | None = None
        if all(supplied):
            self._runtime = _Runtime(
                engine=engine,
                processor=processor,
                sampling_params_cls=sampling_params_cls,
                generation_lock=threading.RLock(),
            )
        if eager_load:
            self._ensure_runtime()

    @property
    def resolved_model_id(self) -> str:
        return str(self.model_path)

    @property
    def is_loaded(self) -> bool:
        return self._runtime is not None

    def _engine_key(self) -> _EngineKey:
        return _EngineKey(
            pid=os.getpid(),
            model_path=str(self.model_path),
            max_context_tokens=self.max_context_tokens,
            max_images_per_prompt=self.max_images_per_prompt,
            dtype=self.dtype,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            seed=self.seed,
            engine_kwargs=_freeze(self.engine_kwargs),
        )

    def _create_runtime(self) -> _Runtime:
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"Qwen model directory does not exist: {self.model_path}")

        # Defense in depth: the model identifier is a verified local directory,
        # and both libraries are explicitly placed in offline mode before load.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            from transformers import AutoProcessor
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise MissingDependencyError("transformers is required for Qwen preprocessing") from exc
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise MissingDependencyError("vllm>=0.23 with Qwen3.5 support is required") from exc

        reserved = {
            "model",
            "dtype",
            "tensor_parallel_size",
            "gpu_memory_utilization",
            "max_model_len",
            "limit_mm_per_prompt",
            "trust_remote_code",
            "seed",
        }
        conflicts = sorted(reserved.intersection(self.engine_kwargs))
        if conflicts:
            raise ValueError(
                "engine_kwargs must not override validated vLLM fields: "
                + ", ".join(conflicts)
            )

        processor = AutoProcessor.from_pretrained(
            str(self.model_path),
            local_files_only=True,
        )
        engine = LLM(
            model=str(self.model_path),
            dtype=self.dtype,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_context_tokens,
            limit_mm_per_prompt={"image": self.max_images_per_prompt},
            trust_remote_code=False,
            seed=self.seed,
            **self.engine_kwargs,
        )
        return _Runtime(
            engine=engine,
            processor=processor,
            sampling_params_cls=SamplingParams,
            generation_lock=threading.RLock(),
        )

    def _ensure_runtime(self) -> _Runtime:
        if self._runtime is not None:
            return self._runtime
        key = self._engine_key()
        with self._shared_runtime_lock:
            runtime = self._shared_runtimes.get(key)
            if runtime is None:
                runtime = self._create_runtime()
                self._shared_runtimes[key] = runtime
            self._runtime = runtime
        return runtime

    @classmethod
    def _clear_shared_runtimes_for_tests(cls) -> None:
        """Drop mock runtimes between unit tests; never used by production."""

        with cls._shared_runtime_lock:
            cls._shared_runtimes.clear()

    def _prepare_messages(
        self,
        messages: tuple[Message, ...],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Any], int]:
        expected_images = sum(
            isinstance(block, LocalImageContent)
            for message in messages
            for block in message.content
        )
        if expected_images > self.max_images_per_prompt:
            raise ContextLengthError(
                f"prompt has {expected_images} images; vLLM limit is "
                f"{self.max_images_per_prompt}"
            )
        openai_messages: list[dict[str, Any]] = []
        processor_messages: list[dict[str, Any]] = []
        opened_images: list[Any] = []
        image_count = 0

        try:
            for message in messages:
                openai_blocks: list[dict[str, Any]] = []
                processor_blocks: list[dict[str, Any]] = []
                for block in message.content:
                    if isinstance(block, TextContent):
                        payload = {"type": "text", "text": block.text}
                        openai_blocks.append(payload)
                        processor_blocks.append(dict(payload))
                        continue
                    if not isinstance(block, LocalImageContent):  # pragma: no cover - schema guard
                        raise TypeError(f"unsupported Qwen content block: {type(block).__name__}")
                    image_count += 1
                    prepared = prepare_local_image(
                        block.path,
                        max_pixels=self.max_image_pixels,
                        strict_missing=self.strict_missing_images,
                    )
                    if prepared is None:
                        marker = {
                            "type": "text",
                            "text": f"[missing local image: {block.path}]",
                        }
                        openai_blocks.append(marker)
                        processor_blocks.append(dict(marker))
                        continue

                    encoded = base64.b64encode(prepared.jpeg_bytes).decode("ascii")
                    openai_blocks.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                    })
                    image = prepared.to_pil()
                    opened_images.append(image)
                    processor_blocks.append({"type": "image", "image": image})

                openai_messages.append({"role": message.role, "content": openai_blocks})
                processor_messages.append({"role": message.role, "content": processor_blocks})
        except BaseException:
            for image in opened_images:
                image.close()
            raise
        return openai_messages, processor_messages, opened_images, image_count

    @staticmethod
    def _input_length(input_ids: Any) -> int:
        shape = getattr(input_ids, "shape", None)
        if shape is not None and len(shape) >= 2:
            return int(shape[-1])
        try:
            return len(input_ids[0])
        except (IndexError, TypeError, AttributeError) as exc:
            raise MalformedModelResponse("processor returned invalid input_ids") from exc

    def _count_prompt_tokens(
        self,
        processor: Any,
        processor_messages: list[dict[str, Any]],
        opened_images: list[Any],
        options: GenerationOptions,
    ) -> int:
        try:
            inputs = processor.apply_chat_template(
                processor_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=options.thinking,
                reasoning_effort=options.reasoning_effort,
            )
        finally:
            for image in opened_images:
                image.close()
        if not isinstance(inputs, Mapping) and not hasattr(inputs, "keys"):
            raise MalformedModelResponse("processor did not return a mapping")
        try:
            input_ids = inputs["input_ids"]
        except (KeyError, TypeError) as exc:
            raise MalformedModelResponse("processor response lacks input_ids") from exc
        return self._input_length(input_ids)

    @staticmethod
    def _strip_hidden_reasoning(raw_text: str, *, thinking: bool) -> str:
        if thinking:
            if "</think>" not in raw_text:
                raise HiddenReasoningError(
                    "Qwen output ended before hidden reasoning was closed"
                )
            raw_text = raw_text.rsplit("</think>", 1)[1]
        if "<think>" in raw_text or "</think>" in raw_text:
            if raw_text.count("<think>") != raw_text.count("</think>"):
                raise HiddenReasoningError("Qwen output contains unbalanced reasoning tags")
            raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
        return raw_text.strip()

    @staticmethod
    def _stop_reason(completion: Any) -> str | None:
        finish_reason = getattr(completion, "finish_reason", None)
        if finish_reason == "length":
            return "length"
        if finish_reason == "stop":
            return "end_turn"
        if finish_reason is not None:
            return str(finish_reason)
        return None

    def generate(
        self,
        messages: Sequence[Message],
        options: GenerationOptions | None = None,
    ) -> GenerationResult:
        turns = validate_messages(list(messages))
        resolved_options = options or GenerationOptions()
        if resolved_options.reasoning_effort == "high":
            raise ValueError("Qwen supports reasoning_effort low, medium, or xhigh")
        if (
            not resolved_options.greedy
            and resolved_options.temperature is not None
            and resolved_options.temperature <= 0
        ):
            raise ValueError("sampled Qwen generation requires temperature > 0")

        runtime = self._ensure_runtime()
        openai_messages, processor_messages, opened_images, _ = self._prepare_messages(turns)
        input_tokens = self._count_prompt_tokens(
            runtime.processor,
            processor_messages,
            opened_images,
            resolved_options,
        )
        requested_tokens = input_tokens + resolved_options.max_output_tokens
        if requested_tokens > self.max_context_tokens:
            raise ContextLengthError(
                f"prompt ({input_tokens}) + output ({resolved_options.max_output_tokens}) "
                f"exceeds context limit ({self.max_context_tokens})"
            )

        sampling_kwargs: dict[str, Any] = {
            "n": 1,
            "max_tokens": resolved_options.max_output_tokens,
            "temperature": (
                0.0
                if resolved_options.greedy
                else 1.0
                if resolved_options.temperature is None
                else resolved_options.temperature
            ),
        }
        if resolved_options.seed is not None:
            sampling_kwargs["seed"] = resolved_options.seed
        if not resolved_options.greedy and resolved_options.top_p is not None:
            sampling_kwargs["top_p"] = resolved_options.top_p
        if resolved_options.stop_sequences:
            sampling_kwargs["stop"] = list(resolved_options.stop_sequences)
        sampling_params = runtime.sampling_params_cls(**sampling_kwargs)

        template_kwargs = {
            "enable_thinking": resolved_options.thinking,
            "reasoning_effort": resolved_options.reasoning_effort,
        }
        started = self._clock()
        with runtime.generation_lock:
            outputs = runtime.engine.chat(
                messages=openai_messages,
                sampling_params=sampling_params,
                use_tqdm=False,
                chat_template_kwargs=template_kwargs,
            )
        latency = max(0.0, self._clock() - started)

        if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
            raise MalformedModelResponse("vLLM returned an invalid request result")
        request_output = outputs[0]
        prompt_token_ids = getattr(request_output, "prompt_token_ids", None)
        if prompt_token_ids is None:
            raise MalformedModelResponse("vLLM response lacks prompt_token_ids")
        actual_input_tokens = len(prompt_token_ids)
        if actual_input_tokens != input_tokens:
            raise MalformedModelResponse(
                "vLLM prompt token count differs from fail-closed preprocessing: "
                f"{actual_input_tokens} != {input_tokens}"
            )
        completions = getattr(request_output, "outputs", None)
        if not isinstance(completions, (list, tuple)) or len(completions) != 1:
            raise MalformedModelResponse("vLLM returned an invalid completion list")
        completion = completions[0]
        raw_text = getattr(completion, "text", None)
        if not isinstance(raw_text, str):
            raise MalformedModelResponse("vLLM completion lacks text")
        output_token_ids = getattr(completion, "token_ids", None)
        if output_token_ids is None:
            raise MalformedModelResponse("vLLM completion lacks token_ids")
        output_tokens = len(output_token_ids)
        text = self._strip_hidden_reasoning(raw_text, thinking=resolved_options.thinking)
        return GenerationResult(
            text=text,
            usage={
                "input_tokens": actual_input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": actual_input_tokens + output_tokens,
            },
            stop_reason=self._stop_reason(completion),
            resolved_model_id=self.resolved_model_id,
            latency=latency,
            attempts=1,
        )


__all__ = [
    "DEFAULT_VLLM_MAX_CONTEXT_TOKENS",
    "DEFAULT_VLLM_MAX_IMAGES_PER_PROMPT",
    "VLLMQwenBackend",
]
