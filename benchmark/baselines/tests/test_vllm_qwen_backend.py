from __future__ import annotations

import base64
import importlib.util
import threading
import tempfile
import types
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from benchmark.baselines.backend import (
    ContextLengthError,
    HiddenReasoningError,
    MalformedModelResponse,
)
from benchmark.baselines.schema import (
    GenerationOptions,
    LocalImageContent,
    Message,
    TextContent,
)
from benchmark.baselines.vllm_qwen_backend import VLLMQwenBackend


class FakeProcessor:
    def __init__(self, input_length: int = 3) -> None:
        self.input_length = input_length
        self.calls: list[tuple[list[dict], dict]] = []
        self.image_modes: list[str] = []
        self.image_sizes: list[tuple[int, int]] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        for message in messages:
            for block in message["content"]:
                if block["type"] == "image":
                    self.image_modes.append(block["image"].mode)
                    self.image_sizes.append(block["image"].size)
        return {"input_ids": [list(range(self.input_length))]}


class FakeSamplingParams:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


def request_output(
    *,
    text: str = "answer",
    prompt_tokens: int = 3,
    output_tokens: int = 2,
    finish_reason: str = "stop",
):
    completion = types.SimpleNamespace(
        text=text,
        token_ids=list(range(output_tokens)),
        finish_reason=finish_reason,
        stop_reason=None,
    )
    return types.SimpleNamespace(
        prompt_token_ids=list(range(prompt_tokens)),
        outputs=[completion],
    )


class FakeEngine:
    def __init__(self, outputs=None) -> None:
        self.outputs = list(outputs or [request_output()])
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return [self.outputs.pop(0)]


class VLLMQwenBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        VLLMQwenBackend._clear_shared_runtimes_for_tests()

    def tearDown(self) -> None:
        VLLMQwenBackend._clear_shared_runtimes_for_tests()

    def backend(
        self,
        *,
        engine: FakeEngine | None = None,
        processor: FakeProcessor | None = None,
        **kwargs,
    ) -> VLLMQwenBackend:
        return VLLMQwenBackend(
            "/mock/Qwen3.8-27B",
            engine=engine or FakeEngine(),
            processor=processor or FakeProcessor(),
            sampling_params_cls=FakeSamplingParams,
            **kwargs,
        )

    def test_greedy_generation_usage_and_template_controls(self) -> None:
        engine = FakeEngine()
        processor = FakeProcessor(input_length=3)
        times = iter([5.0, 5.25])
        backend = self.backend(engine=engine, processor=processor, clock=lambda: next(times))

        result = backend.generate(
            [Message.text("system", "rules"), Message.text("user", "question")],
            GenerationOptions(max_output_tokens=8, greedy=True, seed=7),
        )

        sampling = engine.calls[0]["sampling_params"].kwargs
        self.assertEqual(sampling["temperature"], 0.0)
        self.assertEqual(sampling["max_tokens"], 8)
        self.assertEqual(sampling["seed"], 7)
        self.assertNotIn("top_p", sampling)
        self.assertEqual(
            engine.calls[0]["chat_template_kwargs"],
            {"enable_thinking": False, "reasoning_effort": "medium"},
        )
        self.assertEqual(
            result.usage,
            {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
        )
        self.assertEqual(result.stop_reason, "end_turn")
        self.assertEqual(result.latency, 0.25)
        self.assertEqual(result.attempts, 1)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is not installed")
    def test_multimodal_uses_normalized_rgb_jpeg_data_uri(self) -> None:
        from PIL import Image

        engine = FakeEngine()
        processor = FakeProcessor()
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rgba.png"
            Image.new("RGBA", (1200, 1000), (1, 2, 3, 4)).save(source)
            backend = self.backend(
                engine=engine,
                processor=processor,
                max_image_pixels=10_000,
            )
            backend.generate(
                [
                    Message(
                        "user",
                        [LocalImageContent(source), TextContent("reply")],
                    )
                ],
                GenerationOptions(max_output_tokens=4),
            )

        block = engine.calls[0]["messages"][0]["content"][0]
        data_uri = block["image_url"]["url"]
        self.assertTrue(data_uri.startswith("data:image/jpeg;base64,"))
        encoded = base64.b64decode(data_uri.split(",", 1)[1])
        with Image.open(BytesIO(encoded)) as normalized:
            self.assertEqual(normalized.mode, "RGB")
            self.assertLessEqual(normalized.width * normalized.height, 10_000)
        self.assertEqual(processor.image_modes, ["RGB"])
        self.assertLessEqual(processor.image_sizes[0][0] * processor.image_sizes[0][1], 10_000)

    def test_context_overflow_fails_before_engine_chat(self) -> None:
        engine = FakeEngine()
        backend = self.backend(
            engine=engine,
            processor=FakeProcessor(input_length=8),
            max_context_tokens=10,
        )
        with self.assertRaisesRegex(ContextLengthError, "exceeds context"):
            backend.generate(
                [Message.text("user", "question")],
                GenerationOptions(max_output_tokens=3),
            )
        self.assertEqual(engine.calls, [])

    def test_actual_prompt_token_mismatch_fails_closed(self) -> None:
        engine = FakeEngine([request_output(prompt_tokens=4)])
        backend = self.backend(engine=engine, processor=FakeProcessor(input_length=3))
        with self.assertRaisesRegex(MalformedModelResponse, "token count differs"):
            backend.generate([Message.text("user", "question")])

    def test_hidden_reasoning_is_removed_and_truncation_fails(self) -> None:
        engine = FakeEngine([
            request_output(text="private chain</think> final"),
            request_output(text="private chain only"),
        ])
        backend = self.backend(engine=engine)
        result = backend.generate(
            [Message.text("user", "question")],
            GenerationOptions(thinking=True),
        )
        self.assertEqual(result.text, "final")
        with self.assertRaises(HiddenReasoningError):
            backend.generate(
                [Message.text("user", "question")],
                GenerationOptions(thinking=True),
            )

    def test_image_limit_fails_before_engine_chat(self) -> None:
        engine = FakeEngine()
        backend = self.backend(engine=engine, max_images_per_prompt=1)
        with self.assertRaises(ContextLengthError):
            backend.generate(
                [
                    Message(
                        "user",
                        [LocalImageContent("one.jpg"), LocalImageContent("two.jpg")],
                    )
                ]
            )
        self.assertEqual(engine.calls, [])

    def test_identical_configs_share_one_runtime(self) -> None:
        runtime = types.SimpleNamespace(
            engine=FakeEngine(),
            processor=FakeProcessor(),
            sampling_params_cls=FakeSamplingParams,
            generation_lock=threading.RLock(),
        )
        with patch.object(VLLMQwenBackend, "_create_runtime", return_value=runtime) as create:
            first = VLLMQwenBackend("/mock/Qwen", eager_load=True)
            second = VLLMQwenBackend("/mock/Qwen", eager_load=True)
        self.assertIs(first._runtime, second._runtime)
        create.assert_called_once()

    def test_sampled_zero_temperature_is_rejected_before_load(self) -> None:
        backend = self.backend()
        with self.assertRaisesRegex(ValueError, "temperature > 0"):
            backend.generate(
                [Message.text("user", "question")],
                GenerationOptions(greedy=False, temperature=0.0),
            )


if __name__ == "__main__":
    unittest.main()
