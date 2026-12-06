from __future__ import annotations

import io
import hashlib
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest.mock import patch

from benchmark.baselines.evaluation import JudgeRequest, JudgeVerdict
from benchmark.baselines.judge_bedrock import (
    DEFAULT_JUDGE_MODEL_ID,
    BedrockJudgeError,
    BedrockJudgeTransportError,
    BedrockLlama33Judge,
    main,
    resolve_judge_model_id,
)


def bedrock_response(text: str) -> dict:
    return {
        "output": {
            "message": {
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "private"}}},
                    {"text": text},
                ]
            }
        },
        "usage": {"inputTokens": 20, "outputTokens": 10, "totalTokens": 30},
        "stopReason": "end_turn",
    }


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []
        self.lock = threading.Lock()

    def converse(self, **request):
        with self.lock:
            self.requests.append(request)
            outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class ValidationError(Exception):
    response = {"Error": {"Code": "ValidationException"}}


def judge_request(judge: BedrockLlama33Judge, *, suffix: str = "") -> JudgeRequest:
    return JudgeRequest(
        dataset="fixture",
        qa_key=f"dialog::qa_0000{suffix}",
        question="What color is it?",
        gold_answer="Blue",
        system_answer="Blue",
        prompt="Return the public verdict JSON.",
        judge_model=judge.resolved_model_id,
        judge_config=MappingProxyType(dict(judge.evaluation_config)),
    )


class BedrockJudgeTests(unittest.TestCase):
    def test_profile_resolution_request_shape_and_no_hidden_reasoning(self):
        client = FakeClient(
            [bedrock_response('{"score": 1, "reasoning": "Fully correct."}')]
        )
        judge = BedrockLlama33Judge(
            account_id="123456789012",
            client_factory=lambda: client,
        )
        verdict = judge(judge_request(judge))

        self.assertEqual(verdict, JudgeVerdict(1.0, "Fully correct."))
        self.assertFalse(hasattr(verdict, "reasoning"))
        self.assertEqual(
            client.requests[0],
            {
                "modelId": (
                    "arn:aws:bedrock:us-west-2:123456789012:inference-profile/"
                    "us.meta.llama3-3-70b-instruct-v1:0"
                ),
                "messages": [
                    {
                        "role": "user",
                        "content": [{"text": "Return the public verdict JSON."}],
                    }
                ],
                "inferenceConfig": {"maxTokens": 256, "temperature": 0.0},
            },
        )
        self.assertNotIn("additionalModelRequestFields", client.requests[0])
        self.assertEqual(
            judge.evaluation_config["resolved_model_id"],
            client.requests[0]["modelId"],
        )

    def test_strict_json_schema_failure_is_retried_boundedly(self):
        sleeps = []
        client = FakeClient(
            [
                bedrock_response('{"verdict": 1, "reason": "wrong schema"}'),
                bedrock_response('{"score": 0.5, "reasoning": "Partially correct."}'),
            ]
        )
        judge = BedrockLlama33Judge(
            account_id="123456789012",
            client_factory=lambda: client,
            sleeper=sleeps.append,
            retry_base_seconds=0.25,
        )
        self.assertEqual(judge(judge_request(judge)).verdict, 0.5)
        self.assertEqual(sleeps, [0.25])
        self.assertEqual(len(client.requests), 2)
        retry_prompt = client.requests[1]["messages"][0]["content"][0]["text"]
        self.assertIn("previous response failed local schema validation", retry_prompt)
        self.assertNotIn("wrong schema", retry_prompt)

    def test_invalid_verdict_exhausts_finite_attempts(self):
        client = FakeClient(
            [
                bedrock_response('{"score": 0.3, "reasoning": "invalid level"}')
                for _ in range(6)
            ]
        )
        judge = BedrockLlama33Judge(
            account_id="123456789012",
            client_factory=lambda: client,
            sleeper=lambda _: None,
        )
        with self.assertRaisesRegex(BedrockJudgeError, "exactly one of"):
            judge(judge_request(judge))
        self.assertEqual(len(client.requests), 6)

    def test_output_schedule_periodically_resets_to_base_prompt(self):
        client = FakeClient([
            bedrock_response('{"score": 0.3, "reasoning": "invalid"}')
            for _ in range(4)
        ])
        judge = BedrockLlama33Judge(
            account_id="123456789012",
            client_factory=lambda: client,
            sleeper=lambda _: None,
            max_attempts=4,
        )
        with self.assertRaises(BedrockJudgeError):
            judge(judge_request(judge))
        prompts = [
            item["messages"][0]["content"][0]["text"]
            for item in client.requests
        ]
        self.assertEqual(prompts[0], "Return the public verdict JSON.")
        self.assertIn("previous response failed", prompts[1])
        self.assertIn("previous response failed", prompts[2])
        self.assertEqual(prompts[3], prompts[0])

    def test_transport_retries_do_not_advance_output_prompt_schedule(self):
        class ReadTimeoutError(Exception):
            pass

        sleeps = []
        client = FakeClient([
            ReadTimeoutError("temporary"),
            bedrock_response('{"score": 0.3, "reasoning": "invalid"}'),
            bedrock_response('{"score": 1, "reasoning": "correct"}'),
        ])
        judge = BedrockLlama33Judge(
            account_id="123456789012",
            client_factory=lambda: client,
            sleeper=sleeps.append,
            retry_base_seconds=0.1,
        )
        self.assertEqual(judge(judge_request(judge)).verdict, 1.0)
        prompts = [
            item["messages"][0]["content"][0]["text"]
            for item in client.requests
        ]
        self.assertEqual(prompts[0], prompts[1])
        self.assertIn("previous response failed", prompts[2])
        self.assertEqual(sleeps, [0.1, 0.1])

    def test_transport_budget_is_finite_and_classified_separately(self):
        class ReadTimeoutError(Exception):
            pass

        client = FakeClient([ReadTimeoutError("temporary") for _ in range(4)])
        judge = BedrockLlama33Judge(
            account_id="123456789012",
            client_factory=lambda: client,
            sleeper=lambda _: None,
        )
        with self.assertRaisesRegex(BedrockJudgeTransportError, "transport retries exhausted"):
            judge(judge_request(judge))
        self.assertEqual(len(client.requests), 3)

    def test_retry_recipe_is_part_of_cache_identity(self):
        judge = BedrockLlama33Judge(
            account_id="123456789012",
            client_factory=lambda: FakeClient([]),
        )
        config = dict(judge.evaluation_config)
        self.assertEqual(
            config["output_prompt_schedule"],
            ["base", "repair", "repair", "base", "repair", "repair"],
        )
        self.assertEqual(config["transport_max_attempts_per_output"], 3)
        self.assertEqual(config["sdk_retry_total_max_attempts"], 1)
        self.assertEqual(config["retry_backoff_policy"], "per_class_exponential_v1")
        self.assertEqual(config["prompt_schedule_version"], "base-repair-repair-cycle-v1")
        self.assertEqual(
            config["repair_prompt_sha256"],
            "a2e90d9e3f059f8f0a08d5a9aaa944abe1fc9559995c807d57475cf7a4134264",
        )
        self.assertEqual(
            config["implementation_source_sha256"],
            hashlib.sha256(
                Path("benchmark/baselines/judge_bedrock.py").read_bytes()
            ).hexdigest(),
        )
        self.assertIn("ThrottlingException", config["retryable_provider_error_codes"])
        self.assertIn("ReadTimeoutError", config["retryable_exception_names"])

    def test_nonretryable_provider_error_fails_immediately(self):
        client = FakeClient([ValidationError("bad request")])
        judge = BedrockLlama33Judge(
            account_id="123456789012",
            client_factory=lambda: client,
            sleeper=lambda _: None,
        )
        with self.assertRaises(ValidationError):
            judge(judge_request(judge))
        self.assertEqual(len(client.requests), 1)

    def test_one_callback_is_safe_across_concurrent_workers(self):
        workers = 4
        barrier = threading.Barrier(workers)
        created = []
        lock = threading.Lock()

        class PerThreadClient:
            def converse(self, **_):
                barrier.wait(timeout=5)
                return bedrock_response('{"score": 1, "reasoning": "Correct."}')

        def factory():
            client = PerThreadClient()
            with lock:
                created.append(client)
            return client

        judge = BedrockLlama33Judge(
            account_id="123456789012", client_factory=factory
        )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            verdicts = list(
                executor.map(
                    lambda index: judge(judge_request(judge, suffix=str(index))),
                    range(workers),
                )
            )
        self.assertEqual([item.verdict for item in verdicts], [1.0] * workers)
        self.assertEqual(len(created), workers)

    def test_model_and_config_must_match_cache_identity(self):
        judge = BedrockLlama33Judge(
            account_id="123456789012",
            client_factory=lambda: FakeClient([]),
        )
        wrong_model = replace(judge_request(judge), judge_model="different")
        with self.assertRaisesRegex(BedrockJudgeError, "does not match fixed"):
            judge(wrong_model)

        request = judge_request(judge)
        wrong_config = JudgeRequest(
            dataset=request.dataset,
            qa_key=request.qa_key,
            question=request.question,
            gold_answer=request.gold_answer,
            system_answer=request.system_answer,
            prompt=request.prompt,
            judge_model=request.judge_model,
            judge_config={**request.judge_config, "max_output_tokens": 999},
        )
        with self.assertRaisesRegex(BedrockJudgeError, "does not match"):
            judge(wrong_config)

        wrong_repair_identity = JudgeRequest(
            dataset=request.dataset,
            qa_key=request.qa_key,
            question=request.question,
            gold_answer=request.gold_answer,
            system_answer=request.system_answer,
            prompt=request.prompt,
            judge_model=request.judge_model,
            judge_config={**request.judge_config, "repair_prompt_sha256": "0" * 64},
        )
        with self.assertRaisesRegex(BedrockJudgeError, "does not match"):
            judge(wrong_repair_identity)

    def test_resolution_validation(self):
        self.assertEqual(
            resolve_judge_model_id(
                DEFAULT_JUDGE_MODEL_ID,
                region_name="us-west-2",
                account_id="123456789012",
            ),
            "arn:aws:bedrock:us-west-2:123456789012:inference-profile/"
            + DEFAULT_JUDGE_MODEL_ID,
        )
        with self.assertRaises(ValueError):
            resolve_judge_model_id(
                DEFAULT_JUDGE_MODEL_ID,
                region_name="us-west-2",
                account_id="bad",
            )


class JudgeCliTests(unittest.TestCase):
    def test_lexical_only_never_constructs_bedrock_and_calls_evaluator(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "summary.json"
            loaded = SimpleNamespace(spec=SimpleNamespace(name="fixture"), qas=())
            with (
                patch("benchmark.baselines.judge_bedrock.load_dataset", return_value=loaded),
                patch(
                    "benchmark.baselines.judge_bedrock.evaluate_prediction_jsonl",
                    return_value={"overall": []},
                ) as evaluate,
                patch(
                    "benchmark.baselines.judge_bedrock.BedrockLlama33Judge",
                    side_effect=AssertionError("AWS judge must not be constructed"),
                ),
            ):
                with redirect_stdout(io.StringIO()):
                    status = main(
                        [
                            "--predictions",
                            "predictions.jsonl",
                            "--dataset",
                            "fixture",
                            "--summary",
                            str(summary),
                            "--lexical-only",
                        ]
                    )
            self.assertEqual(status, 0)
            evaluate.assert_called_once_with(
                "predictions.jsonl", loaded, summary_path=str(summary)
            )

    def test_default_cli_uses_only_the_fixed_judge_recipe(self):
        loaded = SimpleNamespace(spec=SimpleNamespace(name="fixture"), qas=())
        with (
            patch("benchmark.baselines.judge_bedrock.load_dataset", return_value=loaded),
            patch(
                "benchmark.baselines.judge_bedrock.BedrockLlama33Judge",
                side_effect=lambda **kwargs: BedrockLlama33Judge(
                    **kwargs, account_id="123456789012", client_factory=lambda: FakeClient([])
                ),
            ),
            patch(
                "benchmark.baselines.judge_bedrock.evaluate_prediction_jsonl",
                return_value={"overall": []},
            ) as evaluate,
            redirect_stdout(io.StringIO()),
        ):
            status = main(
                [
                    "--predictions",
                    "predictions.jsonl",
                    "--dataset",
                    "fixture",
                    "--summary",
                    "summary.json",
                    "--judge-cache",
                    "cache.jsonl",
                    "--judge-workers",
                    "7",
                ]
            )
        self.assertEqual(status, 0)
        _, kwargs = evaluate.call_args
        callback = kwargs["judge_callback"]
        self.assertIsInstance(callback, BedrockLlama33Judge)
        self.assertEqual(
            kwargs["judge_model"],
            "arn:aws:bedrock:us-west-2:123456789012:inference-profile/"
            + DEFAULT_JUDGE_MODEL_ID,
        )
        self.assertEqual(dict(kwargs["judge_config"]), dict(callback.evaluation_config))
        self.assertEqual(kwargs["judge_cache_path"], "cache.jsonl")
        self.assertEqual(kwargs["judge_workers"], 7)


if __name__ == "__main__":
    unittest.main()
