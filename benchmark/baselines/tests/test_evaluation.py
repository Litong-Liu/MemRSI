from __future__ import annotations

import json
import tempfile
import threading
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from benchmark.baselines.evaluation import (
    DEFAULT_RUBRIC_PATH,
    JudgeEvaluationError,
    JudgeVerdict,
    PredictionAuditError,
    build_judge_cache_key,
    choice_letter_accuracy,
    evaluate_prediction_jsonl,
    exact_match,
    extract_choice_letter,
    normalize_answer,
    parse_judge_json_response,
    read_prediction_jsonl,
    token_f1,
)


@dataclass(frozen=True)
class FakeQA:
    data_name: str
    qa_index: int
    qa_key: str
    question: str
    answer: str
    category: str


def fake_loaded(dataset: str = "fixture", qas: tuple[FakeQA, ...] | None = None):
    if qas is None:
        qas = (
            FakeQA("dialog", 0, "dialog::qa_0000", "Question zero?", "Cats and dogs", "FR"),
            FakeQA("dialog", 1, "dialog::qa_0001", "Question one?", "Blue", "VR"),
        )
    spec = SimpleNamespace(name=dataset, expected=SimpleNamespace(qas=len(qas)))
    return SimpleNamespace(spec=spec, qas=qas)


def prediction_row(
    qa: FakeQA,
    *,
    dataset: str = "fixture",
    answer: str | None = None,
    method: str = "rag",
    model_id: str = "model-a",
):
    return {
        "schema_version": 1,
        "dataset": dataset,
        "data_name": qa.data_name,
        "qa_index": qa.qa_index,
        "qa_key": qa.qa_key,
        "method": method,
        "model_id": model_id,
        "status": "ok",
        "question": qa.question,
        "gold_answer": qa.answer,
        "category": qa.category,
        "system_answer": qa.answer if answer is None else answer,
        "context_hash": "sha256:test-context",
        "generation": {
            "usage": {"input_tokens": 10, "output_tokens": 2},
            "stop_reason": "end_turn",
            "resolved_model_id": model_id,
            "latency": 0.1,
            "attempts": 1,
            "request_id": "request-test",
        },
    }


def write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class LexicalMetricTests(unittest.TestCase):
    def test_repository_normalization_porter_multiset_f1_and_exact_match(self):
        self.assertEqual(normalize_answer("The D1:IMG_001 and 3.14!"), "d1 img_001 3.14")
        # cat/cats stem together; duplicate counts remain significant.
        self.assertAlmostEqual(
            token_f1("The cats, cats and dogs!", "cat dog dog"), 2 / 3
        )
        self.assertEqual(exact_match("The QUICK, fox", "quick fox and the"), 1.0)
        self.assertEqual(exact_match("running", "run"), 0.0)  # EM is deliberately unstemmed.

    def test_memeye_choice_extraction_is_strict(self):
        self.assertEqual(extract_choice_letter("  a \n"), "A")
        for invalid in ("", "A.", "Answer is A", "A or B", "<answer>A</answer>", None):
            with self.subTest(invalid=invalid):
                self.assertIsNone(extract_choice_letter(invalid))
        self.assertEqual(choice_letter_accuracy("b", "B"), 1.0)
        self.assertEqual(choice_letter_accuracy("The answer is B", "B"), 0.0)


class PredictionAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.loaded = fake_loaded()
        self.rows = [prediction_row(qa) for qa in self.loaded.qas]

    def tearDown(self):
        self.temp.cleanup()

    def audit(self, rows):
        path = self.root / "predictions.jsonl"
        write_jsonl(path, rows)
        return read_prediction_jsonl(path, self.loaded)

    def test_complete_canonical_rows_pass(self):
        predictions = self.audit(self.rows)
        self.assertEqual([row.qa_key for row in predictions], [qa.qa_key for qa in self.loaded.qas])

    def test_partial_duplicate_empty_and_errored_runs_fail_closed(self):
        cases = {
            "partial": (self.rows[:1], "incomplete test QA coverage"),
            "duplicate": (self.rows + [self.rows[0]], "duplicate per-QA result"),
            "empty": ([{**self.rows[0], "system_answer": "   "}, self.rows[1]], "system_answer"),
            "errored": ([{**self.rows[0], "status": "error"}, self.rows[1]], "errored rows"),
            "hidden": (
                [
                    {
                        **self.rows[0],
                        "generation": {**self.rows[0]["generation"], "hidden_reasoning": "secret"},
                    },
                    self.rows[1],
                ],
                "non-public/unknown",
            ),
        }
        for name, (rows, message) in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(PredictionAuditError, message):
                self.audit(rows)

    def test_registry_metadata_is_authoritative(self):
        for field, value in (
            ("question", "different"),
            ("gold_answer", "different"),
            ("category", "different"),
            ("qa_index", 99),
        ):
            rows = [{**self.rows[0], field: value}, self.rows[1]]
            with self.subTest(field=field), self.assertRaisesRegex(
                PredictionAuditError, "differs from registry"
            ):
                self.audit(rows)


class CountingJudge:
    def __init__(self, *, fail_answer: str | None = None, missing_answer: str | None = None):
        self.fail_answer = fail_answer
        self.missing_answer = missing_answer
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, request):
        with self.lock:
            self.calls.append(request)
        if request.system_answer == self.fail_answer:
            raise RuntimeError("synthetic provider failure")
        if request.system_answer == self.missing_answer:
            return None
        score = 1.0 if request.system_answer == request.gold_answer else 0.5
        # Extra provider fields are never persisted; only verdict/reason survive.
        return {"verdict": score, "reason": "public outcome", "hidden_reasoning": "secret"}


class JudgeAndAggregationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.loaded = fake_loaded()
        self.predictions = self.root / "predictions.jsonl"
        write_jsonl(self.predictions, [prediction_row(qa) for qa in self.loaded.qas])
        self.cache = self.root / "judge-cache.jsonl"
        self.summary = self.root / "summary.json"

    def tearDown(self):
        self.temp.cleanup()

    def evaluate(self, judge, **kwargs):
        return evaluate_prediction_jsonl(
            self.predictions,
            self.loaded,
            summary_path=self.summary,
            judge_callback=judge,
            judge_model=kwargs.pop("judge_model", "judge-a"),
            judge_config=kwargs.pop("judge_config", {"temperature": 0}),
            judge_cache_path=self.cache,
            judge_workers=2,
            **kwargs,
        )

    def test_cache_key_invalidates_every_required_dimension(self):
        base_args = {
            "judge_model": "judge-a",
            "rubric_hash": "rubric-a",
            "question": "q",
            "gold_answer": "g",
            "system_answer": "a",
            "judge_config": {"temperature": 0},
        }
        base = build_judge_cache_key(**base_args)
        changes = {
            "judge_model": "judge-b",
            "rubric_hash": "rubric-b",
            "question": "q2",
            "gold_answer": "g2",
            "system_answer": "a2",
            "judge_config": {"temperature": 0, "seed": 7},
        }
        for field, changed in changes.items():
            args = {**base_args, field: changed}
            with self.subTest(field=field):
                self.assertNotEqual(build_judge_cache_key(**args), base)

    def test_judge_cache_reuse_and_invalidation(self):
        first = CountingJudge()
        result = self.evaluate(first)
        self.assertEqual(len(first.calls), 2)
        self.assertEqual(result["overall"][0]["judge_mean"], 1.0)
        self.assertIn("impartial judge", first.calls[0].prompt)
        self.assertIn("0, 0.25, 0.5, 0.75, or 1", first.calls[0].prompt)
        self.assertNotIn("Compatibility override", first.calls[0].prompt)
        self.assertEqual(json.loads(self.summary.read_text()), result)

        cached = CountingJudge()
        self.evaluate(cached)
        self.assertEqual(len(cached.calls), 0)

        changed_model = CountingJudge()
        self.evaluate(changed_model, judge_model="judge-b")
        self.assertEqual(len(changed_model.calls), 2)

        changed_config = CountingJudge()
        self.evaluate(changed_config, judge_config={"temperature": 0, "seed": 7})
        self.assertEqual(len(changed_config.calls), 2)

        changed_rubric_path = self.root / "changed-rubric.txt"
        changed_rubric_path.write_text(
            DEFAULT_RUBRIC_PATH.read_text(encoding="utf-8") + "\nRubric revision marker.\n",
            encoding="utf-8",
        )
        changed_rubric = CountingJudge()
        self.evaluate(changed_rubric, judge_rubric_path=changed_rubric_path)
        self.assertEqual(len(changed_rubric.calls), 2)

        cache_rows = [json.loads(line) for line in self.cache.read_text().splitlines()]
        self.assertTrue(cache_rows)
        for row in cache_rows:
            self.assertEqual(
                set(row),
                {
                    "cache_key",
                    "judge_model",
                    "rubric_hash",
                    "question_hash",
                    "gold_answer_hash",
                    "system_answer_hash",
                    "judge_config_hash",
                    "verdict",
                    "reason",
                },
            )
            self.assertNotIn("hidden_reasoning", row)

    def test_five_level_distribution_covers_every_judgment(self):
        class QuarterJudge:
            def __call__(self, request):
                score = 0.25 if request.qa_key.endswith("0000") else 0.75
                return {"verdict": score, "reason": "five-level outcome"}

        result = self.evaluate(QuarterJudge())
        distribution = result["overall"][0]["judge_distribution"]
        self.assertEqual(
            distribution,
            {"0": 0, "0.25": 1, "0.5": 0, "0.75": 1, "1": 0},
        )
        self.assertEqual(sum(distribution.values()), result["overall"][0]["count"])

    def test_any_worker_failure_or_missing_judgment_preserves_old_summary(self):
        rows = [
            prediction_row(self.loaded.qas[0]),
            prediction_row(self.loaded.qas[1], answer="FAIL"),
        ]
        write_jsonl(self.predictions, rows)
        sentinel = '{"old": true}\n'
        self.summary.write_text(sentinel, encoding="utf-8")
        with self.assertRaisesRegex(JudgeEvaluationError, "worker.*failed"):
            self.evaluate(CountingJudge(fail_answer="FAIL"))
        self.assertEqual(self.summary.read_text(encoding="utf-8"), sentinel)

        self.cache.unlink(missing_ok=True)
        with self.assertRaisesRegex(JudgeEvaluationError, "worker.*failed"):
            self.evaluate(CountingJudge(missing_answer="FAIL"))
        self.assertEqual(self.summary.read_text(encoding="utf-8"), sentinel)

    def test_strict_parser_accepts_five_levels_and_rejects_missing_public_judgment(self):
        self.assertEqual(
            parse_judge_json_response('{"verdict": 0.5, "reason": "partial"}'),
            JudgeVerdict(0.5, "partial"),
        )
        self.assertEqual(
            parse_judge_json_response(
                '{"verdict": 0.25, "reason": "poor but relevant"}'
            ),
            JudgeVerdict(0.25, "poor but relevant"),
        )
        self.assertEqual(
            parse_judge_json_response(
                '{"verdict": 0.75, "reason": "minor imperfection"}'
            ),
            JudgeVerdict(0.75, "minor imperfection"),
        )
        for response in (
            '{"verdict": 1}',
            '```json\n{"verdict": 1, "reason": "ok"}\n```',
        ):
            with self.subTest(response=response), self.assertRaises(JudgeEvaluationError):
                parse_judge_json_response(response)


class TestOnlyDenominatorTests(unittest.TestCase):
    def test_mcq_benchmarks_use_only_registry_qas_and_choice_denominator(self):
        qas = (
            FakeQA("test-dialog", 0, "test-dialog::qa_0000", "MCQ zero", "A", "MCQ"),
            FakeQA("test-dialog", 1, "test-dialog::qa_0001", "MCQ one", "B", "MCQ"),
            FakeQA("test-dialog", 2, "test-dialog::qa_0002", "Open", "Blue", "OPEN"),
        )
        for dataset in ("memeye", "personamem"):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as temporary:
                loaded = fake_loaded(dataset, qas)
                root = Path(temporary)
                path = root / "predictions.jsonl"
                rows = [
                    prediction_row(qas[0], dataset=dataset, answer="A"),
                    prediction_row(qas[1], dataset=dataset, answer="Answer is B"),
                    prediction_row(qas[2], dataset=dataset, answer="Blue"),
                ]
                write_jsonl(path, rows)
                summary = evaluate_prediction_jsonl(path, loaded)
                overall = summary["overall"][0]
                self.assertEqual(summary["registry_test_qa_counts"], {dataset: 3})
                self.assertEqual(summary["prediction_rows"], 3)
                self.assertEqual(overall["count"], 3)
                self.assertEqual(overall["choice_letter_count"], 2)
                self.assertEqual(overall["choice_letter_accuracy"], 0.5)
                categories = {row["category"]: row for row in summary["by_category"]}
                self.assertEqual(categories["MCQ"]["count"], 2)
                self.assertNotIn("choice_letter_accuracy", categories["OPEN"])

                # A train/non-test QA can never inflate the denominator.
                train_qa = FakeQA("train-dialog", 0, "train-dialog::qa_0000", "Train?", "A", "MCQ")
                write_jsonl(path, rows + [prediction_row(train_qa, dataset=dataset)])
                with self.assertRaisesRegex(PredictionAuditError, "unknown/non-test QA"):
                    evaluate_prediction_jsonl(path, loaded)


if __name__ == "__main__":
    unittest.main()
