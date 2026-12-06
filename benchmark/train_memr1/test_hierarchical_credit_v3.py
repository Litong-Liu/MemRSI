#!/usr/bin/env python3
from __future__ import annotations

import json
import statistics
import unittest

from hierarchical_credit import (
    action_field_spans,
    action_object_spans,
    attribute_action_coalitions,
    coalition_attribution_summary,
    compose_v3_field_advantages,
    decision_behavior_diagnostics,
    group_action_mass_conserving_field_token_advantages,
    group_mean_conserving_field_token_advantages,
    merge_action_coalition_channels,
    prepare_v3_rollout_credit,
    mean_conserving_field_token_advantages,
    retention_causality_diagnostics,
    rollout_coalition_normalized_scores,
    scored_clue_qa_count,
    token_advantages,
)


def _action(operation: str, targets: list[int], memory):
    return {
        "operation": operation,
        "target_memory_indices": targets,
        "memory": memory,
    }


class HierarchicalCreditV3FieldSpansTest(unittest.TestCase):
    def setUp(self) -> None:
        memory = {
            "text": 'literal braces } { and brackets ] [ plus an escaped "quote" and \\ slash',
            "metadata": {"source_dialogue_ids": ["D1:1"], "source_image_ids": []},
            "images": [],
        }
        self.payload = {
            "actions": [
                _action("ADD", [], memory),
                _action("UPDATE", [7], {**memory, "text": "replacement ] }"}),
                _action("DELETE", [2], None),
                _action("NOOP", [], None),
            ]
        }
        self.completion = "reasoning prefix\n" + json.dumps(
            self.payload, ensure_ascii=False, indent=2
        ) + "\nanswer trailer"

    def test_all_operations_have_exact_field_and_value_spans(self) -> None:
        spans = action_field_spans(self.completion)
        self.assertEqual(len(spans), 4)
        for index, (span, expected) in enumerate(zip(spans, self.payload["actions"])):
            action_text = self.completion[slice(*span.action_span)]
            self.assertEqual(json.loads(action_text), expected)
            self.assertEqual(
                json.loads(self.completion[slice(*span.operation_value_span)]),
                expected["operation"],
            )
            self.assertEqual(
                json.loads(self.completion[slice(*span.target_memory_indices_value_span)]),
                expected["target_memory_indices"],
            )
            self.assertEqual(
                [json.loads(self.completion[slice(*item)]) for item in span.target_index_spans],
                expected["target_memory_indices"],
            )
            self.assertEqual(
                json.loads(self.completion[slice(*span.memory_value_span)]),
                expected["memory"],
            )
            self.assertIn('"operation"', self.completion[slice(*span.operation_field_span)])
            self.assertIn(
                '"target_memory_indices"',
                self.completion[slice(*span.target_memory_indices_field_span)],
            )
            self.assertIn('"memory"', self.completion[slice(*span.memory_field_span)])
            self.assertEqual(span.has_memory_payload, index < 2)
            self.assertEqual(bool(span.content_spans), index < 2)

    def test_strings_with_delimiters_and_escaped_quotes_do_not_split_fields(self) -> None:
        spans = action_field_spans(self.completion)
        first_memory = json.loads(self.completion[slice(*spans[0].memory_value_span)])
        self.assertEqual(first_memory, self.payload["actions"][0]["memory"])
        self.assertEqual(len(action_object_spans(self.completion)), 4)

    def test_mean_conserving_projection_separates_decision_and_content(self) -> None:
        spans = action_field_spans(self.completion)
        offsets = [(index, index + 1) for index in range(len(self.completion))]
        baseline = 0.25
        decision = [1.5, 0.9, -0.4, -1.1]
        content = [2.0, -0.5, 99.0, 99.0]
        values = mean_conserving_field_token_advantages(
            offsets, spans, baseline, decision, content
        )

        # Keys and outer JSON syntax stay on the session/syntax channel.
        operation_key = self.completion.index('"operation"') + 1
        memory_key = self.completion.index('"memory"') + 1
        self.assertEqual(values[operation_key], baseline)
        self.assertEqual(values[memory_key], baseline)
        self.assertEqual(values[0], baseline)

        # Operation/target values receive decision credit; memory text receives
        # content credit. DELETE/NOOP nulls intentionally remain syntax-only.
        self.assertNotEqual(values[self.completion.index("ADD")], baseline)
        target_seven = self.completion.index("7", spans[1].target_memory_indices_value_span[0])
        self.assertNotEqual(values[target_seven], baseline)
        content_text = self.completion.index("literal braces")
        self.assertNotEqual(values[content_text], baseline)
        for index in (2, 3):
            start, end = spans[index].memory_value_span
            self.assertTrue(all(value == baseline for value in values[start:end]))

        self.assertAlmostEqual(statistics.fmean(values), baseline, places=12)
        decision_indices = [
            token_index
            for token_index, (start, end) in enumerate(offsets)
            if any(
                start >= span_start and end <= span_end
                for action in spans
                for span_start, span_end in action.decision_spans
            )
        ]
        content_indices = [
            token_index
            for token_index, (start, end) in enumerate(offsets)
            if any(
                start >= span_start and end <= span_end
                for action in spans
                for span_start, span_end in action.content_spans
            )
        ]
        self.assertAlmostEqual(
            sum(values[index] - baseline for index in decision_indices), 0.0, places=10
        )
        self.assertAlmostEqual(
            sum(values[index] - baseline for index in content_indices), 0.0, places=10
        )

    def test_projection_is_pure_and_does_not_change_v1_v2_api(self) -> None:
        spans = action_field_spans(self.completion)
        offsets = [(index, index + 1) for index in range(len(self.completion))]
        first = mean_conserving_field_token_advantages(
            offsets, spans, 0.0, [1.0, 0.5, -0.5, -1.0], [1.0, -1.0, 0.0, 0.0]
        )
        second = mean_conserving_field_token_advantages(
            offsets, spans, 0.0, [1.0, 0.5, -0.5, -1.0], [1.0, -1.0, 0.0, 0.0]
        )
        self.assertEqual(first, second)

        # Existing whole-action APIs retain their signatures and behavior.
        old_spans = action_object_spans(self.completion)
        old_values = token_advantages(
            _CharacterTokenizer(), self.completion, 0.2, [1.0, 0.5, -0.5, -1.0]
        )
        self.assertEqual(len(old_spans), 4)
        self.assertEqual(old_values[old_spans[0][0]], 1.0)

    def test_malformed_and_truncated_json_fail_closed(self) -> None:
        invalid = [
            '{"actions":[{"operation":"ADD","target_memory_indices":[],"memory":{}}',
            '{"actions":[{"operation":"ADD",,"target_memory_indices":[],"memory":{}}]}',
            '{"actions":[{"operation":"ADD","operation":"NOOP",'
            '"target_memory_indices":[],"memory":{}}]}',
            '{"actions":[{"operation":"ADD","target_memory_indices":[],"memory":{},'
            '"extra":1}]}',
            '{"actions":[{"operation":"UPDATE","target_memory_indices":[],"memory":{}}]}',
            '{"actions":[{"operation":"UPDATE","target_memory_indices":[0,1],"memory":{}}]}',
            '{"actions":[{"operation":"DELETE","target_memory_indices":[0,1],"memory":null}]}',
            '{"actions":[{"operation":"DELETE","target_memory_indices":[0],"memory":{}}]}',
            '{"actions":[{"operation":"NOOP","target_memory_indices":[0],"memory":null}]}',
            '{"actions":[{"operation":"ADD","target_memory_indices":[true],"memory":{}}]}',
        ]
        for completion in invalid:
            with self.subTest(completion=completion):
                with self.assertRaises(ValueError):
                    action_field_spans(completion)

    def test_missing_or_ambiguous_root_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "no complete JSON"):
            action_field_spans('{"not_actions": []}')
        valid = json.dumps({"actions": [_action("NOOP", [], None)]})
        with self.assertRaisesRegex(ValueError, "multiple JSON objects"):
            action_field_spans(valid + "\n" + valid)

    def test_projection_validates_lengths_offsets_and_token_coverage(self) -> None:
        spans = action_field_spans(self.completion)
        offsets = [(index, index + 1) for index in range(len(self.completion))]
        with self.assertRaisesRegex(ValueError, "differ in length"):
            mean_conserving_field_token_advantages(
                offsets, spans, 0.0, [1.0], [1.0, 1.0, 1.0, 1.0]
            )
        with self.assertRaisesRegex(ValueError, "ordered and nonnegative"):
            mean_conserving_field_token_advantages(
                [(-1, 0)], spans, 0.0,
                [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0],
            )
        with self.assertRaisesRegex(RuntimeError, "decision field"):
            mean_conserving_field_token_advantages(
                [], spans, 0.0,
                [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0],
            )


class DecisionBehaviorDiagnosticsTest(unittest.TestCase):
    @staticmethod
    def _memory(text: str) -> dict:
        return {"text": text, "metadata": {}, "images": []}

    def test_mixed_multiple_updates_and_add_full_coverage(self) -> None:
        completion = json.dumps({"actions": [
            _action("UPDATE", [0], self._memory("updated zero")),
            _action("UPDATE", [2], self._memory("updated two")),
            _action("ADD", [], self._memory("independent new memory")),
        ]})
        result = decision_behavior_diagnostics(
            completion,
            related_memory_count=3,
            expected_primary_operation="MIXED",
            required_update_target_indices=[0, 2],
        )
        self.assertTrue(result.action_shape_valid)
        self.assertTrue(result.operation_correct)
        self.assertEqual(result.covered_required_update_target_indices, (0, 2))
        self.assertEqual(result.required_target_coverage, 1.0)
        self.assertEqual([row.decision_score for row in result.actions], [1.0, 1.0, 1.0])
        # The dataclass summary is directly JSON-safe and does not claim full
        # recursive manager-schema validation.
        summary = result.to_dict()
        self.assertTrue(summary["action_shape_valid"])
        self.assertNotIn("schema_valid", summary)
        json.dumps(summary)

    def test_missing_required_target_lowers_coverage_without_phantom_action(self) -> None:
        completion = json.dumps({"actions": [
            _action("UPDATE", [0], self._memory("updated zero")),
            _action("ADD", [], self._memory("independent new memory")),
        ]})
        result = decision_behavior_diagnostics(
            completion,
            related_memory_count=3,
            expected_primary_operation="MIXED",
            required_update_target_indices=[0, 2],
        )
        self.assertTrue(result.operation_correct)
        self.assertEqual(result.covered_required_update_target_indices, (0,))
        self.assertEqual(result.required_target_coverage, 0.5)
        self.assertEqual(len(result.actions), 2)
        self.assertTrue(all(row.decision_score == 1.0 for row in result.actions))

    def test_wrong_operation_and_out_of_range_are_bounded_negative(self) -> None:
        wrong = decision_behavior_diagnostics(
            json.dumps({"actions": [
                _action("DELETE", [0], None),
            ]}),
            related_memory_count=2,
            expected_primary_operation="UPDATE",
            required_update_target_indices=[0],
        )
        self.assertFalse(wrong.operation_correct)
        self.assertEqual(wrong.required_target_coverage, 0.0)
        self.assertEqual(wrong.actions[0].decision_score, -1.0)

        out_of_range = decision_behavior_diagnostics(
            json.dumps({"actions": [
                _action("UPDATE", [3], self._memory("bad target")),
            ]}),
            related_memory_count=2,
            expected_primary_operation="UPDATE",
            required_update_target_indices=[0],
        )
        self.assertTrue(out_of_range.action_shape_valid)
        self.assertFalse(out_of_range.target_range_valid)
        self.assertFalse(out_of_range.actions[0].target_range_valid)
        self.assertEqual(out_of_range.actions[0].decision_score, -1.0)

    def test_duplicate_action_is_reported_and_second_score_is_negative(self) -> None:
        repeated = _action("UPDATE", [1], self._memory("same mutation"))
        result = decision_behavior_diagnostics(
            json.dumps({"actions": [repeated, repeated]}),
            related_memory_count=2,
            expected_primary_operation="UPDATE",
            required_update_target_indices=[1],
        )
        self.assertTrue(result.has_duplicate_actions)
        self.assertEqual(result.duplicate_action_count, 1)
        self.assertFalse(result.actions[0].is_duplicate)
        self.assertTrue(result.actions[1].is_duplicate)
        self.assertEqual(result.actions[0].decision_score, 1.0)
        self.assertEqual(result.actions[1].decision_score, -1.0)

    def test_natural_contract_never_invents_labels_or_scores(self) -> None:
        completion = json.dumps({"actions": [
            _action("UPDATE", [0], self._memory("natural update")),
            _action("ADD", [], self._memory("natural add")),
        ]})
        result = decision_behavior_diagnostics(completion, related_memory_count=2)
        self.assertTrue(result.action_shape_valid)
        self.assertTrue(result.target_range_valid)
        self.assertFalse(result.has_duplicate_actions)
        self.assertIsNone(result.expected_primary_operation)
        self.assertIsNone(result.operation_correct)
        self.assertIsNone(result.required_target_coverage)
        for action in result.actions:
            self.assertIsNone(action.operation_correct)
            self.assertIsNone(action.required_update_target_hit)
            self.assertIsNone(action.decision_score)

        repeated = _action("UPDATE", [4], self._memory("natural bad target"))
        objective_only = decision_behavior_diagnostics(
            json.dumps({"actions": [repeated, repeated]}), related_memory_count=2
        )
        self.assertTrue(objective_only.action_shape_valid)
        self.assertFalse(objective_only.target_range_valid)
        self.assertTrue(objective_only.has_duplicate_actions)
        self.assertEqual(objective_only.duplicate_action_count, 1)
        self.assertTrue(all(row.decision_score is None for row in objective_only.actions))

    def test_malformed_completion_fails_closed_without_salvage(self) -> None:
        result = decision_behavior_diagnostics(
            '{"actions":[{"operation":"UPDATE","target_memory_indices":[0],',
            related_memory_count=1,
            expected_primary_operation="UPDATE",
            required_update_target_indices=[0],
        )
        self.assertFalse(result.action_shape_valid)
        self.assertFalse(result.target_range_valid)
        self.assertIsNone(result.has_duplicate_actions)
        self.assertFalse(result.operation_correct)
        self.assertEqual(result.required_target_coverage, 0.0)
        self.assertEqual(result.actions, ())
        self.assertIsNotNone(result.parse_error)

        extra_top_level = decision_behavior_diagnostics(
            json.dumps({"actions": [_action("NOOP", [], None)], "extra": True}),
            related_memory_count=1,
        )
        self.assertFalse(extra_top_level.action_shape_valid)
        self.assertEqual(extra_top_level.actions, ())

    def test_invalid_synthetic_contract_is_rejected(self) -> None:
        valid = json.dumps({"actions": [_action("NOOP", [], None)]})
        with self.assertRaisesRegex(ValueError, "require expected operation"):
            decision_behavior_diagnostics(
                valid, related_memory_count=1, required_update_target_indices=[0]
            )
        with self.assertRaisesRegex(ValueError, "must be unique"):
            decision_behavior_diagnostics(
                valid,
                related_memory_count=2,
                expected_primary_operation="UPDATE",
                required_update_target_indices=[0, 0],
            )


class CoalitionActionAttributionTest(unittest.TestCase):
    @staticmethod
    def _memory(text: str, sources: list[str]) -> dict:
        return {
            "text": text,
            "metadata": {"source_dialogue_ids": sources},
            "images": [],
        }

    @staticmethod
    def _completion(actions: list[dict]) -> str:
        return json.dumps({"actions": actions}, separators=(",", ":"))

    def test_two_action_multiclue_reward_is_conserved(self) -> None:
        completion = self._completion([
            _action("ADD", [], self._memory("first", ["D1:1"])),
            _action("ADD", [], self._memory("second", ["D1:2"])),
        ])
        qas = [{"qa_index": 0, "clue": ["D1:1", "D1:2"]}]
        scores = [{
            "qa_index": 0,
            "f1": 0.8,
            "retrieved_ids": ["D1:1", "D1:2"],
        }]
        result = attribute_action_coalitions(completion, qas, scores)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0].local_score, 0.4)
        self.assertAlmostEqual(result[1].local_score, 0.4)
        allocated = sum(
            row.reward_contribution or 0.0
            for action in result for row in action.contributions
        )
        self.assertAlmostEqual(allocated, 0.8)

    def test_shared_clue_is_split_and_missing_clue_limits_credit(self) -> None:
        completion = self._completion([
            _action("ADD", [], self._memory("first", ["D1:1"])),
            _action("ADD", [], self._memory("same", ["D1:1"])),
        ])
        qas = [{"qa_index": 0, "clue": ["D1:1", "D1:2"]}]
        scores = [{"qa_index": 0, "f1": 0.8, "retrieved_ids": ["D1:1"]}]
        result = attribute_action_coalitions(completion, qas, scores)
        self.assertAlmostEqual(result[0].local_score, 0.2)
        self.assertAlmostEqual(result[1].local_score, 0.2)
        summary = coalition_attribution_summary(completion, qas, scores)
        self.assertEqual(summary["qa_clue_coverage"], {"0": 0.5})
        self.assertAlmostEqual(summary["qa_allocated_reward"]["0"], 0.4)

    def test_duplicate_is_removed_from_coalition(self) -> None:
        repeated = _action("ADD", [], self._memory("same", ["D1:1"]))
        completion = self._completion([repeated, repeated])
        qas = [{"qa_index": 0, "clue": ["D1:1"]}]
        scores = [{"qa_index": 0, "f1": 0.7, "retrieved_ids": ["D1:1"]}]
        result = attribute_action_coalitions(completion, qas, scores)
        self.assertAlmostEqual(result[0].local_score, 0.7)
        self.assertFalse(result[0].is_duplicate)
        self.assertEqual(result[1].local_score, 0.0)
        self.assertTrue(result[1].is_duplicate)
        self.assertEqual(result[1].contributions, ())

    def test_natural_data_has_evidence_but_no_fabricated_score(self) -> None:
        completion = self._completion([
            _action("ADD", [], self._memory("natural", ["D1:1"])),
        ])
        qas = [{"qa_index": 0, "clue": ["D1:1"]}]
        result = attribute_action_coalitions(completion, qas)
        self.assertIsNone(result[0].local_score)
        self.assertEqual(result[0].contributions[0].evidence_share, 1.0)
        self.assertIsNone(result[0].contributions[0].reward_contribution)

        partially_scored = attribute_action_coalitions(completion, qas, [])
        self.assertIsNone(partially_scored[0].local_score)
        self.assertIsNone(
            partially_scored[0].contributions[0].reward_contribution
        )

    def test_malformed_completion_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            attribute_action_coalitions(
                '{"actions":[{"operation":"ADD",',
                [{"qa_index": 0, "clue": ["D1:1"]}],
                [{"qa_index": 0, "f1": 1.0, "retrieved_ids": ["D1:1"]}],
            )

    def test_current_and_retention_channels_merge_by_qa_mass(self) -> None:
        completion = self._completion([
            _action("ADD", [], self._memory("shared", ["D1:1", "D0:1"])),
        ])
        current_qas = [
            {"qa_index": 0, "clue": ["D1:1"]},
            {"qa_index": 1, "clue": ["D1:9"]},
        ]
        current_scores = [
            {"qa_index": 0, "f1": 0.8, "retrieved_ids": ["D1:1"]},
            {"qa_index": 1, "f1": 0.2, "retrieved_ids": []},
        ]
        retention_qas = [{"qa_index": 0, "clue": ["D0:1"]}]
        retention_scores = [
            {"qa_index": 0, "f1": 0.4, "retrieved_ids": ["D0:1"]}
        ]
        current = attribute_action_coalitions(
            completion, current_qas, current_scores, qa_channel="current"
        )
        retention = attribute_action_coalitions(
            completion, retention_qas, retention_scores, qa_channel="retention"
        )
        merged = merge_action_coalition_channels([
            (
                "current", current,
                scored_clue_qa_count(current_qas, current_scores),
            ),
            (
                "retention", retention,
                scored_clue_qa_count(retention_qas, retention_scores),
            ),
        ])
        self.assertEqual(len(merged), 1)
        # Three scored QAs total; one current QA contributes .8 and one
        # retention QA contributes .4. The uncovered current QA contributes 0.
        self.assertAlmostEqual(merged[0].local_score, 1.2 / 3.0)
        self.assertEqual(
            [row.qa_channel for row in merged[0].contributions],
            ["current", "retention"],
        )

    def test_channel_merge_rejects_misaligned_actions(self) -> None:
        first_completion = self._completion([
            _action("ADD", [], self._memory("one", ["D1:1"])),
        ])
        second_completion = self._completion([
            _action("UPDATE", [0], self._memory("two", ["D1:1"])),
        ])
        qas = [{"qa_index": 0, "clue": ["D1:1"]}]
        scores = [{"qa_index": 0, "f1": 1.0, "retrieved_ids": ["D1:1"]}]
        first = attribute_action_coalitions(
            first_completion, qas, scores, qa_channel="current"
        )
        second = attribute_action_coalitions(
            second_completion, qas, scores, qa_channel="retention"
        )
        with self.assertRaisesRegex(ValueError, "same actions"):
            merge_action_coalition_channels([
                ("current", first, 1), ("retention", second, 1)
            ])


class V3RolloutPreparationTest(unittest.TestCase):
    @staticmethod
    def _memory(text: str, sources: list[str]) -> dict:
        return {
            "text": text,
            "metadata": {"source_dialogue_ids": sources},
            "images": [],
        }

    def test_combines_current_retention_and_exact_decision_contract(self) -> None:
        completion = json.dumps({"actions": [
            _action(
                "UPDATE", [0],
                self._memory("updated", ["D1:1", "D0:1"]),
            ),
            _action("ADD", [], self._memory("new", ["D2:1"])),
        ]})
        prepared = prepare_v3_rollout_credit(
            completion=completion,
            action_log={"valid_action": True, "truncated": False},
            behavior={"truncated": False},
            current_qa_group=[{"qa_index": 0, "clue": ["D1:1"]}],
            current_per_qa=[{
                "qa_index": 0, "f1": 0.8, "retrieved_ids": ["D1:1"]
            }],
            retention_qa_group=[{"qa_index": 0, "clue": ["D0:1"]}],
            retention_per_qa=[{
                "qa_index": 0, "f1": 0.4, "retrieved_ids": ["D0:1"]
            }],
            related_memory_count=1,
            expected_primary_operation="MIXED",
            required_update_target_indices=[0],
        )
        self.assertTrue(prepared.valid_for_credit)
        self.assertEqual(len(prepared.field_spans), 2)
        self.assertEqual(prepared.current_scored_qas, 1)
        self.assertEqual(prepared.retention_scored_qas, 1)
        self.assertAlmostEqual(prepared.content_scores[0], 0.6)
        self.assertIsNone(prepared.content_scores[1])
        self.assertEqual(prepared.decision_scores, (1.0, 1.0))
        self.assertEqual(
            [
                contribution.qa_channel
                for contribution in prepared.content_attributions[0].contributions
            ],
            ["current", "retention"],
        )
        json.dumps(prepared.to_dict())

    def test_natural_rollout_does_not_invent_decision_labels(self) -> None:
        completion = json.dumps({"actions": [
            _action("ADD", [], self._memory("fact", ["D1:1"])),
        ]})
        prepared = prepare_v3_rollout_credit(
            completion=completion,
            action_log={"valid_action": True},
            behavior={},
            current_qa_group=[{"qa_index": 0, "clue": ["D1:1"]}],
            current_per_qa=[{
                "qa_index": 0, "f1": 1.0, "retrieved_ids": ["D1:1"]
            }],
            related_memory_count=0,
        )
        self.assertTrue(prepared.valid_for_credit)
        self.assertEqual(prepared.decision_scores, (None,))

    def test_executor_or_strict_shape_failure_returns_no_local_credit(self) -> None:
        valid_completion = json.dumps({"actions": [
            _action("NOOP", [], None),
        ]})
        executor_failed = prepare_v3_rollout_credit(
            completion=valid_completion,
            action_log={"valid_action": False},
            behavior={},
            current_qa_group=[],
            current_per_qa=[],
            related_memory_count=0,
        )
        self.assertFalse(executor_failed.valid_for_credit)
        self.assertEqual(executor_failed.field_spans, ())

        malformed = prepare_v3_rollout_credit(
            completion='{"actions":[{"operation":"NOOP",',
            action_log={"valid_action": True},
            behavior={},
            current_qa_group=[],
            current_per_qa=[],
            related_memory_count=0,
        )
        self.assertFalse(malformed.valid_for_credit)
        self.assertEqual(malformed.content_scores, ())
        self.assertIsNotNone(malformed.parse_error)


class V3CreditCompositionTest(unittest.TestCase):
    def test_rollout_coalition_normalization_preserves_better_split_rollout(self) -> None:
        scores = [[0.25, 0.25, 0.25, 0.25], [0.5]]
        normalized_scores = rollout_coalition_normalized_scores(scores)
        self.assertGreater(sum(normalized_scores[0]), 0.0)
        self.assertLess(sum(normalized_scores[1]), 0.0)
        self.assertAlmostEqual(
            sum(normalized_scores[0]), -sum(normalized_scores[1]), places=5
        )

        flat = compose_v3_field_advantages(
            session_advantages=[0.0, 0.0],
            content_scores=scores,
            decision_scores=[[None] * 4, [None]],
            session_weight=0.0,
            content_weight=1.0,
            conversation_weight=0.0,
            decision_weight=0.0,
            content_normalization="flat_action",
        )
        conserved = compose_v3_field_advantages(
            session_advantages=[0.0, 0.0],
            content_scores=scores,
            decision_scores=[[None] * 4, [None]],
            session_weight=0.0,
            content_weight=1.0,
            conversation_weight=0.0,
            decision_weight=0.0,
            content_normalization="rollout_coalition",
        )
        self.assertLess(sum(flat.rollouts[0].content_advantages), 0.0)
        self.assertGreater(sum(flat.rollouts[1].content_advantages), 0.0)
        self.assertGreater(sum(conserved.rollouts[0].content_advantages), 0.0)
        self.assertLess(sum(conserved.rollouts[1].content_advantages), 0.0)

    def test_rollout_coalition_ignores_fully_unscored_rollouts(self) -> None:
        values = rollout_coalition_normalized_scores(
            [[1.0], [None, None], [0.0]]
        )
        self.assertGreater(values[0][0], 0.0)
        self.assertEqual(values[1], [0.0, 0.0])
        self.assertLess(values[2][0], 0.0)
        self.assertAlmostEqual(values[0][0], -values[2][0], places=5)

    def test_active_channels_keep_masks_and_requested_weights(self) -> None:
        result = compose_v3_field_advantages(
            session_advantages=[-1.0, 1.0],
            content_scores=[[0.2, None], [0.8]],
            decision_scores=[[-1.0, None], [1.0]],
            conversation_rewards=[0.1, 0.9],
        )
        self.assertEqual(
            result.active_channels,
            ("session", "content", "conversation", "decision"),
        )
        self.assertEqual(result.rollouts[0].content_masks, (True, False))
        self.assertEqual(result.rollouts[0].decision_masks, (True, False))
        self.assertEqual(result.rollouts[1].content_masks, (True,))
        self.assertEqual(len(result.rollouts[0].content_advantages), 2)
        self.assertEqual(len(result.rollouts[1].content_advantages), 1)
        self.assertEqual(
            len(result.rollouts[0].content_advantages),
            len(result.rollouts[0].content_masks),
        )
        self.assertAlmostEqual(result.effective_weights.session, 0.50)
        self.assertAlmostEqual(result.effective_weights.content, 0.20)
        self.assertAlmostEqual(result.effective_weights.conversation, 0.15)
        self.assertAlmostEqual(result.effective_weights.decision, 0.15)
        json.dumps(result.to_dict())

    def test_zero_variance_channels_are_dropped_and_renormalized(self) -> None:
        result = compose_v3_field_advantages(
            session_advantages=[-1.0, 1.0],
            content_scores=[[0.5], [0.5]],
            decision_scores=[[None], [None]],
            conversation_rewards=[0.2, 0.2],
        )
        self.assertEqual(result.active_channels, ("session",))
        self.assertEqual(result.effective_weights.session, 1.0)
        self.assertEqual(result.effective_weights.content, 0.0)
        self.assertEqual(result.rollouts[0].syntax_advantage, -1.0)
        self.assertFalse(result.rollouts[0].content_masks[0])

    def test_all_inactive_returns_explicit_zero_credit(self) -> None:
        result = compose_v3_field_advantages(
            session_advantages=[0.0, 0.0],
            content_scores=[[None], [None]],
            decision_scores=[[None], [None]],
            conversation_rewards=[0.4, 0.4],
        )
        self.assertEqual(result.active_channels, ())
        self.assertEqual(result.effective_weights.session, 0.0)
        self.assertTrue(all(row.syntax_advantage == 0.0 for row in result.rollouts))

    def test_invalid_shapes_and_weights_fail(self) -> None:
        with self.assertRaisesRegex(ValueError, "action counts differ"):
            compose_v3_field_advantages(
                [0.0, 1.0], [[0.1], [0.2]], [[0.1], []]
            )
        with self.assertRaisesRegex(ValueError, "sum to one"):
            compose_v3_field_advantages(
                [0.0, 1.0], [[0.1], [0.2]], [[0.1], [0.2]],
                session_weight=0.4,
            )
        with self.assertRaisesRegex(ValueError, "content_normalization"):
            compose_v3_field_advantages(
                [0.0, 1.0], [[0.1], [0.2]], [[None], [None]],
                content_normalization="unknown",
            )

    def test_zero_weight_channel_is_not_projected(self) -> None:
        result = compose_v3_field_advantages(
            session_advantages=[-1.0, 1.0],
            content_scores=[[0.0], [1.0]],
            decision_scores=[[None], [None]],
            session_weight=0.8,
            content_weight=0.0,
            conversation_weight=0.2,
            decision_weight=0.0,
        )
        self.assertEqual(result.active_channels, ("session",))
        self.assertFalse(result.rollouts[0].content_masks[0])
        self.assertEqual(result.effective_weights.session, 1.0)


class RetentionCausalityDiagnosticsTest(unittest.TestCase):
    @staticmethod
    def _completion(source: str) -> str:
        memory = {
            "text": "retained",
            "metadata": {"source_dialogue_ids": [source]},
            "images": [],
        }
        return json.dumps({"actions": [_action("ADD", [], memory)]})

    def test_varying_reward_without_evidence_is_warned_not_rejected(self) -> None:
        qas = [{"qa_index": 0, "clue": ["OLD:1"]}]
        scores = [{"qa_index": 0, "f1": 0.5, "retrieved_ids": []}]
        attributions = [
            attribute_action_coalitions(self._completion("NEW:1"), qas, scores),
            attribute_action_coalitions(self._completion("NEW:2"), qas, scores),
        ]
        result = retention_causality_diagnostics([0.2, 0.8], attributions)
        self.assertTrue(result.conversation_channel_active)
        self.assertEqual(result.actions_with_retention_evidence, 0)
        self.assertEqual(
            result.warning, "retention_variance_unlocalized_to_clue_actions"
        )

    def test_clue_linked_action_localizes_retention_signal(self) -> None:
        qas = [{"qa_index": 0, "clue": ["OLD:1"]}]
        scores = [{"qa_index": 0, "f1": 0.7, "retrieved_ids": ["OLD:1"]}]
        attributions = [
            attribute_action_coalitions(self._completion("OLD:1"), qas, scores),
            attribute_action_coalitions(self._completion("OLD:1"), qas, scores),
        ]
        result = retention_causality_diagnostics([0.2, 0.8], attributions)
        self.assertEqual(result.actions_with_retention_evidence, 2)
        self.assertIsNone(result.warning)

    def test_constant_reward_disables_channel(self) -> None:
        result = retention_causality_diagnostics([0.4, 0.4], [[], []])
        self.assertFalse(result.conversation_channel_active)
        self.assertIsNone(result.warning)

    def test_rollout_shape_mismatch_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "differ"):
            retention_causality_diagnostics([0.1], [[], []])


class V3GroupProjectionTest(unittest.TestCase):
    @staticmethod
    def _memory(text: str) -> dict:
        return {"text": text, "metadata": {}, "images": []}

    @staticmethod
    def _offsets(text: str) -> list[tuple[int, int]]:
        return [(index, index + 1) for index in range(len(text))]

    def test_single_action_local_credit_survives_group_centering(self) -> None:
        completions = [
            json.dumps({"actions": [_action("ADD", [], self._memory("same"))]}),
            json.dumps({"actions": [_action("ADD", [], self._memory("same"))]}),
        ]
        spans = [action_field_spans(value) for value in completions]
        output = group_mean_conserving_field_token_advantages(
            [self._offsets(value) for value in completions],
            spans,
            syntax_advantages=[0.0, 0.0],
            decision_advantages=[[0.0], [0.0]],
            content_advantages=[[1.0], [-1.0]],
            decision_masks=[[False], [False]],
            content_masks=[[True], [True]],
        )
        for completion_index, expected in enumerate((1.0, -1.0)):
            start, end = spans[completion_index][0].memory_value_span
            values = [
                output[completion_index][index]
                for index in range(start, end)
            ]
            self.assertTrue(values)
            self.assertTrue(all(value == expected for value in values))
        assigned_sum = sum(
            output[completion_index][index]
            for completion_index in range(2)
            for index in range(
                spans[completion_index][0].memory_value_span[0],
                spans[completion_index][0].memory_value_span[1],
            )
        )
        self.assertAlmostEqual(assigned_sum, 0.0)

    def test_unscored_action_stays_at_syntax_baseline(self) -> None:
        first = json.dumps({"actions": [
            _action("ADD", [], self._memory("same")),
            _action("ADD", [], self._memory("same")),
        ]})
        second = json.dumps({"actions": [
            _action("ADD", [], self._memory("same")),
        ]})
        completions = [first, second]
        spans = [action_field_spans(value) for value in completions]
        output = group_mean_conserving_field_token_advantages(
            [self._offsets(value) for value in completions],
            spans,
            syntax_advantages=[0.0, 0.0],
            decision_advantages=[[0.0, 0.0], [0.0]],
            content_advantages=[[1.0, 99.0], [-1.0]],
            decision_masks=[[False, False], [False]],
            content_masks=[[True, False], [True]],
        )
        masked_start, masked_end = spans[0][1].memory_value_span
        self.assertTrue(all(
            output[0][index] == 0.0
            for index in range(masked_start, masked_end)
        ))

    def test_unequal_field_lengths_conserve_token_weighted_group_mean(self) -> None:
        completions = [
            json.dumps({"actions": [_action("ADD", [], self._memory("x"))]}),
            json.dumps({"actions": [
                _action("ADD", [], self._memory("a much longer payload"))
            ]}),
        ]
        spans = [action_field_spans(value) for value in completions]
        output = group_mean_conserving_field_token_advantages(
            [self._offsets(value) for value in completions],
            spans,
            syntax_advantages=[0.0, 0.0],
            decision_advantages=[[0.0], [0.0]],
            content_advantages=[[1.0], [-1.0]],
            decision_masks=[[False], [False]],
            content_masks=[[True], [True]],
        )
        residuals = []
        for completion_index in range(2):
            start, end = spans[completion_index][0].memory_value_span
            residuals.extend(output[completion_index][start:end])
        self.assertTrue(residuals)
        self.assertAlmostEqual(sum(residuals), 0.0, places=10)

    def test_action_mass_projection_equalizes_unequal_payload_lengths(self) -> None:
        completions = [
            json.dumps({"actions": [_action("ADD", [], self._memory("x"))]}),
            json.dumps({"actions": [
                _action("ADD", [], self._memory("a much longer payload " * 8))
            ]}),
        ]
        spans = [action_field_spans(value) for value in completions]
        output = group_action_mass_conserving_field_token_advantages(
            [self._offsets(value) for value in completions],
            spans,
            syntax_advantages=[0.0, 0.0],
            decision_advantages=[[0.0], [0.0]],
            content_advantages=[[1.0], [-1.0]],
            decision_masks=[[False], [False]],
            content_masks=[[True], [True]],
        )
        masses = []
        for completion_index in range(2):
            start, end = spans[completion_index][0].memory_value_span
            masses.append(sum(output[completion_index][start:end]))
        self.assertGreater(masses[0], 0.0)
        self.assertLess(masses[1], 0.0)
        self.assertAlmostEqual(masses[0], -masses[1], places=10)
        self.assertAlmostEqual(sum(masses), 0.0, places=10)

    def test_action_mass_projection_keeps_masked_action_at_baseline(self) -> None:
        completion = json.dumps({"actions": [
            _action("ADD", [], self._memory("first")),
            _action("ADD", [], self._memory("masked long payload")),
        ]})
        other = json.dumps({"actions": [
            _action("ADD", [], self._memory("other")),
        ]})
        spans = [action_field_spans(completion), action_field_spans(other)]
        output = group_action_mass_conserving_field_token_advantages(
            [self._offsets(completion), self._offsets(other)],
            spans,
            syntax_advantages=[0.25, -0.25],
            decision_advantages=[[0.0, 0.0], [0.0]],
            content_advantages=[[1.0, 99.0], [-1.0]],
            decision_masks=[[False, False], [False]],
            content_masks=[[True, False], [True]],
        )
        start, end = spans[0][1].memory_value_span
        self.assertTrue(all(output[0][index] == 0.25 for index in range(start, end)))

    def test_action_mass_projection_prevents_decision_token_dilution(self) -> None:
        completions = [
            json.dumps({"actions": [
                _action("ADD", [], self._memory("short"))
            ]}),
            json.dumps({"actions": [
                _action("ADD", [], self._memory("long payload " * 20))
            ]}),
        ]
        spans = [action_field_spans(value) for value in completions]
        output = group_action_mass_conserving_field_token_advantages(
            [self._offsets(value) for value in completions],
            spans,
            syntax_advantages=[0.0, 0.0],
            decision_advantages=[[1.0], [-1.0]],
            content_advantages=[[1.0], [-1.0]],
            decision_masks=[[True], [True]],
            content_masks=[[True], [True]],
        )

        channel_masses = {"decision": [], "content": []}
        for completion_index, actions in enumerate(spans):
            for channel, action_spans in (
                ("decision", actions[0].decision_spans),
                ("content", actions[0].content_spans),
            ):
                indices = [
                    index
                    for index in range(len(completions[completion_index]))
                    if any(start <= index and index + 1 <= end for start, end in action_spans)
                ]
                channel_masses[channel].append(sum(
                    output[completion_index][index] for index in indices
                ))
        self.assertAlmostEqual(
            abs(channel_masses["decision"][0]),
            abs(channel_masses["content"][0]),
            places=10,
        )
        self.assertAlmostEqual(sum(channel_masses["decision"]), 0.0, places=10)
        self.assertAlmostEqual(sum(channel_masses["content"]), 0.0, places=10)


class _CharacterTokenizer:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        payload = {"input_ids": list(range(len(text)))}
        if return_offsets_mapping:
            payload["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return payload


if __name__ == "__main__":
    unittest.main()
