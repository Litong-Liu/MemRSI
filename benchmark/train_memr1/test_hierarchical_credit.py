#!/usr/bin/env python3
from __future__ import annotations

import json
import unittest
from dataclasses import replace

from hierarchical_credit import (
    action_object_spans,
    attribute_actions,
    attribution_summary,
    compose_hierarchical_advantages,
    gate_action_attributions,
    token_advantages,
    valid_for_action_span_credit,
    valid_for_policy_credit,
)


class CharacterTokenizer:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        payload = {"input_ids": list(range(len(text)))}
        if return_offsets_mapping:
            payload["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return payload


class HierarchicalCreditTest(unittest.TestCase):
    def setUp(self):
        self.completion = "prefix\n" + json.dumps(
            {
                "actions": [
                    {
                        "operation": "ADD",
                        "target_memory_indices": [],
                        "memory": {
                            "text": "A brace in a string: } and [",
                            "metadata": {
                                "source_dialogue_ids": ["D1:1"],
                                "source_image_ids": [],
                            },
                            "images": [],
                        },
                    },
                    {
                        "operation": "UPDATE",
                        "target_memory_indices": [0],
                        "memory": {
                            "text": "second",
                            "metadata": {
                                "source_dialogue_ids": ["D1:2"],
                                "source_image_ids": ["D1:IMG_1"],
                            },
                            "images": [],
                        },
                    },
                ]
            }
        ) + "\ntrailer"
        self.qas = [
            {"qa_index": 10, "clue": ["D1:1"]},
            {"qa_index": 11, "clue": ["D1:2", "D0:9"]},
            {"qa_index": 12, "clue": ["D1:3"]},
        ]
        self.per_qa = [
            {"qa_index": 10, "f1": 1.0, "retrieved_ids": ["D1:1"]},
            {"qa_index": 11, "f1": 0.5, "retrieved_ids": ["D1:IMG_1"]},
            {"qa_index": 12, "f1": 0.0, "retrieved_ids": []},
        ]

    def test_attribution(self):
        actions = attribute_actions(self.completion, self.qas, self.per_qa)
        self.assertEqual([action.clue_qa_indices for action in actions], [(10,), (11,)])
        self.assertEqual([action.local_score for action in actions], [1.0, 0.5])
        summary = attribution_summary(self.completion, self.qas, self.per_qa)
        self.assertAlmostEqual(summary["action_clue_coverage"], 1.0)
        self.assertAlmostEqual(summary["qa_clue_coverage"], 2 / 3)

    def test_spans_and_token_projection(self):
        spans = action_object_spans(self.completion)
        self.assertEqual(len(spans), 2)
        self.assertTrue(all(self.completion[start] == "{" for start, _ in spans))
        values = token_advantages(CharacterTokenizer(), self.completion, 0.2, [1.0, -1.0])
        self.assertEqual(values[spans[0][0]], 1.0)
        self.assertEqual(values[spans[1][0]], -1.0)
        self.assertEqual(values[0], 0.2)

    def test_span_credit_gate_fails_closed_on_salvaged_outer_array(self):
        self.assertTrue(valid_for_action_span_credit(self.completion, 2))
        malformed = self.completion.rsplit("]", 1)[0]
        self.assertFalse(valid_for_action_span_credit(malformed, 2))
        self.assertFalse(valid_for_action_span_credit(self.completion, 1))

    def test_span_credit_gate_validates_expected_count_type(self):
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            valid_for_action_span_credit(self.completion, -1)
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            valid_for_action_span_credit(self.completion, True)

    def test_composition(self):
        attributions = [
            attribute_actions(self.completion, self.qas, self.per_qa),
            attribute_actions(self.completion, self.qas, [
                {"qa_index": 10, "f1": 0.0, "retrieved_ids": ["D1:1"]},
                {"qa_index": 11, "f1": 0.0, "retrieved_ids": ["D1:2"]},
            ]),
        ]
        credit = compose_hierarchical_advantages(
            session_advantages=[1.0, -1.0],
            attributions=attributions,
            conversation_rewards=[0.8, 0.2],
        )
        self.assertEqual(len(credit), 2)
        self.assertGreater(credit[0].action_advantages[0], credit[1].action_advantages[0])
        self.assertAlmostEqual(credit[0].syntax_advantage, 0.7, places=5)

    def test_duplicate_action_gets_no_local_credit(self):
        payload = json.loads(self.completion[self.completion.find("{") : self.completion.rfind("}") + 1])
        payload["actions"].append(payload["actions"][0])
        actions = attribute_actions(json.dumps(payload), self.qas, self.per_qa)
        self.assertEqual(len(actions), 3)
        self.assertEqual(actions[2].clue_qa_indices, ())
        self.assertEqual(actions[2].local_score, 0.0)
        self.assertTrue(actions[2].is_duplicate)

    def test_truncated_or_guarded_batches_use_validity_gate(self):
        action_log = {"valid_action": True}
        self.assertTrue(valid_for_policy_credit(action_log, {"truncated": False}))
        self.assertFalse(valid_for_policy_credit(action_log, {"truncated": True}))
        self.assertFalse(valid_for_policy_credit(
            {"valid_action": True, "truncated": True}, None
        ))
        self.assertFalse(valid_for_policy_credit(
            action_log, {"stopped_by_guard": True}
        ))
        self.assertFalse(valid_for_policy_credit(
            action_log, {}, stopped_by_guard=True
        ))
        self.assertFalse(valid_for_policy_credit(
            {"valid_action": False}, {"truncated": False}
        ))

    def test_invalid_action_scores_are_masked_before_group_normalization(self):
        actions = attribute_actions(self.completion, self.qas, self.per_qa)
        masked = gate_action_attributions(actions, valid=False)
        self.assertEqual(len(masked), len(actions))
        self.assertTrue(all(row.local_score is None for row in masked))
        self.assertEqual(
            [row.action_index for row in masked],
            [row.action_index for row in actions],
        )
        self.assertEqual(gate_action_attributions(actions, valid=True), tuple(actions))

    def test_v2_masks_actions_without_answer_f1_counterfactual(self):
        payload = {
            "actions": [
                {"operation": "NOOP", "target_memory_indices": [], "memory": None},
                {"operation": "DELETE", "target_memory_indices": [0], "memory": None},
                {"operation": "ADD", "target_memory_indices": [], "memory": {
                    "text": "future-only fact",
                    "metadata": {"source_dialogue_ids": ["D9:9"], "source_image_ids": []},
                    "images": [],
                }},
            ]
        }
        actions = attribute_actions(
            json.dumps(payload), self.qas, self.per_qa, mask_unscored=True
        )
        self.assertEqual([action.local_score for action in actions], [None, None, None])

    def test_v2_action_projection_conserves_action_token_mean(self):
        spans = action_object_spans(self.completion)
        values = token_advantages(
            CharacterTokenizer(), self.completion, 0.25, [2.0, -0.5],
            conserve_action_mean=True,
        )
        action_values = [
            values[index]
            for index in range(len(values))
            if any(start <= index < end for start, end in spans)
        ]
        self.assertAlmostEqual(sum(action_values) / len(action_values), 0.25, places=10)
        self.assertGreater(values[spans[0][0]], values[spans[1][0]])

    def test_v2_returns_weight_to_session_when_other_components_have_zero_variance(self):
        base = attribute_actions(self.completion, self.qas, self.per_qa)
        attributions = [
            [replace(action, local_score=0.5) for action in base],
            [replace(action, local_score=0.5) for action in base],
        ]
        credit = compose_hierarchical_advantages(
            session_advantages=[1.0, -1.0],
            attributions=attributions,
            conversation_rewards=[0.5, 0.5],
            drop_zero_variance_components=True,
        )
        self.assertEqual([row.syntax_advantage for row in credit], [1.0, -1.0])
        self.assertTrue(all(
            value == credit[index].syntax_advantage
            for index, row in enumerate(credit)
            for value in row.action_advantages
        ))


if __name__ == "__main__":
    unittest.main()
