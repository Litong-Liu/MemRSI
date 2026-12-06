from __future__ import annotations

import csv
import json
from pathlib import Path

from benchmark.baselines.datasets import load_dataset
from benchmark.train_memr1.convert_external_benchmarks import convert_personamem


def test_personamem_conversion_preserves_causal_cutoffs(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "converted"
    source.mkdir()
    context_id = "context-abc"
    messages = [
        {"role": "system", "content": "Current user persona: likes quiet places."},
        {"role": "user", "content": "I prefer tea."},
        {"role": "assistant", "content": "I will remember that."},
        {"role": "system", "content": "Current user persona: likes quiet places."},
        {"role": "user", "content": "I now prefer coffee."},
        {"role": "assistant", "content": "Thanks for the update."},
        {"role": "user", "content": "This message is after every tested cutoff."},
    ]
    (source / "shared_contexts_32k.jsonl").write_text(
        json.dumps({context_id: messages}) + "\n"
    )
    fieldnames = [
        "persona_id", "question_id", "question_type", "topic",
        "context_length_in_tokens", "distance_to_ref_in_blocks",
        "distance_to_ref_in_tokens", "num_irrelevant_tokens",
        "user_question_or_message", "correct_answer", "all_options",
        "shared_context_id", "end_index_in_shared_context", "groundtruth_info",
    ]
    rows = [
        {
            "persona_id": "7", "question_id": "q-early",
            "question_type": "acknowledge_latest_preferences", "topic": "food",
            "context_length_in_tokens": "100", "distance_to_ref_in_blocks": "0",
            "distance_to_ref_in_tokens": "10", "num_irrelevant_tokens": "0",
            "user_question_or_message": "What drink do I prefer?",
            "correct_answer": "(a)",
            "all_options": json.dumps(["(a) tea", "(b) coffee", "(c) water", "(d) juice"]),
            "shared_context_id": context_id, "end_index_in_shared_context": "3",
            "groundtruth_info": "Likes tea",
        },
        {
            "persona_id": "7", "question_id": "q-late-1",
            "question_type": "acknowledge_latest_preferences", "topic": "food",
            "context_length_in_tokens": "200", "distance_to_ref_in_blocks": "0",
            "distance_to_ref_in_tokens": "12", "num_irrelevant_tokens": "0",
            "user_question_or_message": "What drink do I prefer now?",
            "correct_answer": "(b)",
            "all_options": repr(["(a) tea", "(b) coffee", "(c) water", "(d) juice"]),
            "shared_context_id": context_id, "end_index_in_shared_context": "6",
            "groundtruth_info": "Likes coffee",
        },
        {
            "persona_id": "7", "question_id": "q-late-2",
            "question_type": "track_full_preference_evolution", "topic": "food",
            "context_length_in_tokens": "200", "distance_to_ref_in_blocks": "1",
            "distance_to_ref_in_tokens": "80", "num_irrelevant_tokens": "0",
            "user_question_or_message": "How did my preference change?",
            "correct_answer": "(c)",
            "all_options": json.dumps(["tea only", "coffee only", "tea to coffee", "no change"]),
            "shared_context_id": context_id, "end_index_in_shared_context": "6",
            "groundtruth_info": "tea then coffee",
        },
    ]
    with (source / "questions_32k.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    convert_personamem(source, output, "32k")
    loaded = load_dataset("personamem", data_root=output)

    assert len(loaded.conversations) == 2
    assert len(loaded.qas) == 3
    assert loaded.audit["counts"] == {
        "sessions": 3,
        "observations": 6,
        "qas": 3,
        "image_refs": 0,
        "question_image_refs": 0,
        "dead_image_refs": 0,
    }
    by_question = {
        qa.qa_key: conversation
        for conversation in loaded.conversations
        for qa in conversation.qas
    }
    early = by_question["q-early"]
    late = by_question["q-late-1"]
    assert len(early.sessions) == 1
    assert len(late.sessions) == 2
    assert "coffee" not in "\n".join(str(row["text"]) for row in early.observations)
    assert "coffee" in "\n".join(str(row["text"]) for row in late.observations)
    assert all("after every tested cutoff" not in str(row["text"]) for row in late.observations)
    assert {qa.answer for qa in loaded.qas} == {"A", "B", "C"}
