from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import answer  # noqa: E402
import answer_external  # noqa: E402
import common  # noqa: E402


def _conversation(*rounds: tuple[str, str]) -> SimpleNamespace:
    return SimpleNamespace(
        speaker_a="user",
        speaker_b="assistant",
        observations=[
            {"dialogue_id": dialogue_id, "timestamp": "2024-01-01", "text": text}
            for dialogue_id, text in rounds
        ],
    )


def _qa() -> SimpleNamespace:
    return SimpleNamespace(category="AR", question="Where did I go?", question_image=None)


def test_bounded_memory_text_respects_unit_and_total_budgets() -> None:
    text = "x" * (common.MAX_MEMORY_UNIT_CHARS + 10)
    clipped, remaining, truncated = common.bounded_memory_text(text, common.MAX_MEMORY_CHARS)
    assert len(clipped) == common.MAX_MEMORY_UNIT_CHARS and truncated
    assert remaining == common.MAX_MEMORY_CHARS - common.MAX_MEMORY_UNIT_CHARS
    assert common.bounded_memory_text("abc", 0) == ("", 0, True)


def test_local_image_reroots_by_conversation_and_drops_missing_files(tmp_path) -> None:
    (tmp_path / "conv").mkdir()
    (tmp_path / "conv" / "D1_IMG_001.jpg").write_bytes(b"jpg")
    found = common.local_image({"path": "/elsewhere/D1_IMG_001.jpg", "img_id": "D1:IMG_001"}, "conv", tmp_path)
    assert found["path"] == str((tmp_path / "conv" / "D1_IMG_001.jpg").resolve())
    assert common.local_image({"path": "/elsewhere/missing.jpg"}, "conv", tmp_path) is None


def test_ids_of_prefers_explicit_source_rounds() -> None:
    record = {"dialogue_id": "D1:1", "metadata": {"source_dialogue_ids": ["D2:3", "D2:3", "D2:4"]}}
    assert answer.ids_of(record) == ["D2:3", "D2:4"]
    assert answer.ids_of({"dialogue_id": "D1:1", "merged_dialogue_ids": ["D1:2"]}) == ["D1:2", "D1:1"]


def test_evidence_rows_are_deduplicated_in_conversation_order() -> None:
    conversation = _conversation(("D1:1", "first"), ("D1:2", "second"), ("D2:1", "third"))
    units = [{"_source_dialogue_ids": ["D2:1", "D1:1"]}, {"_source_dialogue_ids": ["D1:1", "D9:9"]}]
    rows, missing = answer.evidence_rows(conversation, units)
    assert [row["dialogue_id"] for row in rows] == ["D1:1", "D2:1"]
    assert rows[0]["memory_indices"] == [0, 1]
    assert missing == ["D9:9"]


def test_evidence_prompt_lists_memories_then_source_rounds(tmp_path) -> None:
    conversation = _conversation(("D1:1", "I visited Kyoto."), ("D1:2", "unrelated"))
    units = [{"text": "User visited Kyoto.", "metadata": {"timestamp": "2024-01-01"},
              "_source_dialogue_ids": ["D1:1"]}]
    messages, audit = answer.answer_messages("conv", conversation, _qa(), units, tmp_path, "evidence")
    prompt = "".join(block.text for block in messages[1].content if hasattr(block, "text"))
    assert prompt.index("[Memory 0]") < prompt.index("[Evidence Round D1:1] related_memories: [0]")
    assert "unrelated" not in prompt
    assert audit["evidence_round_count"] == 1 and audit["evidence_enabled"]


def test_external_answer_caps_source_round_text(tmp_path) -> None:
    conversation = _conversation(("D1:1", "a" * 50), ("D1:2", "b" * 50))
    units = [{"text": "memory", "metadata": {}, "_source_dialogue_ids": ["D1:1", "D1:2"]}]
    _, audit = answer_external.answer_messages(
        "conv", conversation, _qa(), units, tmp_path, "evidence",
        evidence_total_char_cap=60, evidence_round_char_cap=40,
    )
    assert audit["evidence_round_count"] == 2
    assert audit["evidence_text_clipped_round_count"] == 2
    assert not audit["memory_text_truncated"]
