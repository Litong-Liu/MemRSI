import copy
import json

import pytest

from benchmark.memengine.operation import memory_manager as mm


def _related():
    return [
        {
            "text": "Avery's paper deadline is July 25, 2025.",
            "metadata": {
                "main_subject": "Avery's paper",
                "participants": ["Avery"],
                "event_time": {"value": "2025-07-25", "type": "explicit"},
                "temporal_status": "current",
                "retrieval_keywords": ["Avery", "paper deadline", "July 25"],
                "source_dialogue_ids": ["D1:2"],
                "source_image_ids": [],
            },
            "images": [],
            "_record_index": 7,
        }
    ]


def _observation():
    return {"text": "Avery says the deadline has changed.", "dialogue_id": "D2:1"}


def test_mode_off_is_exact_parent_prompt(monkeypatch):
    monkeypatch.delenv("MEMORY_R1_RECONCILIATION_PACKET", raising=False)
    prompt = mm.build_manager_prompt(_observation(), _related(), max_text_chars=700)
    expected_memory = mm.format_memory_block(_related()[0], 0, 700)
    expected = (
        f"{mm.MANAGER_SYSTEM_PROMPT}\n\n"
        f"Existing memories:\n{expected_memory}\n\n"
        f"New incoming conversation:\n"
        f"{mm.format_observation_block(_observation(), 0, 700)}\n\n"
        f"Return JSON only."
    )
    assert prompt == expected


def test_enabled_packet_is_bounded_stable_and_read_only(monkeypatch):
    monkeypatch.setenv("MEMORY_R1_RECONCILIATION_PACKET", "related_v1")
    related = _related()
    before = copy.deepcopy(related)
    first = mm.render_reconciliation_packet(related)
    second = mm.render_reconciliation_packet(related)
    payload = json.loads(first)
    assert first == second
    assert related == before
    assert payload["candidates"][0]["prompt_index"] == 0
    assert payload["candidates"][0]["event_time"]["value"] == "2025-07-25"
    assert len(first.encode("utf-8")) <= 4600


def test_prompt_packet_precedes_unchanged_existing_memory(monkeypatch):
    monkeypatch.setenv("MEMORY_R1_RECONCILIATION_PACKET", "related_v1")
    prompt = mm.build_manager_prompt(_observation(), _related(), max_text_chars=700)
    assert prompt.index("Reconciliation packet:") < prompt.index("Existing memories:")
    assert "Avery's paper deadline is July 25, 2025." in prompt
    assert "UPDATE only when exactly one candidate" in prompt


def test_unknown_mode_fails_loudly(monkeypatch):
    monkeypatch.setenv("MEMORY_R1_RECONCILIATION_PACKET", "typo")
    with pytest.raises(ValueError, match="expected 'related_v1'"):
        mm.build_manager_prompt(_observation(), _related())


def test_multibyte_and_large_fields_respect_caps(monkeypatch):
    monkeypatch.setenv("MEMORY_R1_RECONCILIATION_PACKET", "related_v1")
    records = []
    for index in range(10):
        record = _related()[0]
        record["text"] = "记忆" * 1000
        record["metadata"]["participants"] = ["参与者" * 100] * 20
        record["metadata"]["retrieval_keywords"] = ["关键词" * 100] * 20
        records.append(record)
    rendered = mm.render_reconciliation_packet(records)
    telemetry = mm.reconciliation_packet_telemetry(records)
    json.loads(rendered)
    assert len(rendered.encode("utf-8")) <= 4600
    assert telemetry["rendered_records"] <= 5
    assert telemetry["packet_bytes"] <= 4600


def test_executor_semantics_are_unchanged(monkeypatch):
    monkeypatch.setenv("MEMORY_R1_RECONCILIATION_PACKET", "related_v1")
    records = _related()
    completion = json.dumps({"actions": [{
        "operation": "NOOP", "target_memory_indices": [], "memory": None
    }]})
    output, log = mm.apply_manager_action(
        records, _observation(), completion, related_old_memories=records
    )
    assert output == records
    assert log["applied_operation"] == "NOOP"
