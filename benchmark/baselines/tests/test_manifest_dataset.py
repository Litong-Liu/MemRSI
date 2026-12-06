from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.baselines.datasets import DatasetAuditError, load_dataset


def _write_fixture(root: Path) -> None:
    (root / "dialog").mkdir(parents=True)
    (root / "image").mkdir()
    (root / "image" / "longmemeval_q1").mkdir()
    (root / "image" / "longmemeval_q1" / "question.png").write_bytes(b"fixture")
    dialogue = {
        "character_profile": {},
        "multi_session_dialogues": [
            {
                "session_id": "D1",
                "date": "2026-01-01",
                "dialogues": [
                    {
                        "round": "D1:1",
                        "user": "I prefer tea.",
                        "assistant": "I will remember that.",
                        "image_id": [],
                        "input_image": [],
                        "image_caption": [],
                    }
                ],
            }
        ],
        "human-annotated QAs": [
            {
                "qa_id": "q1",
                "point": "PREF",
                "question": "What do I prefer?",
                "answer": "tea",
                "session_id": ["D1"],
                "clue": ["D1:1"],
                "question_image": "../image/longmemeval_q1/question.png",
            }
        ],
    }
    (root / "dialog" / "longmemeval_q1.json").write_text(json.dumps(dialogue))
    report = {
        "bench": "longmemeval",
        "dialogues": {
            "longmemeval_q1": {
                "sessions": 1,
                "rounds": 1,
                "images": 0,
                "images_missing": 0,
                "question_images": 1,
                "qas": 1,
            }
        },
        "totals": {"sessions": 1, "rounds": 1, "images": 0, "images_missing": 0, "question_images": 1, "qas": 1},
    }
    (root / "CONVERSION_REPORT.json").write_text(json.dumps(report))


def test_manifest_driven_dataset_loads_and_audits(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    loaded = load_dataset("longmemeval", data_root=tmp_path)
    assert loaded.spec.test_names == ("longmemeval_q1",)
    assert len(loaded.conversations) == 1
    assert loaded.audit["counts"]["qas"] == 1
    assert loaded.audit["counts"]["question_image_refs"] == 1


def test_manifest_driven_dataset_rejects_wrong_total(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    report_path = tmp_path / "CONVERSION_REPORT.json"
    report = json.loads(report_path.read_text())
    report["totals"]["rounds"] = 2
    report_path.write_text(json.dumps(report))
    with pytest.raises(DatasetAuditError, match="recomputed 1"):
        load_dataset("longmemeval", data_root=tmp_path)


def test_manifest_driven_dataset_supports_audited_conversation_subset(
    tmp_path: Path,
) -> None:
    _write_fixture(tmp_path)
    loaded = load_dataset(
        "longmemeval",
        data_root=tmp_path,
        conversation_names=["longmemeval_q1"],
    )
    assert loaded.spec.test_names == ("longmemeval_q1",)
    assert loaded.audit["counts"]["observations"] == 1
    with pytest.raises(DatasetAuditError, match="unknown conversation_names"):
        load_dataset(
            "longmemeval",
            data_root=tmp_path,
            conversation_names=["missing"],
        )
