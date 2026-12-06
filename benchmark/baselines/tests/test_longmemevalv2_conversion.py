from __future__ import annotations

import json
from pathlib import Path

from benchmark.baselines.datasets import load_dataset
from benchmark.train_memr1.convert_external_benchmarks import convert_longmemevalv2


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_longmemevalv2_shared_haystack_conversion(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "converted"
    (source / "haystacks").mkdir(parents=True)
    (source / "screenshots" / "t1").mkdir(parents=True)
    (source / "question_screenshots").mkdir()
    for relative in ("screenshots/t1/0.png", "screenshots/t1/1.png", "question_screenshots/q1.png"):
        (source / relative).write_bytes(b"image fixture")
    questions = [
        {
            "id": "q1", "domain": "web", "environment": "browsergym",
            "question_type": "static-environment", "question": "What label was visible?",
            "image": "question_screenshots/q1.png", "answer": "Settings",
            "eval_function": "norm_phrase_set_match",
        },
        {
            "id": "q2", "domain": "web", "environment": "browsergym",
            "question_type": "procedure", "question": "How was it opened?",
            "image": None, "answer": "click the menu",
            "eval_function": "norm_phrase_set_match",
        },
    ]
    trajectories = [{
        "id": "t1", "domain": "web", "environment": "browsergym",
        "goal": "Open settings", "outcome": "success", "start_url": "https://example.test",
        "states": [
            {"state_index": 0, "step": 0, "url": "https://example.test", "action": None,
             "thought": "Find the menu", "accessibility_tree": "button Menu",
             "screenshot": "screenshots/t1/0.png"},
            {"state_index": 1, "step": 1, "url": "https://example.test/settings", "action": "click('Menu')",
             "thought": "Open settings", "accessibility_tree": "heading Settings",
             "screenshot": "screenshots/t1/1.png"},
        ],
    }]
    _jsonl(source / "questions.jsonl", questions)
    _jsonl(source / "trajectories.jsonl", trajectories)
    (source / "haystacks" / "lme_v2_small.json").write_text(
        json.dumps({"q1": ["t1"], "q2": ["t1"]})
    )

    convert_longmemevalv2(source, output, "web", "small")
    loaded = load_dataset("longmemevalv2_web", data_root=output)
    assert len(loaded.conversations) == 1
    assert len(loaded.qas) == 2
    assert loaded.audit["counts"] == {
        "sessions": 1,
        "observations": 2,
        "qas": 2,
        "image_refs": 2,
        "question_image_refs": 1,
        "dead_image_refs": 0,
    }
    image_dir = output / "image" / "longmemevalv2_web_small"
    assert len(list(image_dir.iterdir())) == 3
    assert all(path.is_symlink() for path in image_dir.iterdir())
