from __future__ import annotations

from benchmark.memengine.operation import memory_manager as manager


def test_original_prompt_canonicalizes_generated_image_path(monkeypatch) -> None:
    """A manager path typo must not survive a trusted img_id join."""

    monkeypatch.setattr(manager, "MANAGER_PROMPT_EXPECTS_PIXELS", False)
    canonical = {
        "img_id": "D14:STATE_0002",
        "path": "/dataset/longmemevalv2_enterprise_small/D014_STATE_0002.png",
        "caption": "Canonical source caption",
        "description": "Canonical source description",
        "role": "primary",
        "timestamp": "sequence-014",
        "source_dialogue_id": "D14:2",
    }
    observation = {
        "text": "source observation",
        "dialogue_id": "D14:2",
        "timestamp": "sequence-014",
        "images": [canonical],
    }
    generated = {
        **canonical,
        "path": "/dataset/longmemevalw2_enterprise_small/D014_STATE_0002.png",
        "caption": "Hallucinated caption",
        "description": "Hallucinated description",
    }
    action = manager.ManagerAction(
        operation="ADD",
        memory={
            "text": "manager-written memory",
            "metadata": {"source_image_ids": [canonical["img_id"]]},
            "images": [generated],
        },
    )
    batch = manager.ManagerActionBatch(actions=[action], valid=True)

    records, log = manager.apply_manager_action([], [observation], batch)

    assert log["valid_action"] is True
    assert len(records) == 1
    image = records[0]["images"][0]
    assert image["img_id"] == canonical["img_id"]
    assert image["path"] == canonical["path"]
    assert image["caption"] == canonical["caption"]
    assert image["description"] == canonical["description"]
    assert records[0]["image"]["path"] == canonical["path"]
