from __future__ import annotations

import copy
from types import SimpleNamespace

import episode_memory_env as env_module
import episode_rollout as rollout_module
from episode_memory_env import EpisodeBank
from episode_memory_env import CheckpointScorer
from episode_rollout import (
    TurnRecord,
    bounded_session_chunks,
    counterfactual_state_snapshot,
    rollout_chunked_session_episode,
)


def test_bounded_session_chunks_are_contiguous_and_nonempty() -> None:
    turns = [{"turn": index} for index in range(11)]
    chunks = bounded_session_chunks(turns, 5)
    assert [[row["turn"] for row in chunk] for chunk in chunks] == [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
        [10],
    ]
    for invalid in (0, -1, True, 1.5):
        try:
            bounded_session_chunks(turns, invalid)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid chunk bound: {invalid!r}")


def test_chunked_rollout_carries_each_trajectory_state_forward(monkeypatch) -> None:
    class FakeBank:
        def __init__(self, prefix_records, **_kwargs):
            self.records = copy.deepcopy(prefix_records)

        def prompt_for(self, observation):
            return f"state={len(self.records)};chunk={observation[0]['turn']}", []

        def apply(self, observation, _completion, _related):
            self.records.append({"chunk": observation[0]["turn"]})
            return {
                "valid_action": True,
                "applied_operation": "ADD",
                "applied_operations": ["ADD"],
            }

    monkeypatch.setattr(rollout_module, "EpisodeBank", FakeBank)
    monkeypatch.setattr(
        rollout_module,
        "localize_episode_turn_images",
        lambda turns, _data_dir, _data_name: copy.deepcopy(turns),
    )
    monkeypatch.setattr(
        rollout_module, "allowed_image_identifiers", lambda *_args: set()
    )
    calls = []

    def external_generation(**kwargs):
        calls.append({
            "group": kwargs["rollout_group_index"],
            "prompts": list(kwargs["prompts"]),
        })
        return [{
            "completion": '{"actions":[]}',
            "num_tokens": 1,
            "prompt_num_tokens": 1,
            "padded_prompt_num_tokens": 1,
            "batch_generated_num_tokens": 1,
            "batch_full_sequence_num_tokens": 2,
            "emitted_eos": True,
            "stopped_by_guard": False,
            "prompt": prompt,
            "image_paths": [],
        } for prompt in kwargs["prompts"]]

    rollouts = rollout_chunked_session_episode(
        model=None,
        tokenizer=None,
        episode_row={
            "data_name": "unit",
            "start_turn": 10,
            "segment_turns": [{"turn": index} for index in range(6)],
        },
        cache=None,
        data_dir="unused",
        num_generations=2,
        chunk_turns=3,
        prefix_records=[{"prefix": True}],
        external_generation=external_generation,
    )
    assert [row["group"] for row in calls] == [0, 1]
    assert calls[0]["prompts"] == ["state=1;chunk=0"] * 2
    assert calls[1]["prompts"] == ["state=2;chunk=3"] * 2
    assert [[turn.turn_index for turn in row.turns] for row in rollouts] == [
        [10, 13], [10, 13],
    ]
    assert [len(row.final_records) for row in rollouts] == [3, 3]


def test_snapshot_is_opt_in_and_deep_copied() -> None:
    records = [{"text": "old", "metadata": {"ids": ["D1:1"]}}]
    related = [{"text": "shown", "_record_index": 0}]
    assert counterfactual_state_snapshot(records, related, enabled=False) == (
        None, None
    )
    copied_records, copied_related = counterfactual_state_snapshot(
        records, related, enabled=True
    )
    assert copied_records == records
    assert copied_related == related
    assert copied_records is not records
    assert copied_related is not related
    copied_records[0]["metadata"]["ids"].append("D1:2")
    copied_related[0]["text"] = "changed"
    assert records[0]["metadata"]["ids"] == ["D1:1"]
    assert related[0]["text"] == "shown"


def test_turn_record_does_not_capture_state_by_default() -> None:
    turn = TurnRecord(
        turn_index=0,
        prompt="prompt",
        completion='{"actions": []}',
        num_completion_tokens=3,
        action_log={"valid_action": True},
        requested_operation="NOOP",
    )
    assert turn.pre_action_records is None
    assert turn.related_old_memories is None
    assert turn.new_observation is None


def test_episode_bank_logs_related_memory_count() -> None:
    bank = EpisodeBank(prefix_records=[], cache=None)  # NOOP never calls encoder
    log = bank.apply(
        {"text": "observation"},
        '{"actions": []}',
        [{"text": "related", "_record_index": 0}],
    )
    assert log["valid_action"] is True
    assert log["related_memory_count"] == 1


def test_checkpoint_scorer_cannot_mutate_caller_bank(monkeypatch) -> None:
    records = [{
        "text": "immutable rollout state",
        "metadata": {"source_dialogue_ids": ["D1:1"]},
        "images": [],
    }]
    before = copy.deepcopy(records)

    def mutating_score_one_qa(*, records, **_kwargs):
        for index, record in enumerate(records):
            record["counter_id"] = index
            record["metadata"]["scorer_mutation"] = True
        return {"reward": 0.75, "prediction": "answer"}

    monkeypatch.setattr(env_module, "score_one_qa", mutating_score_one_qa)
    scorer = object.__new__(CheckpointScorer)
    scorer._agent = SimpleNamespace(
        memory=SimpleNamespace(recall_op=SimpleNamespace(last_retrieved_ids=[]))
    )
    scorer._rb = SimpleNamespace(
        IMAGE_DIR="", load_prompt_file=lambda _path: "constraint"
    )
    scorer.ensure_agent = lambda: scorer._agent
    result = scorer.score_group(
        records,
        [{"qa_index": 0, "question": "q", "gold_answer": "a", "category": ""}],
        "A",
        "B",
    )
    assert result["mean_f1"] == 0.75
    assert records == before
