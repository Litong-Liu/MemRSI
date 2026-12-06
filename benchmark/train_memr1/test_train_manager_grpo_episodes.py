import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest

import train_manager_grpo_episodes as trainer
import episode_rollout as rollout_module
from learning_objective_contract import (
    KL_DENOMINATOR_FIXTURE,
    deterministic_kl_fixtures,
    objective_source_identity,
)
from action_counterfactuals import (
    capture_canonical_executor_trace,
)
from episode_rollout import EpisodeRollout, TurnRecord
from memory_ops import apply_manager_action, parse_manager_batch
from train_manager_grpo_episodes import resolve_smoke_prefix_policy
from prefix_cache_contract import write_prefix_cache

# sha256 of the sealed exact-80 control schedule (the first ten DDP batches).
SEALED_CONTROL_SCHEDULE_SHA256 = "f04965840a4e4c6c6867c43799958c5695fb32b7031d826bdc955443a19641cd"


def test_ddp_schedule_preserves_global_batch_and_exact_epoch_cover() -> None:
    batches = trainer.ddp_epoch_batches(181, world_size=8, seed=42)
    assert len(batches) == 23
    assert [len(batch) for batch in batches[:-1]] == [8] * 22
    assert len(batches[-1]) == 5
    flattened = [index for batch in batches for index in batch]
    assert sorted(flattened) == list(range(181))
    assert len(flattened) == len(set(flattened))
    assert batches == trainer.ddp_epoch_batches(181, world_size=8, seed=42)
    assert batches != trainer.ddp_epoch_batches(181, world_size=8, seed=43)


def test_non_ddp_smoke_world_size_contract(monkeypatch) -> None:
    args = SimpleNamespace(ddp=False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    trainer.init_ddp_if_requested(args)
    monkeypatch.setenv("WORLD_SIZE", "8")
    with pytest.raises(RuntimeError, match="WORLD_SIZE>1 requires --ddp"):
        trainer.init_ddp_if_requested(args)


def test_short_run_uses_first_ten_batches_of_full_181_schedule() -> None:
    full = trainer.ddp_epoch_batches(181, world_size=8, seed=42)
    truncated_source = trainer.ddp_epoch_batches(80, world_size=8, seed=42)
    assert len(full[:10]) == 10
    assert sum(map(len, full[:10])) == 80
    assert full[:10] != truncated_source


def test_explicit_checkpoint_milestones_save_only_requested_nonterminal_steps() -> None:
    milestones = trainer.parse_checkpoint_milestones(
        "32,64,104", max_optimizer_steps=104
    )
    args = SimpleNamespace(
        epoch_end_checkpoint_only=False,
        _checkpoint_milestones=milestones,
        max_optimizer_steps=104,
        save_steps=0,
    )
    assert [
        step for step in range(1, 105)
        if trainer.should_save_periodic_checkpoint(args, step)
    ] == [32, 64]


def test_dynamic_prefix_resume_plan_preserves_cumulative_schedule_identity() -> None:
    plan = trainer.dynamic_prefix_resume_plan(
        max_optimizer_steps=104,
        prefix_epoch_steps=10,
        optimizer_step_offset=9,
    )
    assert plan == (
        (0, 9, 1),
        *((epoch, 0, 10) for epoch in range(1, 10)),
        (10, 0, 4),
    )
    assert sum(batch_count for _, _, batch_count in plan) == 95
    assert trainer.dynamic_prefix_resume_plan(
        max_optimizer_steps=104,
        prefix_epoch_steps=10,
    ) == (
        *((epoch, 0, 10) for epoch in range(10)),
        (10, 0, 4),
    )


def test_dynamic_prefix_plan_splits_only_at_sparse_refresh_milestones() -> None:
    assert trainer.dynamic_prefix_resume_plan(
        max_optimizer_steps=104,
        prefix_epoch_steps=10,
        optimizer_step_offset=10,
        split_optimizer_steps=(32, 64),
    ) == (
        (1, 0, 10),
        (2, 0, 10),
        (3, 0, 2),
        (3, 2, 8),
        (4, 0, 10),
        (5, 0, 10),
        (6, 0, 4),
        (6, 4, 6),
        (7, 0, 10),
        (8, 0, 10),
        (9, 0, 10),
        (10, 0, 4),
    )
    assert trainer.dynamic_prefix_resume_plan(
        max_optimizer_steps=104,
        prefix_epoch_steps=10,
        optimizer_step_offset=32,
        split_optimizer_steps=(64,),
    ) == (
        (3, 2, 8),
        (4, 0, 10),
        (5, 0, 10),
        (6, 0, 4),
        (6, 4, 6),
        (7, 0, 10),
        (8, 0, 10),
        (9, 0, 10),
        (10, 0, 4),
    )


def test_sparse_prefix_refresh_milestones_are_fail_closed() -> None:
    assert trainer.parse_prefix_refresh_milestones(
        "10,32,64", optimizer_step_offset=10, max_optimizer_steps=104
    ) == (10, 32, 64)
    assert trainer.parse_prefix_refresh_milestones(
        "32,64", optimizer_step_offset=32, max_optimizer_steps=104
    ) == (32, 64)
    for raw in ("0,32,64", "10,64,32", "10,32,104", "10,10,64"):
        with pytest.raises(ValueError, match="prefix refresh milestones"):
            trainer.parse_prefix_refresh_milestones(
                raw, optimizer_step_offset=10, max_optimizer_steps=104
            )


@pytest.mark.parametrize("offset", [-1, 104, 105])
def test_dynamic_prefix_resume_plan_rejects_invalid_offset(offset) -> None:
    with pytest.raises(ValueError, match="optimizer_step_offset"):
        trainer.dynamic_prefix_resume_plan(
            max_optimizer_steps=104,
            prefix_epoch_steps=10,
            optimizer_step_offset=offset,
        )


@pytest.mark.parametrize(
    "raw,max_steps",
    [
        ("32,32,104", 104),
        ("64,32,104", 104),
        ("0,64,104", 104),
        ("32,64", 104),
        ("32,64,104", None),
    ],
)
def test_invalid_explicit_checkpoint_milestones_fail_closed(
    raw, max_steps
) -> None:
    with pytest.raises(ValueError):
        trainer.parse_checkpoint_milestones(
            raw, max_optimizer_steps=max_steps
        )


def test_prefix_target_schedule_is_exact_ordered_80_and_fail_closed(tmp_path) -> None:
    episodes_path = Path(__file__).resolve().parents[1] / (
        "episodes/episodes_train15_grpo_session_hierarchical_v1.jsonl"
    )
    episodes = [
        json.loads(line) for line in episodes_path.read_text().splitlines() if line
    ]
    batches = trainer.ddp_epoch_batches(181, world_size=8, seed=42)[:10]
    identities = [[{
        "index": index,
        "data_name": episodes[index]["data_name"],
        "episode_index": episodes[index]["episode_index"],
        "start_turn": episodes[index]["start_turn"],
    } for index in batch] for batch in batches]
    payload = {
        "schema_version": "lhe-short-schedule-v1",
        "seed": 42,
        "source_episode_count": 181,
        "batches": batches,
        "episode_identities": identities,
    }
    digest = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    assert digest == SEALED_CONTROL_SCHEDULE_SHA256
    payload["schedule_sha256"] = digest
    manifest = tmp_path / "schedule.json"
    manifest.write_text(json.dumps(payload) + "\n")
    target = trainer.load_prefix_target_schedule(
        str(manifest), episodes=episodes,
        expected_schedule_sha256=SEALED_CONTROL_SCHEDULE_SHA256,
        optimizer_steps=10,
    )
    assert len(target["target_indices"]) == 80
    assert len(set(target["target_indices"])) == 80
    assert len(target["ordered_keys"]) == 80
    assert len(set(target["ordered_keys"])) == 80
    assert target["target_indices_sha256"] == trainer.LHE_EXACT80_TARGET_INDICES_SHA256
    assert target["ordered_keys_sha256"] == trainer.LHE_EXACT80_ORDERED_KEYS_SHA256
    assert target["sorted_keys_sha256"] == trainer.LHE_EXACT80_SORTED_KEYS_SHA256

    # Reordering a sealed batch while consistently reordering its identity row
    # cannot be disguised by recomputing an untrusted digest: the caller pins
    # the independently verified f049 schedule SHA.
    reordered = copy.deepcopy(payload)
    reordered["batches"][0][0], reordered["batches"][0][1] = (
        reordered["batches"][0][1], reordered["batches"][0][0]
    )
    reordered["episode_identities"][0][0], reordered["episode_identities"][0][1] = (
        reordered["episode_identities"][0][1],
        reordered["episode_identities"][0][0],
    )
    semantic = dict(reordered); semantic.pop("schedule_sha256")
    reordered["schedule_sha256"] = hashlib.sha256(json.dumps(
        semantic, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    manifest.write_text(json.dumps(reordered) + "\n")
    with pytest.raises(ValueError, match="schedule SHA mismatch"):
        trainer.load_prefix_target_schedule(
            str(manifest), episodes=episodes,
            expected_schedule_sha256=SEALED_CONTROL_SCHEDULE_SHA256,
            optimizer_steps=10,
        )


    identity_tamper = copy.deepcopy(payload)
    identity_tamper["episode_identities"][0][0]["start_turn"] += 1
    semantic = dict(identity_tamper); semantic.pop("schedule_sha256")
    identity_tamper["schedule_sha256"] = hashlib.sha256(json.dumps(
        semantic, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    manifest.write_text(json.dumps(identity_tamper) + "\n")
    with pytest.raises(ValueError, match="identity mismatch"):
        trainer.load_prefix_target_schedule(
            str(manifest), episodes=episodes,
            expected_schedule_sha256=identity_tamper["schedule_sha256"],
            optimizer_steps=10,
        )

    wrong_count = copy.deepcopy(payload)
    wrong_count["batches"].pop()
    wrong_count["episode_identities"].pop()
    semantic = dict(wrong_count); semantic.pop("schedule_sha256")
    wrong_count["schedule_sha256"] = hashlib.sha256(json.dumps(
        semantic, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    manifest.write_text(json.dumps(wrong_count) + "\n")
    with pytest.raises(ValueError, match="exact optimizer_steps x 8"):
        trainer.load_prefix_target_schedule(
            str(manifest), episodes=episodes,
            expected_schedule_sha256=wrong_count["schedule_sha256"],
            optimizer_steps=10,
        )

    repeated = copy.deepcopy(payload)
    repeated["batches"][0][1] = repeated["batches"][0][0]
    repeated["episode_identities"][0][1] = copy.deepcopy(
        repeated["episode_identities"][0][0]
    )
    semantic = dict(repeated); semantic.pop("schedule_sha256")
    repeated["schedule_sha256"] = hashlib.sha256(json.dumps(
        semantic, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    manifest.write_text(json.dumps(repeated) + "\n")
    with pytest.raises(ValueError, match="exact unique allowlist"):
        trainer.load_prefix_target_schedule(
            str(manifest), episodes=episodes,
            expected_schedule_sha256=repeated["schedule_sha256"],
            optimizer_steps=10,
        )


def test_round2_prefix_cache_reuses_only_sealed_source_binding(
    tmp_path, monkeypatch,
) -> None:
    source = tmp_path / "source"
    relative_files = {
        "episode_rollout": "benchmark/train_memr1/episode_rollout.py",
        "episode_memory_env": "benchmark/train_memr1/episode_memory_env.py",
        "memory_ops": "benchmark/train_memr1/memory_ops.py",
        "run_bench": "benchmark/run/run_bench.py",
        "manager_executor": "benchmark/memengine/operation/memory_manager.py",
        "multimodal_encoder": "benchmark/memengine/function/MultiModalEncoder.py",
        "default_manager_answer_setting": (
            "experiment_configs/default_manager_answer_setting_v1.json"
        ),
    }
    hashes = {}
    for name, relative in relative_files.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"sealed-{name}\n")
        hashes[name] = trainer.file_sha256(str(path))
    source_binding = {
        "schema_version": "learning-harness-prefix-binding-v1",
        "seed": 42,
        "prefix_affecting_code_sha256": hashes,
        "prefix_generation_backend": {
            "name": "vllm-0.23-openai-tp1-continuous",
            "manager_hp_vllm_rollout_sha256": "unchanged-client",
            "trainer_orchestration_sha256": "sealed-post-prefix-orchestrator",
        },
    }
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"binding": source_binding}))
    current_binding = copy.deepcopy(source_binding)
    current_binding["prefix_affecting_code_sha256"]["episode_rollout"] = "changed"
    current_binding["prefix_affecting_code_sha256"]["episode_memory_env"] = "changed"
    current_binding["prefix_generation_backend"][
        "trainer_orchestration_sha256"
    ] = "evolved-post-prefix-credit-router"

    def fake_git(command, text=True):
        assert text is True
        if command[-1] == "HEAD^{commit}":
            return "commit\n"
        if command[-1] == "HEAD^{tree}":
            return "tree\n"
        if "status" in command:
            return ""
        raise AssertionError(command)

    monkeypatch.setattr(trainer.subprocess, "check_output", fake_git)
    reused, receipt = trainer.validate_prefix_cache_source_binding_reuse(
        cache_path=str(cache),
        current_binding=current_binding,
        source_code_root=str(source),
        expected_source_commit="commit",
        expected_source_tree="tree",
    )
    assert reused == source_binding
    assert receipt["status"] == "PASS"
    assert receipt["changed_file_hashes"] == [
        "episode_memory_env", "episode_rollout"
    ]
    assert receipt["source_trainer_orchestration_sha256"] == (
        "sealed-post-prefix-orchestrator"
    )
    assert receipt["current_trainer_orchestration_sha256"] == (
        "evolved-post-prefix-credit-router"
    )

    current_binding["prefix_affecting_code_sha256"]["memory_ops"] = "unexpected"
    with pytest.raises(ValueError, match="unreviewed"):
        trainer.validate_prefix_cache_source_binding_reuse(
            cache_path=str(cache),
            current_binding=current_binding,
            source_code_root=str(source),
            expected_source_commit="commit",
            expected_source_tree="tree",
        )


def test_targeted_prefix_rollforward_replays_complete_history_from_turn_zero(
    monkeypatch,
) -> None:
    turns = [
        {"text": f"session-{index}", "metadata": {"session_id": f"s{index}"}}
        for index in range(3)
    ]
    generated_sessions = []

    class FakeBank:
        def __init__(self, **_kwargs) -> None:
            self.records = []

        def prompt_for(self, observations):
            generated_sessions.append(observations[0]["metadata"]["session_id"])
            return "prompt", []

        def apply(self, observations, _completion, _related) -> None:
            self.records.append({
                "session_id": observations[0]["metadata"]["session_id"]
            })

    class FakeModel:
        def eval(self) -> None:
            return None

    monkeypatch.setattr(rollout_module, "load_processed_dialogs", lambda *_: turns)
    monkeypatch.setattr(rollout_module, "EpisodeBank", FakeBank)
    monkeypatch.setattr(
        rollout_module,
        "generate_turn_completions",
        lambda **_kwargs: [{
            "completion": '{"actions":[]}',
            "num_tokens": 1,
            "emitted_eos": True,
            "stopped_by_guard": False,
        }],
    )
    prefixes = rollout_module.rollforward_dialogue_prefixes(
        model=FakeModel(), tokenizer=object(), data_name="dialogue",
        episode_rows=[{"start_turn": 2}], cache=object(), data_dir="unused",
    )
    assert generated_sessions == ["s0", "s1"]
    assert prefixes == {2: [{"session_id": "s0"}, {"session_id": "s1"}]}


def test_prefix_rollforward_can_use_external_vllm_generation(monkeypatch) -> None:
    turns = [
        {"text": "a", "metadata": {"session_id": "s0"}},
        {"text": "b", "metadata": {"session_id": "s1"}},
    ]
    calls = []

    class FakeBank:
        def __init__(self, **_kwargs) -> None:
            self.records = []

        def prompt_for(self, observations):
            return f"prompt-{observations[0]['metadata']['session_id']}", []

        def apply(self, observations, _completion, _related) -> None:
            self.records.append({"session_id": observations[0]["metadata"]["session_id"]})

    def external(**kwargs):
        calls.append(kwargs)
        return {
            "completion": '{"actions":[]}',
            "num_tokens": 8,
            "emitted_eos": False,
            "stopped_by_guard": False,
        }

    monkeypatch.setattr(rollout_module, "load_processed_dialogs", lambda *_: turns)
    monkeypatch.setattr(rollout_module, "EpisodeBank", FakeBank)
    prefixes = rollout_module.rollforward_dialogue_prefixes(
        model=None, tokenizer=object(), data_name="dialogue",
        episode_rows=[{"start_turn": 1}], cache=object(), data_dir="unused",
        external_generation=external,
    )
    assert prefixes == {1: [{"session_id": "s0"}]}
    assert len(calls) == 1
    assert calls[0]["data_name"] == "dialogue"
    assert calls[0]["start_turn"] == 0
    assert calls[0]["prompt"] == "prompt-s0"


def test_ddp_partial_step_scaling_is_mean_over_active_groups() -> None:
    # DDP averages across world=8, including three zero-gradient ranks. The
    # trainer's 8/5 active-rank multiplier therefore preserves the old mean
    # over the five observed episode groups.
    active_losses = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0])
    distributed = (active_losses * (8.0 / 5.0)).sum() / 8.0
    assert torch.allclose(distributed, active_losses.mean())


def test_hierarchical_mechanics_smoke_forces_cheap_fixed_prefix() -> None:
    assert resolve_smoke_prefix_policy(
        "greedy_manager", smoke=True, credit_assignment="hierarchical_v2"
    ) == ("blind_add", True)
    assert resolve_smoke_prefix_policy(
        "greedy_manager", smoke=True, credit_assignment="hierarchical_v1"
    ) == ("blind_add", True)
    assert resolve_smoke_prefix_policy(
        "greedy_manager", smoke=True, credit_assignment="hierarchical_v3"
    ) == ("blind_add", True)


def test_formal_or_session_runs_keep_requested_prefix() -> None:
    assert resolve_smoke_prefix_policy(
        "greedy_manager", smoke=False, credit_assignment="hierarchical_v2"
    ) == ("greedy_manager", False)
    assert resolve_smoke_prefix_policy(
        "greedy_manager", smoke=True, credit_assignment="session"
    ) == ("greedy_manager", False)
    assert resolve_smoke_prefix_policy(
        "blind_add", smoke=True, credit_assignment="hierarchical_v2"
    ) == ("blind_add", False)


def test_loao_smoke_distinguishes_logical_gme_rank_from_scheduler_procid() -> None:
    trainer.validate_loao_service_scheduler_binding(
        policy_rank=0, scorer_service_rank=0, scorer_port=18000,
        gme_service_rank=0, gme_scheduler_procid=1, gme_port=19000,
        smoke=True,
    )
    trainer.validate_loao_service_scheduler_binding(
        policy_rank=3, scorer_service_rank=3, scorer_port=18003,
        gme_service_rank=3, gme_scheduler_procid=3, gme_port=19003,
        smoke=False,
    )
    with pytest.raises(ValueError, match="scheduler procid 1"):
        trainer.validate_loao_service_scheduler_binding(
            policy_rank=0, scorer_service_rank=0, scorer_port=18000,
            gme_service_rank=0, gme_scheduler_procid=0, gme_port=19000,
            smoke=True,
        )
    with pytest.raises(ValueError, match="formal LOAO"):
        trainer.validate_loao_service_scheduler_binding(
            policy_rank=3, scorer_service_rank=3, scorer_port=18003,
            gme_service_rank=3, gme_scheduler_procid=1, gme_port=19003,
            smoke=False,
        )


def test_round2_smoke_replays_failed_sdpa_workload_without_mutation(
    monkeypatch,
) -> None:
    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.0]))
            self.config = SimpleNamespace(use_cache=False)

    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    episodes = [{} for _ in range(181)]
    episodes[180] = {
        "data_name": "Nature_Economics_Programming_Student_Life",
        "episode_index": 9,
        "start_turn": 181,
        "num_turns": 20,
        "num_qas": 15,
        "segment_turns": [],
    }
    args = SimpleNamespace(
        related_topk=10,
        max_prompt_text_chars=700,
        max_prompt_length=24576,
        max_new_tokens=8192,
        temperature=1.0,
        no_stop_after_json=False,
        prefix_policy="greedy_manager",
        no_loop_guard=False,
        loop_guard_dup_stop=2,
        loop_guard_op_cap=48,
        top_p=1.0,
        prefix_cache_input="/sealed/exact80_prefix_cache.json",
        prefix_cache_schedule_sha256=SEALED_CONTROL_SCHEDULE_SHA256,
    )
    runtime = {
        "requested_attention_implementation": "sdpa",
        "effective_attention_implementations": ["sdpa"],
        "attention_module_class": (
            "transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5Attention"
        ),
        "attention_module_count": 24,
        "attention_interface": (
            "transformers.integrations.sdpa_attention.sdpa_attention_forward"
        ),
        "sdp_backend_flags": {"cudnn_sdp_enabled": True},
        "attention_backend_environment_overrides": {},
        "torch_version": "2.11.0+cu128",
        "cuda_runtime_version": "12.8",
        "cudnn_version": 91900,
        "transformers_version": "5.8.0",
    }
    monkeypatch.setattr(trainer, "_sdpa_runtime_identity", lambda _: runtime)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda _: None)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda _: None)

    def fake_rollout(**kwargs):
        assert kwargs["episode_row"] is episodes[180]
        assert kwargs["num_generations"] == 8
        assert kwargs["max_prompt_length"] == 24576
        assert kwargs["max_new_tokens"] == 8192
        assert kwargs["temperature"] == kwargs["top_p"] == 1.0
        assert kwargs["loop_guard"] is True
        return [
            EpisodeRollout(
                rollout_index=index,
                turns=[TurnRecord(
                    turn_index=181,
                    prompt="p",
                    completion="{}",
                    num_completion_tokens=32 + index,
                    action_log={"valid_action": True},
                    requested_operation="NOOP",
                    prompt_num_tokens=4096,
                    padded_prompt_num_tokens=4096,
                    batch_generated_num_tokens=64,
                    batch_full_sequence_num_tokens=4160,
                    emitted_eos=True,
                )],
            )
            for index in range(8)
        ]

    monkeypatch.setattr(trainer, "rollout_session_episode", fake_rollout)
    result = trainer._run_sdpa_generation_reliability_smoke(
        model=model,
        tokenizer=object(),
        optimizer=optimizer,
        scorer=SimpleNamespace(cache=object()),
        episodes=episodes,
        data_dir="unused",
        args=args,
        prefix_map={(episodes[180]["data_name"], 181): [{"text": "prefix"}]},
    )
    assert result["status"] == "PASS"
    assert result["actual_g8_generate_completed"] is True
    assert result["sealed_schedule_binding"]["source_episode_index"] == 180
    assert result["generation_contract"]["min_actual_padded_prompt_tokens"] == 4096
    assert min(row["padded_prompt_tokens"] for row in result["rows"]) == 4096
    assert result["rng"] == {"seed": 100045, "restored": True}
    assert len(result["rows"]) == 8
    assert result["shape_summary"]["row_effective_full_sequence_tokens_max"] == 4096 + 39
    assert result["shape_summary"]["batch_generated_tokens"] == 64
    assert result["shape_summary"]["batch_tensor_full_sequence_tokens"] == 4160
    assert result["runtime"]["torch_version"] == "2.11.0+cu128"
    assert result["runtime"]["cudnn_version"] == 91900
    assert result["state"]["unchanged"] is True


def test_v3_accumulate_projects_strict_fields_and_backpropagates(monkeypatch) -> None:
    completion = json.dumps({
        "actions": [{
            "operation": "ADD",
            "target_memory_indices": [],
            "memory": {
                "text": "grounded fact",
                "metadata": {"source_dialogue_ids": ["D1:1"]},
            },
        }]
    }, separators=(",", ":"))

    def make_rollout(index: int) -> EpisodeRollout:
        return EpisodeRollout(
            rollout_index=index,
            turns=[TurnRecord(
                turn_index=0,
                prompt="prompt",
                completion=completion,
                num_completion_tokens=len(completion),
                action_log={
                    "valid_action": True,
                    "applied_operations": ["ADD"],
                    "related_memory_count": 0,
                },
                requested_operation="ADD",
                emitted_eos=False,
                behavior={},
            )],
            final_records=[],
        )

    rollouts = [make_rollout(0), make_rollout(1)]
    monkeypatch.setattr(trainer, "rollout_session_episode", lambda **_: rollouts)

    def fake_rewards(**kwargs) -> None:
        for index, rollout in enumerate(kwargs["rollouts"]):
            score = float(index)
            rollout.reward = score
            rollout.mean_f1 = score
            rollout.length_frac = 0.0
            rollout.per_qa = [{
                "qa_index": 0,
                "f1": score,
                "retrieved_ids": ["D1:1"],
            }]
            rollout.behavior = {}

    monkeypatch.setattr(trainer, "compute_episode_rewards", fake_rewards)

    class TinyTokenizer:
        eos_token = ""
        truncation_side = "left"
        is_fast = True

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            result = SimpleNamespace(input_ids=list(range(len(text))))
            if return_offsets_mapping:
                result.offset_mapping = [(i, i + 1) for i in range(len(text))]
            return result

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))
            self.config = SimpleNamespace(use_cache=True)

    model = TinyModel()

    def policy_logp(model, tokenizer, prompt, completion, *args, **kwargs):
        return model.weight.expand(len(completion))

    def reference_logp(model, tokenizer, prompt, completion, *args, **kwargs):
        return torch.zeros(len(completion))

    monkeypatch.setattr(trainer, "completion_token_logprobs", policy_logp)
    monkeypatch.setattr(trainer, "ref_completion_logprobs", reference_logp)

    args = SimpleNamespace(
        granularity="session", num_generations=2, related_topk=10,
        max_prompt_text_chars=700, max_prompt_length=4096,
        max_new_tokens=4096, temperature=1.0, top_p=1.0,
        no_stop_after_json=False, prefix_policy="blind_add",
        no_loop_guard=False, loop_guard_dup_stop=2, loop_guard_op_cap=48,
        length_penalty=0.0, reward_form="multiplicative",
        truncation_penalty=0.0, duplicate_penalty=0.0,
        no_eos_penalty=0.0, phantom_image_penalty=0.0,
        wording_penalty=0.0, category_balance_weight=0.0,
        name_targets_source="segment", credit_assignment="hierarchical_v3",
        v3_session_weight=0.50, v3_content_weight=0.20,
        v3_conversation_weight=0.15, v3_decision_weight=0.15,
        v3_field_projection="action_mass",
        v3_content_normalization="flat_action",
        validity_penalty=0.1, beta=0.0, _r4_image_rewards=None,
        init_adapter_path=None, difference_diagnostic=False,
        difference_diagnostic_max_ablations=2,
    )
    episode = {
        "data_name": "unit", "episode_index": 0, "num_turns": 1,
        "num_qas": 1, "speaker_a": "A", "speaker_b": "B",
        "qa_group": [{"qa_index": 0, "clue": ["D1:1"]}],
    }
    stats = trainer.accumulate_episode(
        model=model,
        tokenizer=TinyTokenizer(),
        scorer=SimpleNamespace(cache=None),
        episode_row=episode,
        data_dir="unused",
        args=args,
        accum_steps=1,
    )

    credit = stats["credit_assignment"]
    assert set(credit["active_channels"]) == {"session", "content"}
    assert credit["prepared_rollouts_valid"] == 2
    assert credit["content_actions_scored"] == 2
    assert stats["num_invalid_turns"] == 0
    assert model.weight.grad is not None
    assert torch.isfinite(model.weight.grad)


def test_loao_accumulate_wires_sparse_action_credit_and_separate_denominators(
    monkeypatch,
) -> None:
    action = {
        "actions": [{
            "operation": "ADD",
            "target_memory_indices": [],
            "memory": {
                "text": "A grounded fact.",
                "metadata": {
                    "memory_type": "fact",
                    "topic": "grounded fact",
                    "main_subject": "A",
                    "participants": ["A"],
                    "event_time": {"value": "not_stated", "type": "not_stated"},
                    "date": "2026-01-01",
                    "timestamp": "2026-01-01",
                    "session_id": "D1",
                    "source_dialogue_ids": ["D1:1"],
                    "source_image_ids": [],
                    "retrieval_keywords": ["grounded"],
                    "temporal_status": "current",
                    "previous_state": "",
                },
                "images": [],
            },
        }]
    }
    completion = json.dumps(action, separators=(",", ":"))
    malformed = "[" + completion[1:]

    valid_batch = parse_manager_batch(completion)
    valid_post, valid_log = apply_manager_action([], {}, valid_batch, related_old_memories=[])
    valid_trace = capture_canonical_executor_trace(
        completion=completion,
        parsed_batch=valid_batch,
        pre_records=[],
        related_old_memories=[],
        new_observation={},
        post_records=valid_post,
        action_log=valid_log,
    )
    assert valid_trace.credit_eligible

    def make_rollout(index: int) -> EpisodeRollout:
        text = completion if index < 7 else malformed
        return EpisodeRollout(
            rollout_index=index,
            turns=[TurnRecord(
                turn_index=0,
                prompt=f"p{index}",
                completion=text,
                num_completion_tokens=len(text),
                action_log=(
                    copy.deepcopy(valid_log)
                    if index < 7 else {
                        "valid_action": False,
                        "applied_operations": [],
                        "related_memory_count": 0,
                    }
                ),
                requested_operation="ADD",
                emitted_eos=False,
                behavior={},
                related_old_memories=[],
                executor_trace=valid_trace if index < 7 else None,
            )],
            final_records=(copy.deepcopy(valid_post) if index < 7 else []),
        )

    rollouts = [make_rollout(index) for index in range(8)]
    monkeypatch.setattr(trainer, "rollout_session_episode", lambda **_: rollouts)

    def fake_rewards(**kwargs) -> None:
        for index, rollout in enumerate(kwargs["rollouts"]):
            rollout.reward = float(index) / 10.0
            rollout.mean_f1 = float(index) / 10.0
            rollout.length_frac = 0.0
            rollout.per_qa = [{
                "qa_index": 0,
                "f1": float(index) / 10.0,
                "retrieved_ids": ["D1:1"],
            }]
            rollout.behavior = {}

    monkeypatch.setattr(trainer, "compute_episode_rewards", fake_rewards)

    class DeterministicCounterfactualScorer:
        cache = None

        def score_group(self, records, qa_group, speaker_a, speaker_b):
            assert records == []
            return {
                "mean_f1": 0.0,
                "per_qa": [
                    {"qa_index": row["qa_index"], "f1": 0.0}
                    for row in qa_group
                ],
            }

    class TinyTokenizer:
        eos_token = ""
        truncation_side = "left"
        is_fast = True

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            result = SimpleNamespace(input_ids=list(range(len(text))))
            if return_offsets_mapping:
                result.offset_mapping = [(i, i + 1) for i in range(len(text))]
            return result

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weights = torch.nn.Parameter(torch.zeros(8))
            self.config = SimpleNamespace(use_cache=True)

    model = TinyModel()

    def policy_logp(model, tokenizer, prompt, completion, *args, **kwargs):
        index = int(prompt[1:])
        return model.weights[index].expand(len(completion))

    def reference_logp(model, tokenizer, prompt, completion, *args, **kwargs):
        return torch.full((len(completion),), -1.0)

    monkeypatch.setattr(trainer, "completion_token_logprobs", policy_logp)
    monkeypatch.setattr(trainer, "ref_completion_logprobs", reference_logp)

    args = SimpleNamespace(
        granularity="session", num_generations=8, related_topk=10,
        max_prompt_text_chars=700, max_prompt_length=4096,
        max_new_tokens=4096, temperature=1.0, top_p=1.0,
        no_stop_after_json=False, prefix_policy="blind_add",
        no_loop_guard=False, loop_guard_dup_stop=2, loop_guard_op_cap=48,
        length_penalty=0.0, reward_form="additive_behavior",
        truncation_penalty=0.0, duplicate_penalty=0.0,
        no_eos_penalty=0.0, phantom_image_penalty=0.0,
        wording_penalty=0.0, category_balance_weight=0.0,
        name_targets_source="segment", credit_assignment="loao_action_v1",
        validity_penalty=0.1, beta=0.03, _r4_image_rewards=None,
        init_adapter_path=None, difference_diagnostic=False,
        difference_diagnostic_max_ablations=2,
        difference_diagnostic_include_retention=False,
        loao_max_ablations_per_rollout=4,
        loao_max_answer_qa_calls_per_rollout=16,
        loao_min_scored_actions=4, loao_min_scored_fraction=0.30,
        loao_adv_clip=3.0, loao_zero_var_eps=1e-6,
        _rl_loss_scale=1.0,
    )
    episode = {
        "data_name": "unit", "episode_index": 0, "num_turns": 1,
        "num_qas": 1, "speaker_a": "A", "speaker_b": "B",
        "qa_group": [{"qa_index": 0, "clue": ["D1:1"]}],
    }
    stats = trainer.accumulate_episode(
        model=model,
        tokenizer=TinyTokenizer(),
        scorer=DeterministicCounterfactualScorer(),
        episode_row=episode,
        data_dir="unused",
        args=args,
        accum_steps=1,
    )

    credit = stats["credit_assignment"]
    assert credit["scored_action_count"] == 7
    assert credit["total_action_count"] == 7
    assert credit["policy_gradient_denominator"] == 7
    assert credit["token_mass_residual_max"] < 1e-8
    assert credit["policy_gradient_abs_advantage_mass"] > 0.0
    assert stats["num_invalid_turns"] == 1
    assert stats["action_difference_diagnostic"]["paired_rows"] == 7
    assert stats["action_difference_diagnostic"]["answer_qa_calls"] == 7
    assert model.weights.grad is not None
    marginals = torch.arange(7, dtype=torch.float32)
    advantages = (marginals - marginals.mean()) / (marginals.std(unbiased=False) + 1e-8)
    kl_each = 0.03 * (1.0 - math.exp(-1.0)) / 8.0
    expected = torch.full((8,), kl_each)
    expected[:7] += -advantages / 7.0
    assert torch.allclose(model.weights.grad, expected, atol=2e-6, rtol=0.0)

    # The evolved mode must traverse the complete trainer path, preserve all
    # available local credit, and expose separate routing diagnostics.  Sparse
    # fallback behavior itself is covered by the pure routing tests.
    args.credit_assignment = "loao_group_fallback_v1"
    fallback_model = TinyModel()
    fallback_stats = trainer.accumulate_episode(
        model=fallback_model,
        tokenizer=TinyTokenizer(),
        scorer=DeterministicCounterfactualScorer(),
        episode_row=episode,
        data_dir="unused",
        args=args,
        accum_steps=1,
    )
    fallback_credit = fallback_stats["credit_assignment"]
    assert fallback_credit["local_routed_action_count"] == 7
    assert fallback_credit["fallback_action_count"] == 0
    assert fallback_credit["routed_action_count"] == 7
    assert fallback_credit["routed_action_fraction"] == pytest.approx(1.0)
    assert fallback_credit["session_scalar_advantage_used_for_gradient"] is True
    assert fallback_model.weights.grad is not None
    assert torch.allclose(
        fallback_model.weights.grad, expected, atol=2e-6, rtol=0.0
    )

    # R4 keeps the final-session GRPO advantage as one conserved unit per
    # eligible trajectory.  Each synthetic trajectory has one scored action,
    # so its routed action mass must equal the ordinary group advantage.
    args.credit_assignment = "final_state_anchored_loao_v1"
    anchored_model = TinyModel()
    anchored_stats = trainer.accumulate_episode(
        model=anchored_model,
        tokenizer=TinyTokenizer(),
        scorer=DeterministicCounterfactualScorer(),
        episode_row=episode,
        data_dir="unused",
        args=args,
        accum_steps=1,
    )
    anchored_credit = anchored_stats["credit_assignment"]
    assert anchored_credit["final_state_anchored"] is True
    assert anchored_credit["trajectory_advantage_mass_conserved"] is True
    assert anchored_credit["active_trajectory_count"] == 7
    assert anchored_credit["inactive_trajectory_count"] == 1
    assert anchored_credit["policy_gradient_denominator"] == 7
    assert anchored_credit["conservation_residual_max"] < 1e-8
    assert anchored_credit["unscored_actions_remain_masked"] is True
    assert anchored_model.weights.grad is not None
    group_advantages = torch.tensor(
        trainer.group_advantages([float(index) / 10.0 for index in range(8)]),
        dtype=torch.float32,
    )
    anchored_expected = torch.full((8,), kl_each)
    anchored_expected[:7] += -group_advantages[:7] / 7.0
    assert torch.allclose(
        anchored_model.weights.grad, anchored_expected, atol=2e-6, rtol=0.0
    )

    # R10 consumes the per-QA vector keyed by rollout/turn/action and builds a
    # strict None-aligned router payload. This one-QA/single-action fixture has
    # rho=1 and must retain the exact Round-09 edge path.
    args.credit_assignment = trainer.QA_SIGN_COHERENCE_CREDIT_ASSIGNMENT
    coherence_model = TinyModel()
    coherence_stats = trainer.accumulate_episode(
        model=coherence_model,
        tokenizer=TinyTokenizer(),
        scorer=DeterministicCounterfactualScorer(),
        episode_row=episode,
        data_dir="unused",
        args=args,
        accum_steps=1,
    )
    coherence_credit = coherence_stats["credit_assignment"]
    assert coherence_credit["qa_sign_coherence_active"] is True
    assert coherence_credit["qa_sign_coherence_stop_gradient_metadata"] is True
    assert coherence_credit["qa_sign_coherence_action_count"] == 7
    assert coherence_credit["qa_sign_coherence_histogram"]["1"] == 6
    assert coherence_credit["qa_sign_coherence_histogram"]["0"] == 1
    assert coherence_credit["qa_sign_coherence_effective_segment_count"] == 0
    assert coherence_model.weights.grad is not None
    assert torch.allclose(
        coherence_model.weights.grad, anchored_expected, atol=2e-6, rtol=0.0
    )

    # R11 constructs adjusted and exact-R9 singleton vectors through distinct,
    # strict keyed paths. This single-action fixture has no multi-action
    # component, so both final routes must remain byte-for-byte identical and
    # the pre-update activation gate would correctly reject a silent step.
    args.credit_assignment = trainer.PROVENANCE_COALITION_CREDIT_ASSIGNMENT
    coalition_model = TinyModel()
    coalition_stats = trainer.accumulate_episode(
        model=coalition_model,
        tokenizer=TinyTokenizer(),
        scorer=DeterministicCounterfactualScorer(),
        episode_row=episode,
        data_dir="unused",
        args=args,
        accum_steps=1,
    )
    coalition_credit = coalition_stats["credit_assignment"]
    coalition_diagnostic = coalition_stats["action_difference_diagnostic"]
    assert coalition_credit["provenance_coalition_interaction_active"] is True
    assert coalition_credit["coalition_candidate_component_count"] == 0
    assert coalition_credit["coalition_scorer_calls"] == 0
    assert coalition_credit["coalition_round09_masks_exact"] is True
    assert coalition_credit[
        "coalition_final_weights_effectively_changed_vs_round09"
    ] is False
    assert coalition_credit["coalition_final_weight_difference_max"] == 0.0
    assert coalition_diagnostic["coalition_interaction_enabled"] is True
    assert coalition_diagnostic["total_scorer_calls"] == 7
    assert coalition_model.weights.grad is not None
    assert torch.allclose(
        coalition_model.weights.grad, anchored_expected, atol=2e-6, rtol=0.0
    )

    monkeypatch.setattr(
        trainer,
        "ref_completion_logprobs",
        lambda model, tokenizer, prompt, completion, *args, **kwargs: (
            torch.full((len(completion) - 1,), -1.0)
        ),
    )
    model.zero_grad(set_to_none=True)
    with pytest.raises(RuntimeError, match="exact policy/reference/token length"):
        trainer.accumulate_episode(
            model=model,
            tokenizer=TinyTokenizer(),
            scorer=DeterministicCounterfactualScorer(),
            episode_row=episode,
            data_dir="unused",
            args=args,
            accum_steps=1,
        )


def test_trace_native_loao_activation_gate_passes_and_fails_closed() -> None:
    def row(
        active: bool,
        scored: int,
        mass: float,
        *,
        admitted: int = 1,
        full_matches: int = 1,
        final_matches: int = 1,
        processing_failures: int = 0,
        grad_norm: float = 0.25,
    ) -> dict:
        return {
            "credit_assignment": {
                "active": active,
                "scored_action_count": scored,
                "total_action_count": 10,
                "token_mass_residual_max": 1e-12,
            },
            "action_difference_diagnostic": {
                "paired_rows": scored,
                "trace_admitted_rollouts": admitted,
                "full_replay_matched_rollouts": full_matches,
                "online_final_matched_rollouts": final_matches,
                "trace_processing_failed_rollouts": processing_failures,
            },
            "policy_gradient_abs_advantage_mass": mass,
            "reward_mean": 0.5,
            "kl_per_token": 0.001,
            "grad_norm": grad_norm,
        }

    passed = trainer.summarize_loao_activation(
        [row(True, 4, 2.0), row(False, 1, 0.0)],
        min_active_group_fraction=0.5,
        min_scored_action_fraction=0.05,
        min_credit_pairs=4,
        min_pg_abs_mass=1e-8,
        max_token_mass_residual=1e-8,
        reference_reward_mean=0.5,
        reference_kl_per_token=0.001,
    )
    assert passed["passed"]
    assert passed["active_group_fraction"] == 0.5
    assert passed["scored_action_fraction"] == 0.25

    routed_rows = [row(True, 1, 2.0), row(True, 1, 2.0)]
    for routed_row in routed_rows:
        routed_row["credit_assignment"].update({
            "routed_action_count": 10,
            "fallback_action_count": 9,
        })
    routed = trainer.summarize_loao_activation(
        routed_rows,
        min_active_group_fraction=0.5,
        min_scored_action_fraction=0.05,
        min_credit_pairs=2,
        min_pg_abs_mass=1e-8,
        max_token_mass_residual=1e-8,
    )
    assert routed["passed"]
    assert routed["routed_action_fraction"] == pytest.approx(1.0)
    assert routed["fallback_actions"] == 18
    assert routed["checks"]["routed_action_fraction"] is True

    failed = trainer.summarize_loao_activation(
        [row(False, 0, 0.0), row(False, 0, 0.0)],
        min_active_group_fraction=0.5,
        min_scored_action_fraction=0.05,
        min_credit_pairs=4,
        min_pg_abs_mass=1e-8,
        max_token_mass_residual=1e-8,
    )
    assert not failed["passed"]
    assert failed["checks"]["active_group_fraction"] is False
    assert failed["checks"]["policy_gradient_abs_advantage_mass"] is False


def test_support_confined_activation_gate_requires_real_estimator_change() -> None:
    def row(effective_segments: int, effective_trajectories: int) -> dict:
        return {
            "credit_assignment": {
                "active": True,
                "scored_action_count": 4,
                "total_action_count": 8,
                "token_mass_residual_max": 0.0,
                "support_confined_variance_control_active": True,
                "support_confined_evaluated_segment_count": 4,
                "support_confined_eligible_segment_count": 2,
                "support_confined_effective_segment_count": effective_segments,
                "support_confined_effective_trajectory_count": effective_trajectories,
                "support_confined_zero_mask_residual_max": 0.0,
            },
            "action_difference_diagnostic": {
                "paired_rows": 4,
                "trace_admitted_rollouts": 1,
                "full_replay_matched_rollouts": 1,
                "online_final_matched_rollouts": 1,
                "trace_processing_failed_rollouts": 0,
            },
            "policy_gradient_abs_advantage_mass": 1.0,
            "reward_mean": 0.5,
            "kl_per_token": 0.001,
            "grad_norm": 0.25,
        }

    passed = trainer.summarize_loao_activation(
        [row(1, 1), row(0, 0)],
        min_active_group_fraction=0.5,
        min_scored_action_fraction=0.05,
        min_credit_pairs=4,
        min_pg_abs_mass=1e-8,
        max_token_mass_residual=1e-8,
    )
    assert passed["passed"]
    assert passed["checks"]["support_confined_estimator_activated"] is True
    assert passed["support_confined_variance_control"]["effective_segments"] == 1

    inactive = trainer.summarize_loao_activation(
        [row(0, 0), row(0, 0)],
        min_active_group_fraction=0.5,
        min_scored_action_fraction=0.05,
        min_credit_pairs=4,
        min_pg_abs_mass=1e-8,
        max_token_mass_residual=1e-8,
    )
    assert not inactive["passed"]
    assert inactive["checks"]["support_confined_estimator_activated"] is False


def test_qa_sign_coherence_gate_requires_change_relative_to_round09() -> None:
    def row(effective_segments: int, effective_trajectories: int) -> dict:
        return {
            "credit_assignment": {
                "active": True,
                "scored_action_count": 4,
                "total_action_count": 4,
                "token_mass_residual_max": 0.0,
                # R9 itself changed relative to R6 in both cases. This must not
                # be enough to pass the distinct R10 activation gate.
                "support_confined_variance_control_active": True,
                "support_confined_evaluated_segment_count": 1,
                "support_confined_eligible_segment_count": 1,
                "support_confined_effective_segment_count": 1,
                "support_confined_effective_trajectory_count": 1,
                "support_confined_zero_mask_residual_max": 0.0,
                "qa_sign_coherence_active": True,
                "qa_sign_coherence_evaluated_segment_count": 1,
                "qa_sign_coherence_eligible_segment_count": 1,
                "qa_sign_coherence_effective_segment_count": effective_segments,
                "qa_sign_coherence_effective_trajectory_count": effective_trajectories,
                "qa_sign_coherence_action_count": 4,
                "qa_sign_coherence_non_unity_action_count": 2,
                "qa_sign_coherence_histogram": {"1": 2, "(0.25,0.5]": 2},
                "qa_sign_coherence_zero_mask_residual_max": 0.0,
                "qa_sign_coherence_stop_gradient_metadata": True,
            },
            "action_difference_diagnostic": {
                "paired_rows": 4,
                "trace_admitted_rollouts": 1,
                "full_replay_matched_rollouts": 1,
                "online_final_matched_rollouts": 1,
                "trace_processing_failed_rollouts": 0,
            },
            "policy_gradient_abs_advantage_mass": 1.0,
            "reward_mean": 0.5,
            "kl_per_token": 0.001,
            "grad_norm": 0.25,
        }

    passed = trainer.summarize_loao_activation(
        [row(1, 1)],
        min_active_group_fraction=0.5,
        min_scored_action_fraction=0.05,
        min_credit_pairs=4,
        min_pg_abs_mass=1e-8,
        max_token_mass_residual=1e-8,
    )
    assert passed["passed"]
    assert passed["checks"]["qa_sign_coherence_estimator_activated"] is True
    assert passed["qa_sign_coherence"]["effective_segments_vs_round09"] == 1

    identity = trainer.summarize_loao_activation(
        [row(0, 0)],
        min_active_group_fraction=0.5,
        min_scored_action_fraction=0.05,
        min_credit_pairs=4,
        min_pg_abs_mass=1e-8,
        max_token_mass_residual=1e-8,
    )
    assert not identity["passed"]
    assert identity["checks"]["support_confined_estimator_activated"] is True
    assert identity["checks"]["qa_sign_coherence_estimator_activated"] is False


def _state_transition_activation_row(
    *, eligible: int, effective: int, trajectories: int, difference: float,
) -> dict:
    return {
        "credit_assignment": {
            "mode": trainer.STATE_TRANSITION_TRUNK_BRANCH_CREDIT_ASSIGNMENT,
            "active": True,
            "scored_action_count": 4,
            "routed_action_count": 4,
            "total_action_count": 4,
            "token_mass_residual_max": 0.0,
            "support_confined_variance_control_active": True,
            "support_confined_evaluated_segment_count": 1,
            "support_confined_eligible_segment_count": 1,
            "support_confined_effective_segment_count": 1,
            "support_confined_effective_trajectory_count": 1,
            "support_confined_zero_mask_residual_max": 0.0,
            "state_transition_trunk_branch_active": True,
            "state_transition_scored_trunk_count": eligible,
            "state_transition_eligible_segment_count": eligible,
            "state_transition_effective_segment_count": effective,
            "state_transition_effective_trajectory_count": trajectories,
            "state_transition_final_weight_difference_max": difference,
            "state_transition_effectiveness_epsilon": 1e-6,
            "state_transition_round09_masks_exact": True,
            "state_transition_comparison_masks_exact": True,
            "state_transition_stop_gradient_metadata": True,
            "state_transition_hard_zero_residual_max": 0.0,
            "state_transition_segment_conservation_residual_max": 0.0,
            "state_transition_round09_baseline_conservation_residual_max": 0.0,
            "state_transition_round09_baseline_segment_residual_max": 0.0,
        },
        "action_difference_diagnostic": {
            "paired_rows": 4,
            "rollouts": 1,
            "trace_admitted_rollouts": 1,
            "full_replay_matched_rollouts": 1,
            "online_final_matched_rollouts": 1,
            "trace_processing_failed_rollouts": 0,
            "state_transition_scorer_calls": min(1, eligible),
            "state_transition_answer_qa_calls": min(1, eligible),
            "total_scorer_calls": 4 + min(1, eligible),
            "total_answer_qa_calls": 16 + min(1, eligible),
            "max_state_transition_scorer_calls_per_rollout": 1,
            "max_state_transition_answer_qa_calls_per_rollout": 16,
        },
        "policy_gradient_abs_advantage_mass": 1.0,
        "reward_mean": 0.5,
        "kl_per_token": 0.001,
        "grad_norm": 0.25,
    }


def _summarize_state_transition(rows: list[dict]) -> dict:
    return trainer.summarize_loao_activation(
        rows,
        min_active_group_fraction=0.5,
        min_scored_action_fraction=0.05,
        min_credit_pairs=4,
        min_pg_abs_mass=1e-8,
        max_token_mass_residual=1e-8,
    )


def test_state_transition_ddp_gate_accepts_effective_or_exact_identity() -> None:
    effective = _summarize_state_transition([
        _state_transition_activation_row(
            eligible=1, effective=1, trajectories=1, difference=2e-6,
        )
    ])
    assert effective["passed"]
    assert not effective["state_transition_trunk_branch"]["identity_step"]

    identity = _summarize_state_transition([
        _state_transition_activation_row(
            eligible=0, effective=0, trajectories=0, difference=0.0,
        )
    ])
    assert identity["passed"]
    assert identity["state_transition_trunk_branch"]["identity_step"]

    eligible_identity = _summarize_state_transition([
        _state_transition_activation_row(
            eligible=1, effective=0, trajectories=0, difference=0.0,
        )
    ])
    assert eligible_identity["passed"]
    assert eligible_identity["state_transition_trunk_branch"]["identity_step"]

    ineffective = _summarize_state_transition([
        _state_transition_activation_row(
            eligible=1, effective=0, trajectories=0, difference=5e-7,
        )
    ])
    assert not ineffective["passed"]
    assert not ineffective["state_transition_trunk_branch"]["identity_step"]
    assert ineffective["checks"][
        "state_transition_effective_or_exact_identity"
    ] is False


def _provenance_coalition_activation_row() -> dict:
    return {
        "credit_assignment": {
            "mode": trainer.PROVENANCE_COALITION_CREDIT_ASSIGNMENT,
            "active": True,
            "scored_action_count": 4,
            "routed_action_count": 4,
            "total_action_count": 4,
            "token_mass_residual_max": 0.0,
            "support_confined_variance_control_active": True,
            "support_confined_evaluated_segment_count": 1,
            "support_confined_eligible_segment_count": 1,
            "support_confined_effective_segment_count": 1,
            "support_confined_effective_trajectory_count": 1,
            "support_confined_zero_mask_residual_max": 0.0,
            "conservation_residual_max": 0.0,
            "segment_conservation_residual_max": 0.0,
            "provenance_coalition_interaction_active": True,
            "coalition_effective_component_count": 1,
            "coalition_effective_trajectory_count": 1,
            "coalition_changed_action_weight_count": 2,
            "coalition_changed_weight_trajectory_count": 1,
            "coalition_final_weight_difference_max": 2e-6,
            "coalition_final_weights_effectively_changed_vs_round09": True,
            "coalition_effectiveness_epsilon": 1e-6,
            "coalition_round09_masks_exact": True,
            "coalition_stop_gradient_metadata": True,
            "coalition_score_conservation_residual_max": 0.0,
            "coalition_round09_baseline_conservation_residual_max": 0.0,
            "coalition_round09_baseline_segment_conservation_residual_max": 0.0,
            "coalition_round09_baseline_zero_mask_residual_max": 0.0,
        },
        "action_difference_diagnostic": {
            "paired_rows": 4,
            "rollouts": 1,
            "trace_admitted_rollouts": 1,
            "full_replay_matched_rollouts": 1,
            "online_final_matched_rollouts": 1,
            "trace_processing_failed_rollouts": 0,
            "coalition_scorer_calls": 1,
            "coalition_answer_qa_calls": 2,
            "max_coalition_answer_qa_calls_per_rollout": 16,
        },
        "policy_gradient_abs_advantage_mass": 1.0,
        "reward_mean": 0.5,
        "kl_per_token": 0.001,
        "grad_norm": 0.25,
    }


def _summarize_provenance_coalition(rows: list[dict]) -> dict:
    return trainer.summarize_loao_activation(
        rows,
        min_active_group_fraction=0.5,
        min_scored_action_fraction=0.05,
        min_credit_pairs=4,
        min_pg_abs_mass=1e-8,
        max_token_mass_residual=1e-8,
    )


def test_provenance_coalition_activation_requires_component_and_final_weight_delta() -> None:
    passed = _summarize_provenance_coalition([
        _provenance_coalition_activation_row()
    ])
    assert passed["passed"]
    assert passed["checks"][
        "coalition_effective_component_and_trajectory"
    ] is True
    assert passed["checks"][
        "coalition_final_routed_weight_changed_vs_round09"
    ] is True
    assert passed["provenance_coalition_interaction"][
        "final_weight_difference_max"
    ] == pytest.approx(2e-6)

    no_component = _provenance_coalition_activation_row()
    no_component["credit_assignment"].update({
        "coalition_effective_component_count": 0,
        "coalition_effective_trajectory_count": 0,
    })
    failed_component = _summarize_provenance_coalition([no_component])
    assert not failed_component["passed"]
    assert failed_component["checks"][
        "coalition_effective_component_and_trajectory"
    ] is False

    no_final_delta = _provenance_coalition_activation_row()
    no_final_delta["credit_assignment"].update({
        "coalition_final_weight_difference_max": 1e-6,
        "coalition_changed_action_weight_count": 0,
        "coalition_changed_weight_trajectory_count": 0,
        "coalition_final_weights_effectively_changed_vs_round09": False,
    })
    failed_delta = _summarize_provenance_coalition([no_final_delta])
    assert not failed_delta["passed"]
    assert failed_delta["checks"][
        "coalition_final_routed_weight_changed_vs_round09"
    ] is False


@pytest.mark.parametrize(
    "field,value,failed_check",
    [
        ("coalition_round09_masks_exact", False, "coalition_round09_masks_exact"),
        (
            "coalition_round09_baseline_zero_mask_residual_max",
            1e-12,
            "coalition_round09_off_support_exact_zero",
        ),
        (
            "coalition_round09_baseline_segment_conservation_residual_max",
            2e-4,
            "coalition_round09_mass_conservation",
        ),
        (
            "coalition_stop_gradient_metadata",
            False,
            "coalition_stop_gradient_metadata",
        ),
    ],
)
def test_provenance_coalition_activation_fails_structural_contract(
    field: str, value: object, failed_check: str
) -> None:
    row = _provenance_coalition_activation_row()
    row["credit_assignment"][field] = value
    activation = _summarize_provenance_coalition([row])
    assert not activation["passed"]
    assert activation["checks"][failed_check] is False


def _ordered_prefix_activation_row() -> dict:
    return {
        "credit_assignment": {
            "mode": trainer.ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT,
            "active": True,
            "scored_action_count": 4,
            "routed_action_count": 4,
            "total_action_count": 4,
            "token_mass_residual_max": 0.0,
            "support_confined_variance_control_active": True,
            "support_confined_evaluated_segment_count": 1,
            "support_confined_eligible_segment_count": 1,
            "support_confined_effective_segment_count": 1,
            "support_confined_effective_trajectory_count": 1,
            "support_confined_zero_mask_residual_max": 0.0,
            "conservation_residual_max": 0.0,
            "segment_conservation_residual_max": 0.0,
            "ordered_prefix_path_active": True,
            "ordered_prefix_complete_same_segment_component_count": 1,
            "ordered_prefix_complete_same_segment_trajectory_count": 1,
            "ordered_prefix_linked_effective_component_count": 1,
            "ordered_prefix_linked_effective_trajectory_count": 1,
            "ordered_prefix_centered_score_contrast_delta_max": 3e-6,
            "ordered_prefix_changed_action_weight_count": 2,
            "ordered_prefix_changed_weight_trajectory_count": 1,
            "ordered_prefix_final_weight_difference_max": 2e-6,
            "ordered_prefix_effectiveness_epsilon": 1e-6,
            "ordered_prefix_round09_masks_exact": True,
            "ordered_prefix_stop_gradient_metadata": True,
            "ordered_prefix_scores_finite": True,
            "ordered_prefix_same_rollout_same_segment": True,
            "ordered_prefix_telescoping_residual_max": 0.0,
            "ordered_prefix_candidate_zero_mask_residual_max": 0.0,
            "ordered_prefix_round09_baseline_zero_mask_residual_max": 0.0,
            "ordered_prefix_round09_baseline_conservation_residual_max": 0.0,
            "ordered_prefix_round09_baseline_segment_conservation_residual_max": 0.0,
        },
        "action_difference_diagnostic": {
            "paired_rows": 4,
            "rollouts": 1,
            "trace_admitted_rollouts": 1,
            "full_replay_matched_rollouts": 1,
            "online_final_matched_rollouts": 1,
            "trace_processing_failed_rollouts": 0,
            "ordered_prefix_scorer_calls": 2,
            "ordered_prefix_answer_qa_calls": 8,
            "total_scorer_calls": 6,
            "total_answer_qa_calls": 24,
            "max_ordered_prefix_scorer_calls_per_rollout": 4,
            "max_ordered_prefix_answer_qa_calls_per_rollout": 64,
        },
        "policy_gradient_abs_advantage_mass": 1.0,
        "reward_mean": 0.5,
        "kl_per_token": 0.001,
        "grad_norm": 0.25,
    }


def _summarize_ordered_prefix(rows: list[dict]) -> dict:
    return trainer.summarize_loao_activation(
        rows,
        min_active_group_fraction=0.5,
        min_scored_action_fraction=0.05,
        min_credit_pairs=4,
        min_pg_abs_mass=1e-8,
        max_token_mass_residual=1e-8,
    )


def test_ordered_prefix_gate_requires_one_linked_rollout_segment_boolean() -> None:
    passed = _summarize_ordered_prefix([_ordered_prefix_activation_row()])
    assert passed["passed"]
    assert passed["checks"][
        "ordered_prefix_same_rollout_same_segment_linked_activation"
    ] is True

    # Global maxima remain above epsilon, but without the per-component linked
    # boolean they must not be combined into a false activation.
    unlinked = _ordered_prefix_activation_row()
    unlinked["credit_assignment"].update({
        "ordered_prefix_linked_effective_component_count": 0,
        "ordered_prefix_linked_effective_trajectory_count": 0,
    })
    failed = _summarize_ordered_prefix([unlinked])
    assert not failed["passed"]
    assert failed["checks"][
        "ordered_prefix_centered_contrast_changed"
    ] is True
    assert failed["checks"][
        "ordered_prefix_final_routed_weight_changed_vs_round09"
    ] is True
    assert failed["checks"][
        "ordered_prefix_same_rollout_same_segment_linked_activation"
    ] is False

    over_budget = _ordered_prefix_activation_row()
    over_budget["action_difference_diagnostic"][
        "ordered_prefix_answer_qa_calls"
    ] = 65
    failed_budget = _summarize_ordered_prefix([over_budget])
    assert not failed_budget["passed"]
    assert failed_budget["checks"][
        "ordered_prefix_complete_budget_compliance"
    ] is False


def test_ordered_prefix_linked_evidence_rejects_cross_segment_component() -> None:
    kwargs = {
        "candidate_scores": [[0.0, 2.0, -1.0, 1.0]],
        "baseline_scores": [[0.0, 1.0, 0.0, 1.0]],
        "operations_by_pair": [["ADD", "UPDATE", "ADD", "ADD"]],
        "candidate_weights": [[0.0, 0.8, -0.4, -0.4]],
        "baseline_weights": [[0.0, 0.5, -0.25, -0.25]],
        "pair_rollout_indices": [7],
    }
    same_segment = trainer.linked_ordered_prefix_activation_evidence(
        **kwargs, ordered_components_by_pair=[[(0, 1)]]
    )
    assert same_segment["linked_effective_component_count"] == 1
    assert same_segment["linked_effective_trajectory_count"] == 1
    assert same_segment["evidence"][0]["rollout_index"] == 7
    assert same_segment["evidence"][0]["logical_segment_index"] == 0

    cross_segment = trainer.linked_ordered_prefix_activation_evidence(
        **kwargs, ordered_components_by_pair=[[(1, 2)]]
    )
    assert cross_segment["complete_same_segment_component_count"] == 0
    assert cross_segment["linked_effective_component_count"] == 0
    assert cross_segment["evidence"] == []


@pytest.mark.parametrize(
    "field,value,failed_check",
    [
        (
            "ordered_prefix_round09_masks_exact",
            False,
            "ordered_prefix_round09_masks_exact",
        ),
        (
            "ordered_prefix_candidate_zero_mask_residual_max",
            1e-12,
            "ordered_prefix_candidate_off_support_exact_zero",
        ),
        (
            "ordered_prefix_round09_baseline_segment_conservation_residual_max",
            2e-4,
            "ordered_prefix_round09_mass_conservation",
        ),
        (
            "ordered_prefix_telescoping_residual_max",
            2e-12,
            "ordered_prefix_telescoping_conservation",
        ),
        (
            "ordered_prefix_stop_gradient_metadata",
            False,
            "ordered_prefix_stop_gradient_metadata",
        ),
        (
            "ordered_prefix_scores_finite",
            False,
            "ordered_prefix_scores_finite",
        ),
        (
            "ordered_prefix_same_rollout_same_segment",
            False,
            "ordered_prefix_linked_evidence_scope",
        ),
    ],
)
def test_ordered_prefix_gate_fails_each_structural_invariant(
    field: str, value: object, failed_check: str
) -> None:
    row = _ordered_prefix_activation_row()
    row["credit_assignment"][field] = value
    activation = _summarize_ordered_prefix([row])
    assert not activation["passed"]
    assert activation["checks"][failed_check] is False


def test_ordered_prefix_parser_and_metadata_seal_exact_round12_contract() -> None:
    main_source = inspect.getsource(trainer.main)
    mode = trainer.ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT
    assert "ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT" in main_source
    validation = main_source[main_source.index(
        "if args.credit_assignment == ORDERED_PREFIX_PATH_CREDIT_ASSIGNMENT:"
    ):]
    assert "args.loao_max_ablations_per_rollout != 4" in validation
    assert "args.loao_max_answer_qa_calls_per_rollout != 16" in validation
    assert "args.loao_max_ordered_prefix_scorer_calls_per_rollout != 4" in validation
    assert "args.loao_max_ordered_prefix_answer_qa_calls_per_rollout != 64" in validation
    assert "args.reward_scorer_manifest_sha256" in validation
    assert "args.reward_scorer_model_integrity_manifest_sha256" in validation

    ddp_source = inspect.getsource(trainer.run_ddp_training_loop)
    for field in (
        '"max_ordered_prefix_scorer_calls_per_rollout"',
        '"max_ordered_prefix_answer_qa_calls_per_rollout"',
        '"max_total_scorer_calls_per_rollout"',
        '"max_total_answer_qa_calls_per_rollout"',
        '"ordered_prefix_deletion_path"',
    ):
        assert field in ddp_source
    assert mode == "fixed_order_canonical_ordered_prefix_omission_path_v3"


def test_rollout_adapter_sync_postcondition_binds_final_step_sha(tmp_path) -> None:
    descriptor = {
        "optimizer_step": 10,
        "adapter_sha256": "a" * 64,
        "adapter_path": "/checkpoint/step-10",
    }
    receipt_dir = tmp_path / "rollout_sync_receipts"
    receipt_dir.mkdir()
    receipt = {
        "schema_version": "learning-harness-rollout-adapter-sync-v1",
        "status": "ACK_32_OF_32",
        **descriptor,
        "acknowledgements": [
            {
                "status": "ACK",
                "server_index": index,
                "optimizer_step": 10,
                "adapter_sha256": descriptor["adapter_sha256"],
            }
            for index in range(32)
        ],
    }
    path = receipt_dir / "adapter-sync-step-0010.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    observed = trainer.validate_rollout_adapter_sync_postcondition(
        output_dir=str(tmp_path), expected_descriptor=descriptor
    )
    assert observed["status"] == "ACK_32_OF_32"
    assert observed["adapter_sha256"] == descriptor["adapter_sha256"]

    receipt["acknowledgements"][31]["adapter_sha256"] = "b" * 64
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(RuntimeError, match="adapter-SHA postcondition"):
        trainer.validate_rollout_adapter_sync_postcondition(
            output_dir=str(tmp_path), expected_descriptor=descriptor
        )


def test_smoke_objective_source_rejects_symlink_root(tmp_path) -> None:
    root = Path(__file__).resolve().parents[2]
    linked = tmp_path / "linked-code-root"
    linked.symlink_to(root, target_is_directory=True)
    with pytest.raises(RuntimeError, match="must not be a symlink"):
        objective_source_identity(
            linked,
            tmp_path / "reference-code-root",
        )


def test_smoke_live_reward_kl_reference_is_report_only() -> None:
    source = inspect.getsource(trainer.run_loao_prelaunch_smoke)
    activation_start = source.index("activation = summarize_loao_activation(")
    activation_end = source.index("optimizer.zero_grad", activation_start)
    activation_call = source[activation_start:activation_end]
    assert "reference_reward_mean" not in activation_call
    assert "reference_kl_per_token" not in activation_call
    assert "REPORT_ONLY_NOT_A_PASS_FAIL_GATE" in source
    assert '"reward_reference_delta_abs_report_only"' in source
    assert '"kl_reference_delta_abs_report_only"' in source
    assert "objective_integrity[\"passed\"]" in source
    assert "live_reward_kl[\"passed\"]" in source


@pytest.mark.parametrize(
    "bad_row,failed_check",
    [
        (
            {
                "admitted": 2,
                "full_matches": 1,
                "final_matches": 1,
            },
            "all_admitted_traces_reconstructed",
        ),
        ({"processing_failures": 1}, "trace_processing_failures"),
        ({"grad_norm": math.nan}, "finite_gradient_norms"),
        ({"grad_norm": math.inf}, "finite_gradient_norms"),
    ],
)
def test_gathered_activation_gate_rejects_partial_trace_or_nonfinite_gradient(
    bad_row: dict, failed_check: str
) -> None:
    def row(**overrides: object) -> dict:
        values = {
            "admitted": 1,
            "full_matches": 1,
            "final_matches": 1,
            "processing_failures": 0,
            "grad_norm": 0.25,
        }
        values.update(overrides)
        return {
            "credit_assignment": {
                "active": True,
                "scored_action_count": 4,
                "total_action_count": 8,
                "token_mass_residual_max": 0.0,
            },
            "action_difference_diagnostic": {
                "paired_rows": 4,
                "trace_admitted_rollouts": values["admitted"],
                "full_replay_matched_rollouts": values["full_matches"],
                "online_final_matched_rollouts": values["final_matches"],
                "trace_processing_failed_rollouts": values["processing_failures"],
            },
            "policy_gradient_abs_advantage_mass": 1.0,
            "reward_mean": 0.5,
            "kl_per_token": 0.001,
            "grad_norm": values["grad_norm"],
        }

    activation = trainer.summarize_loao_activation(
        [row(**bad_row), row()],
        min_active_group_fraction=0.5,
        min_scored_action_fraction=0.05,
        min_credit_pairs=4,
        min_pg_abs_mass=1e-8,
        max_token_mass_residual=1e-8,
    )
    assert not activation["passed"]
    assert activation["checks"][failed_check] is False


def test_ddp_activation_gate_precedes_optimizer_mutation() -> None:
    source = inspect.getsource(trainer.run_ddp_training_loop)
    collective = source.index("dist.all_gather_object(gathered_stats, stats)")
    activation_call = source.index("loao_activation = summarize_loao_activation(")
    transition_receipt = source.index("global_transition_fields = {")
    gate = source.index(
        'if loao_activation is not None and not loao_activation["passed"]:'
    )
    optimizer_step = source.index("\n            optimizer.step()")
    assert collective < activation_call < transition_receipt < gate < optimizer_step
    failure_block = source[gate:optimizer_step]
    assert '"status": "ABORTED_BEFORE_OPTIMIZER_STEP"' in failure_block
    assert '"optimizer_step_applied": False' in failure_block
    assert "optimizer.zero_grad(set_to_none=True)" in failure_block


def test_sft_replay_adds_fixed_mass_field_normalized_gradient(monkeypatch) -> None:
    completion = json.dumps({
        "actions": [{
            "operation": "UPDATE",
            "target_memory_indices": [0],
            "memory": {"text": "new state"},
        }]
    }, separators=(",", ":"))

    class TinyTokenizer:
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            result = SimpleNamespace(input_ids=list(range(len(text))))
            if return_offsets_mapping:
                result.offset_mapping = [(i, i + 1) for i in range(len(text))]
            return result

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))
            self.config = SimpleNamespace(use_cache=True)

    model = TinyModel()
    monkeypatch.setattr(
        trainer,
        "completion_token_logprobs",
        lambda model, tokenizer, prompt, completion, *args, **kwargs: (
            model.weight.expand(len(completion))
        ),
    )
    args = SimpleNamespace(
        sft_replay_fraction=0.05,
        sft_replay_decision_aux_fraction=0.25,
        sft_replay_target_share=0.60,
        max_prompt_length=4096,
    )
    stats = trainer.accumulate_sft_replay(
        model,
        TinyTokenizer(),
        [{
            "sample_id": "update-0",
            "target_operation": "UPDATE",
            "prompt": "prompt",
            "completion": completion,
        }],
        args,
    )

    assert stats["rows"] == 1
    assert stats["fraction"] == 0.05
    assert stats["target_operations"] == ["UPDATE"]
    assert stats["completion_tokens"] == [len(completion)]
    assert model.weight.grad is not None
    # d(-log p)/dw = -1, scaled by the fixed 5% auxiliary mass.
    assert torch.allclose(model.weight.grad, torch.tensor(-0.05))


def test_action_difference_diagnostic_is_paired_and_logging_only() -> None:
    completion = json.dumps({
        "actions": [{
            "operation": "ADD",
            "target_memory_indices": [],
            "memory": {
                "text": "grounded",
                "metadata": {
                    "memory_type": "fact",
                    "topic": "grounded fact",
                    "main_subject": "A",
                    "participants": ["A"],
                    "event_time": {"value": "not_stated", "type": "not_stated"},
                    "date": "2024-01-01",
                    "timestamp": "2024-01-01",
                    "session_id": "D1",
                    "source_dialogue_ids": ["D1:1"],
                    "source_image_ids": [],
                    "retrieval_keywords": ["grounded"],
                    "temporal_status": "current",
                    "previous_state": "",
                },
                "images": [],
            },
        }]
    }, separators=(",", ":"))
    observation = {"text": "new evidence"}
    batch = parse_manager_batch(completion)
    post_records, action_log = apply_manager_action(
        [], observation, batch, related_old_memories=[]
    )
    trace = capture_canonical_executor_trace(
        completion=completion,
        parsed_batch=batch,
        pre_records=[],
        related_old_memories=[],
        new_observation=observation,
        post_records=post_records,
        action_log=action_log,
    )
    turn = TurnRecord(
        turn_index=0,
        prompt="prompt",
        completion=completion,
        num_completion_tokens=10,
        action_log=action_log,
        requested_operation="ADD",
        pre_action_records=[],
        related_old_memories=[],
        new_observation=observation,
        executor_trace=trace,
    )
    rollout = EpisodeRollout(
        rollout_index=0,
        turns=[turn],
        final_records=post_records,
        per_qa=[{"qa_index": 0, "f1": 0.8, "retrieved_ids": ["D1:1"]}],
    )

    class Scorer:
        def score_group(self, records, qa_group, speaker_a, speaker_b):
            return {
                "mean_f1": 0.2,
                "per_qa": [
                    {"qa_index": row["qa_index"], "f1": 0.2}
                    for row in qa_group
                ],
            }

    rows, summary = trainer.collect_action_difference_diagnostic(
        scorer=Scorer(),
        episode_row={
            "data_name": "domain",
            "sample_id": "sample",
            "episode_index": 0,
            "speaker_a": "A",
            "speaker_b": "B",
            "qa_group": [{"qa_index": 0, "clue": ["D1:1"]}],
        },
        rollouts=[rollout],
        max_ablations=2,
    )
    assert len(rows) == 1
    assert rows[0]["coalition_score"] == 0.8
    assert rows[0]["difference_score"] == pytest.approx(0.6)
    assert summary["scorer_calls"] == 1
    assert summary["logging_only_no_difference_gradient"] is True

    balanced_rows, balanced_summary = trainer.collect_action_difference_diagnostic(
        scorer=Scorer(),
        episode_row={
            "data_name": "domain",
            "sample_id": "sample",
            "episode_index": 0,
            "speaker_a": "A",
            "speaker_b": "B",
            "qa_group": [{"qa_index": 0, "clue": ["D1:1"]}],
        },
        rollouts=[rollout],
        max_ablations=2,
        retention_qa_group=[{"qa_index": 0, "clue": ["D1:1"]}],
        retention_per_qa_by_rollout=[[
            {"qa_index": 0, "f1": 0.7, "retrieved_ids": ["D1:1"]}
        ]],
        include_retention=True,
    )
    assert [row["qa_channel"] for row in balanced_rows] == ["current", "retention"]
    assert balanced_summary["scorer_calls"] == 2
    assert balanced_summary["per_channel_max_ablations"] == {
        "current": 1, "retention": 1,
    }
    assert balanced_summary["channel_pairs"] == {"current": 1, "retention": 1}
