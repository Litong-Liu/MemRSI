#!/usr/bin/env python3
"""Audit V3 decision-label coverage and seal an optional SFT replay schedule.

Natural online episodes should not receive invented operation/target labels.
This audit measures that structural gap and builds a deterministic, proposal-
only replay schedule from execution-validated SFT rows. It does not launch or
authorize a training arm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from hierarchical_credit import action_field_spans


TARGET_OPERATIONS = ("DELETE", "MIXED", "NOOP", "UPDATE")
PAIR_CYCLE = (("DELETE", "MIXED"), ("NOOP", "UPDATE"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_row_id(row: Mapping[str, Any]) -> str:
    for key in ("sample_id", "challenge_id", "source_sample_id"):
        value = str(row.get(key) or "").strip()
        if value:
            return value
    return hashlib.sha256(
        (str(row.get("prompt") or "") + "\0" + str(row.get("completion") or "")).encode()
    ).hexdigest()[:24]


def explicit_contract_valid(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    operation = str(contract.get("expected_primary_operation") or "").upper()
    targets = contract.get("required_update_target_indices")
    if operation not in {"ADD", "UPDATE", "DELETE", "NOOP", "MIXED"}:
        return False
    if targets is None:
        return True
    return (
        operation in {"UPDATE", "MIXED"}
        and isinstance(targets, list)
        and bool(targets)
        and all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                for value in targets)
        and len(set(targets)) == len(targets)
    )


def build_schedule(
    rows: Sequence[Mapping[str, Any]], *, steps: int
) -> list[dict[str, Any]]:
    """Return two deterministic replay rows per optimizer step.

    Each step pairs one scarce inert/destructive contract with one write
    contract. Bucket cursors are global, so the two-epoch 181-episode recipe
    uses 92 unique rows before any cycling is necessary.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    buckets: dict[str, list[Mapping[str, Any]]] = {name: [] for name in TARGET_OPERATIONS}
    for row in rows:
        operation = str(row.get("target_operation") or "").upper()
        if operation not in buckets:
            raise ValueError(f"unsupported target_operation: {operation!r}")
        buckets[operation].append(row)
    missing = [name for name, values in buckets.items() if not values]
    if missing:
        raise ValueError(f"replay data lacks target-operation buckets: {missing}")
    for values in buckets.values():
        values.sort(key=stable_row_id)

    cursors = Counter()
    schedule: list[dict[str, Any]] = []
    for step in range(steps):
        pair = PAIR_CYCLE[step % len(PAIR_CYCLE)]
        chosen = []
        for operation in pair:
            bucket = buckets[operation]
            position = cursors[operation]
            row = bucket[position % len(bucket)]
            cursors[operation] += 1
            chosen.append({
                "target_operation": operation,
                "row_id": stable_row_id(row),
                "bucket_cycle": position // len(bucket),
            })
        schedule.append({"optimizer_step": step, "rows": chosen})
    return schedule


def flatten_rows(schedule: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for step in schedule for row in step["rows"]]


def build_report(
    episodes: Sequence[Mapping[str, Any]],
    replay_rows: Sequence[Mapping[str, Any]],
    *,
    epochs: int,
    episodes_per_step: int,
) -> dict[str, Any]:
    if epochs < 1 or episodes_per_step < 1:
        raise ValueError("epochs and episodes_per_step must be positive")
    contracts = [row.get("credit_contract") for row in episodes]
    valid_contracts = sum(explicit_contract_valid(value) for value in contracts)

    action_counts: Counter[str] = Counter()
    strict_actions = 0
    nonempty_operation_spans = 0
    nonempty_target_spans = 0
    for row in replay_rows:
        spans = action_field_spans(str(row.get("completion") or ""))
        strict_actions += len(spans)
        for span in spans:
            if span.operation_value_span[1] > span.operation_value_span[0]:
                nonempty_operation_spans += 1
            if span.target_memory_indices_value_span[1] > span.target_memory_indices_value_span[0]:
                nonempty_target_spans += 1
        parsed = json.loads(str(row["completion"]))
        action_counts.update(
            str(action.get("operation") or "").upper()
            for action in parsed.get("actions", [])
        )

    steps_per_epoch = math.ceil(len(episodes) / episodes_per_step)
    total_steps = epochs * steps_per_epoch
    schedule = build_schedule(replay_rows, steps=total_steps)
    scheduled = flatten_rows(schedule)
    scheduled_ids = [str(row["row_id"]) for row in scheduled]
    scheduled_ops = Counter(str(row["target_operation"]) for row in scheduled)

    return {
        "kind": "v3_decision_replay_recipe_audit_v1",
        "status": "PROPOSAL_ONLY_NOT_LAUNCHED",
        "natural_online_episodes": {
            "episodes": len(episodes),
            "episodes_with_credit_contract": sum(value is not None for value in contracts),
            "episodes_with_valid_explicit_decision_contract": valid_contracts,
            "natural_decision_channel_policy": (
                "masked unless an explicit valid credit_contract exists; no inferred labels"
            ),
        },
        "execution_validated_sft_replay": {
            "rows": len(replay_rows),
            "target_operation_rows": dict(sorted(Counter(
                str(row.get("target_operation") or "").upper() for row in replay_rows
            ).items())),
            "strict_actions": strict_actions,
            "emitted_actions": dict(sorted(action_counts.items())),
            "actions_with_operation_span": nonempty_operation_spans,
            "actions_with_target_span": nonempty_target_spans,
        },
        "proposed_secondary_arm": {
            "purpose": (
                "anti-collapse regularization after the controlled V3 credit-only arm; "
                "not a substitute for online reward improvement"
            ),
            "epochs": epochs,
            "episodes_per_optimizer_step": episodes_per_step,
            "optimizer_steps_per_epoch": steps_per_epoch,
            "optimizer_steps": total_steps,
            "sft_rows_per_optimizer_step": 2,
            "scheduled_row_slots": len(scheduled),
            "unique_scheduled_rows": len(set(scheduled_ids)),
            "repeated_slots": len(scheduled_ids) - len(set(scheduled_ids)),
            "scheduled_target_operations": dict(sorted(scheduled_ops.items())),
            "candidate_loss_mix": {
                "rl_fraction": 0.95,
                "sft_fraction": 0.05,
                "sft_base_completion_ce_fraction": 0.75,
                "sft_decision_aux_fraction": 0.25,
                "target_share_within_decision_aux": 0.60,
            },
            "gradient_ordering_invariant": [
                "accumulate RL episode groups",
                "rescale a partial RL window before adding auxiliary gradients",
                "average the two SFT rows and apply the fixed 0.05 mixture coefficient",
                "clip the combined gradient once, then optimizer.step",
            ],
            "schedule": schedule,
        },
        "selection_contract": {
            "primary_ablation": (
                "run V3 credit-only first; add this replay arm only as a separately named factor"
            ),
            "must_not_select_on": ["operation balance alone", "training reward alone"],
            "select_on": [
                "held-out answer quality",
                "gold-clue retrieval recall by dataset and horizon",
                "text/visual/conflict/retention structural success",
                "validity, truncation, KL, entropy, and operation distribution as safety diagnostics",
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--sft-replay", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--episodes-per-step", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = build_report(
        read_jsonl(args.episodes),
        read_jsonl(args.sft_replay),
        epochs=args.epochs,
        episodes_per_step=args.episodes_per_step,
    )
    report["inputs"] = {
        "episodes": str(args.episodes),
        "episodes_sha256": sha256(args.episodes),
        "sft_replay": str(args.sft_replay),
        "sft_replay_sha256": sha256(args.sft_replay),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "natural_valid_contracts": report["natural_online_episodes"][
            "episodes_with_valid_explicit_decision_contract"
        ],
        "sft_actions": report["execution_validated_sft_replay"]["strict_actions"],
        "scheduled_unique_rows": report["proposed_secondary_arm"]["unique_scheduled_rows"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
