#!/usr/bin/env python3
"""Plan bounded action-difference scoring cost on the real episode set."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _identity(row: dict[str, Any]) -> str:
    return f"{row.get('data_name')}:{row.get('sample_id')}:{row.get('episode_index')}"


def _stable_rank(row: dict[str, Any], salt: str) -> str:
    return hashlib.sha256(f"{salt}:{_identity(row)}".encode()).hexdigest()


def _max_retention_horizon(row: dict[str, Any]) -> int:
    return max(
        (
            int(qa.get("_retention_horizon_sessions") or 0)
            for qa in row.get("retention_qa_group") or []
        ),
        default=0,
    )


def _multi_clue_qas(row: dict[str, Any]) -> int:
    return sum(
        len(qa.get("clue") or []) > 1
        for qa in row.get("qa_group") or []
    )


def _diagnostic_subset(rows: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    if size < 1 or size > len(rows):
        raise ValueError("diagnostic size must be within the episode count")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["data_name"])].append(row)
    for domain in grouped:
        grouped[domain].sort(key=lambda row: (
            -_max_retention_horizon(row),
            -_multi_clue_qas(row),
            int(row.get("num_prefix_turns") or 0),
            _stable_rank(row, "difference-diagnostic"),
        ))
    selected: list[dict[str, Any]] = []
    depth = 0
    domains = sorted(grouped)
    while len(selected) < size:
        progressed = False
        for domain in domains:
            if depth < len(grouped[domain]):
                selected.append(grouped[domain][depth])
                progressed = True
                if len(selected) == size:
                    break
        if not progressed:
            raise RuntimeError("could not fill diagnostic subset")
        depth += 1
    return selected


def _cost(
    rows: list[dict[str, Any]], *, epochs: int, generations: int,
    max_ablations: int,
) -> dict[str, Any]:
    if min(epochs, generations, max_ablations) < 1:
        raise ValueError("epochs, generations, and max_ablations must be positive")
    multiplier = epochs * generations * max_ablations
    current_qas = sum(len(row.get("qa_group") or []) for row in rows)
    retention_qas = sum(len(row.get("retention_qa_group") or []) for row in rows)
    return {
        "episodes_per_epoch": len(rows),
        "epochs": epochs,
        "rollouts": len(rows) * epochs * generations,
        "max_scorer_group_calls": len(rows) * multiplier,
        "max_current_qa_answers": current_qas * multiplier,
        "max_retention_qa_answers_if_separately_ablated": retention_qas * multiplier,
        "domains": len({str(row["data_name"]) for row in rows}),
        "max_retention_horizon": max(
            (_max_retention_horizon(row) for row in rows), default=0
        ),
        "multi_clue_current_qas": sum(_multi_clue_qas(row) for row in rows),
        "episode_identities": [_identity(row) for row in rows],
    }


def audit(path: Path) -> dict[str, Any]:
    rows = _rows(path)
    if not rows:
        raise ValueError("episode input is empty")
    diagnostic = _diagnostic_subset(rows, min(12, len(rows)))
    sparse_count = math.ceil(0.25 * len(rows))
    sparse = sorted(
        rows, key=lambda row: _stable_rank(row, "difference-sparse-arm")
    )[:sparse_count]
    diagnostic_cost = _cost(
        diagnostic, epochs=1, generations=4, max_ablations=1
    )
    per_channel_calls = int(diagnostic_cost["max_scorer_group_calls"])
    diagnostic_cost.update({
        "max_scorer_group_calls": 2 * per_channel_calls,
        "channel_scorer_group_calls": {
            "current": per_channel_calls,
            "retention": per_channel_calls,
        },
        "max_ablations_per_rollout": 2,
        "max_ablations_per_channel": {"current": 1, "retention": 1},
        "channel_policy": (
            "one current-QA and one retention-QA candidate per rollout; an unused "
            "channel slot is not reassigned, preserving the predeclared balance"
        ),
    })
    return {
        "schema_version": 1,
        "kind": "action_difference_reward_budget_audit_v1",
        "status": "COST_PLAN_NOT_A_MODEL_RESULT",
        "source": str(path),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "episodes": len(rows),
        "full_training_upper_bound": _cost(
            rows, epochs=2, generations=8, max_ablations=4
        ),
        "diagnostic_arm": {
            **diagnostic_cost,
            "selection": (
                "one deterministic high-horizon/multi-clue episode per domain "
                "before taking a second from any domain"
            ),
        },
        "sparse_training_arm": {
            **_cost(sparse, epochs=2, generations=8, max_ablations=1),
            "selection": "lowest stable salted identity hashes; fixed 25% subset",
        },
        "recommendation": (
            "Run the balanced current/retention diagnostic as logging-only first; "
            "measure sign agreement and rank correlation against coalition credit. "
            "Do not launch the full "
            "11,584-call arm. If a gradient arm is justified, start with the fixed "
            "25% subset and one ablation per rollout, without changing LR or data."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = audit(args.episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
