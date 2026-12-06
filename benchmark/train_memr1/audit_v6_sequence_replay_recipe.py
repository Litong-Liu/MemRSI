#!/usr/bin/env python3
"""Seal a sequence-stratified auxiliary replay proposal from manager SFT v6.

Operation-balanced replay can still teach a spurious rule when an operation is
always observed in one action position or one fixed co-occurrence pattern.  This
audit selects a deterministic, no-repeat 92-row schedule for the declared
two-epoch/181-episode GRPO recipe.  It is proposal-only: it neither changes the
sealed credit A/B nor launches training.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


OPS = frozenset({"ADD", "UPDATE", "DELETE", "NOOP"})
PUBLISHED_V6_SHA256 = "a7546255b5029d0372183e61606434de123654293125ce997418d16b769530bf"
DEFAULT_PATTERN_QUOTAS = {
    "ADD": 12,
    "ADD>ADD": 8,
    "UPDATE>UPDATE": 8,
    "DELETE>ADD": 6,
    "DELETE>UPDATE": 6,
    "UPDATE>UPDATE>ADD": 9,
    "NOOP": 20,
    "DELETE": 8,
    "UPDATE": 8,
    "UPDATE>ADD": 7,
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_row_id(row: Mapping[str, Any]) -> str:
    for key in ("sample_id", "challenge_id", "source_sample_id"):
        value = str(row.get(key) or "").strip()
        if value:
            return value
    payload = f"{row.get('prompt', '')}\0{row.get('completion', '')}"
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def action_pattern(row: Mapping[str, Any]) -> str:
    payload = json.loads(str(row.get("completion") or ""))
    actions = payload.get("actions")
    if not isinstance(actions, list) or not actions:
        raise ValueError("completion must contain a nonempty actions list")
    operations = tuple(str(action.get("operation") or "").upper() for action in actions)
    if any(operation not in OPS for operation in operations):
        raise ValueError(f"unsupported action sequence: {operations!r}")
    return ">".join(operations)


def _selection_key(
    row: Mapping[str, Any],
    domain_counts: Counter[str],
    family_counts: Counter[str],
    source_counts: Counter[str],
) -> tuple[Any, ...]:
    domain = str(row.get("data_name") or "UNSPECIFIED")
    family = str(row.get("sample_family") or "UNSPECIFIED")
    source = str(row.get("source_sample_id") or stable_row_id(row))
    return (
        source_counts[source],
        domain_counts[domain],
        family_counts[family],
        stable_row_id(row),
    )


def select_pattern_rows(
    rows: Sequence[Mapping[str, Any]],
    quotas: Mapping[str, int],
) -> dict[str, list[Mapping[str, Any]]]:
    """Select unique rows while preferring unused sources and underused strata."""
    if not quotas or any(int(value) <= 0 for value in quotas.values()):
        raise ValueError("pattern quotas must be positive")
    buckets: dict[str, list[Mapping[str, Any]]] = {pattern: [] for pattern in quotas}
    seen_ids: set[str] = set()
    for row in rows:
        row_id = stable_row_id(row)
        if row_id in seen_ids:
            raise ValueError(f"duplicate replay row id: {row_id}")
        seen_ids.add(row_id)
        pattern = action_pattern(row)
        if pattern in buckets:
            buckets[pattern].append(row)
    shortages = {
        pattern: {"required": int(quotas[pattern]), "available": len(bucket)}
        for pattern, bucket in buckets.items()
        if len(bucket) < int(quotas[pattern])
    }
    if shortages:
        raise ValueError(f"insufficient rows for pattern quotas: {shortages}")

    selected: dict[str, list[Mapping[str, Any]]] = {}
    domain_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    # Scarce buckets are resolved first, then larger buckets fill diversity gaps.
    for pattern in sorted(quotas, key=lambda name: (len(buckets[name]), name)):
        available = list(buckets[pattern])
        chosen: list[Mapping[str, Any]] = []
        for _ in range(int(quotas[pattern])):
            row = min(
                available,
                key=lambda item: _selection_key(
                    item, domain_counts, family_counts, source_counts
                ),
            )
            available.remove(row)
            chosen.append(row)
            domain = str(row.get("data_name") or "UNSPECIFIED")
            family = str(row.get("sample_family") or "UNSPECIFIED")
            source = str(row.get("source_sample_id") or stable_row_id(row))
            domain_counts[domain] += 1
            family_counts[family] += 1
            source_counts[source] += 1
        selected[pattern] = chosen
    return selected


def pair_selected_rows(
    selected: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """Pair distinct action patterns at every optimizer step."""
    remaining = {pattern: list(rows) for pattern, rows in selected.items()}
    heap = [(-len(rows), pattern) for pattern, rows in remaining.items() if rows]
    heapq.heapify(heap)
    schedule: list[dict[str, Any]] = []
    while heap:
        if len(heap) < 2:
            count, pattern = heap[0]
            raise ValueError(f"cannot form distinct-pattern pair; {-count} {pattern} rows remain")
        left_count, left_pattern = heapq.heappop(heap)
        right_count, right_pattern = heapq.heappop(heap)
        left = remaining[left_pattern].pop(0)
        right = remaining[right_pattern].pop(0)
        # Alternate pair position so a pattern is not tied to one replay slot.
        pair = [(left_pattern, left), (right_pattern, right)]
        if len(schedule) % 2:
            pair.reverse()
        schedule.append({
            "optimizer_step": len(schedule),
            "rows": [
                {
                    "row_id": stable_row_id(row),
                    "source_sample_id": str(row.get("source_sample_id") or ""),
                    "action_pattern": pattern,
                    "sample_family": str(row.get("sample_family") or "UNSPECIFIED"),
                    "domain": str(row.get("data_name") or "UNSPECIFIED"),
                    "target_operation": str(row.get("target_operation") or "UNSPECIFIED"),
                }
                for pattern, row in pair
            ],
        })
        for count, pattern in ((left_count + 1, left_pattern), (right_count + 1, right_pattern)):
            if count < 0:
                heapq.heappush(heap, (count, pattern))
    return schedule


def build_sequence_schedule(
    rows: Sequence[Mapping[str, Any]],
    *,
    steps: int,
    quotas: Mapping[str, int] = DEFAULT_PATTERN_QUOTAS,
) -> list[dict[str, Any]]:
    """Build the sealed two-row sequence schedule for a declared step count."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if sum(int(value) for value in quotas.values()) != 2 * steps:
        raise ValueError(
            f"quota total {sum(quotas.values())} does not match {2 * steps} replay slots"
        )
    schedule = pair_selected_rows(select_pattern_rows(rows, quotas))
    if len(schedule) != steps or any(len(step["rows"]) != 2 for step in schedule):
        raise RuntimeError("sequence replay schedule shape differs from declared steps")
    return schedule


def build_report(
    episodes: Sequence[Mapping[str, Any]],
    replay_rows: Sequence[Mapping[str, Any]],
    *,
    epochs: int = 2,
    episodes_per_step: int = 8,
    quotas: Mapping[str, int] = DEFAULT_PATTERN_QUOTAS,
) -> dict[str, Any]:
    if epochs <= 0 or episodes_per_step <= 0:
        raise ValueError("epochs and episodes_per_step must be positive")
    optimizer_steps = epochs * math.ceil(len(episodes) / episodes_per_step)
    expected_slots = optimizer_steps * 2
    available_patterns = Counter(action_pattern(row) for row in replay_rows)
    schedule = build_sequence_schedule(
        replay_rows, steps=optimizer_steps, quotas=quotas
    )
    scheduled = [row for step in schedule for row in step["rows"]]
    scheduled_ids = [row["row_id"] for row in scheduled]
    scheduled_patterns = Counter(row["action_pattern"] for row in scheduled)
    scheduled_families = Counter(row["sample_family"] for row in scheduled)
    scheduled_domains = Counter(row["domain"] for row in scheduled)
    operation_counts: Counter[str] = Counter()
    row_normalized_decision_mass: Counter[str] = Counter()
    for pattern, count in scheduled_patterns.items():
        operations = pattern.split(">")
        for operation in operations:
            operation_counts[operation] += count
            # The declared field objective averages decision fields within an
            # action, then actions within a row. Each replay row therefore has
            # unit decision mass independent of action count.
            row_normalized_decision_mass[operation] += count / len(operations)
    action_total = sum(operation_counts.values())
    operation_shares = {
        operation: count / action_total for operation, count in sorted(operation_counts.items())
    }
    decision_mass_total = sum(row_normalized_decision_mass.values())
    decision_mass_shares = {
        operation: mass / decision_mass_total
        for operation, mass in sorted(row_normalized_decision_mass.items())
    }
    source_counts = Counter(row["source_sample_id"] for row in scheduled)

    gates = {
        "two_rows_per_optimizer_step": len(scheduled) == expected_slots,
        "all_rows_unique": len(set(scheduled_ids)) == len(scheduled_ids),
        "exact_pattern_quotas": dict(sorted(scheduled_patterns.items()))
        == dict(sorted((key, int(value)) for key, value in quotas.items())),
        "distinct_patterns_within_each_step": all(
            step["rows"][0]["action_pattern"] != step["rows"][1]["action_pattern"]
            for step in schedule
        ),
        "all_action_pattern_repairs_retained": scheduled_families["action_pattern_repair"] == 40,
        "every_operation_at_least_ten_percent": all(
            operation_shares.get(operation, 0.0) >= 0.10 for operation in OPS
        ),
        "no_operation_above_forty_percent": max(operation_shares.values(), default=1.0) <= 0.40,
        "row_normalized_decision_mass_sums_to_replay_rows": abs(
            decision_mass_total - len(scheduled)
        ) <= 1e-9,
        "every_operation_at_least_ten_percent_decision_mass": all(
            decision_mass_shares.get(operation, 0.0) >= 0.10 for operation in OPS
        ),
        "no_operation_above_forty_percent_decision_mass": max(
            decision_mass_shares.values(), default=1.0
        ) <= 0.40,
        "selected_source_reuse_at_most_three": max(source_counts.values(), default=0) <= 3,
    }
    return {
        "schema_version": 1,
        "kind": "v6_sequence_stratified_replay_recipe_audit_v1",
        "status": (
            "RECIPE_AUDIT_PASS_PROPOSAL_ONLY_NOT_LAUNCHED"
            if all(gates.values()) else "RECIPE_AUDIT_FAIL"
        ),
        "natural_online_recipe": {
            "episodes": len(episodes),
            "epochs": epochs,
            "episodes_per_optimizer_step": episodes_per_step,
            "optimizer_steps": optimizer_steps,
            "tail_window_size": len(episodes) % episodes_per_step,
        },
        "replay_source": {
            "rows": len(replay_rows),
            "available_action_patterns": dict(sorted(available_patterns.items())),
        },
        "proposed_sequence_stratified_arm": {
            "purpose": (
                "anti-collapse regularization that removes operation/position and "
                "operation/co-occurrence shortcuts after the credit-only A/B"
            ),
            "replay_rows_per_optimizer_step": 2,
            "scheduled_rows": len(scheduled),
            "unique_scheduled_rows": len(set(scheduled_ids)),
            "pattern_quotas": dict(quotas),
            "scheduled_action_patterns": dict(sorted(scheduled_patterns.items())),
            "scheduled_operation_counts": dict(sorted(operation_counts.items())),
            "scheduled_operation_shares": operation_shares,
            "row_normalized_decision_mass": dict(sorted(row_normalized_decision_mass.items())),
            "row_normalized_decision_mass_shares": decision_mass_shares,
            "decision_mass_interpretation": (
                "Expected operation mass inside the 25% field-normalized decision "
                "auxiliary after averaging actions within each replay row; not a model result."
            ),
            "unique_source_samples": len(source_counts),
            "maximum_source_reuse": max(source_counts.values(), default=0),
            "scheduled_sample_families": dict(sorted(scheduled_families.items())),
            "scheduled_domains": dict(sorted(scheduled_domains.items())),
            "candidate_loss_mix": {
                "rl_fraction": 0.95,
                "sft_fraction": 0.05,
                "sft_base_completion_ce_fraction": 0.75,
                "sft_decision_aux_fraction": 0.25,
                "target_share_within_decision_aux": 0.60,
            },
            "schedule": schedule,
        },
        "gates": gates,
        "selection_contract": {
            "launch_order": (
                "run the sealed credit-only A/B first; this is a separate future data factor"
            ),
            "compare_against": (
                "the same selected initializer and V3 credit estimator without replay"
            ),
            "select_on": [
                "held-out answer quality and gold-clue retrieval by horizon",
                "text, visual, conflict, and retention structural holdouts",
                "operation/action-pattern diagnostics without selecting on balance alone",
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
        "status": report["status"],
        "scheduled_rows": report["proposed_sequence_stratified_arm"]["scheduled_rows"],
        "operation_shares": report["proposed_sequence_stratified_arm"][
            "scheduled_operation_shares"
        ],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
