#!/usr/bin/env python3
"""Add the rounded judge accuracy to a judge summary and print the headline metrics.

The paper reports the mean judge score and the rounded accuracy, i.e. the
fraction of answers scored 0.5 or higher; token F1 and exact match are
secondary.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

HEADLINE = ("count", "judge_mean", "judge_rounded_ge_0_5", "token_f1", "exact_match", "choice_letter_accuracy")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, required=True, help="judge_bedrock summary with judge scores")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.summary.read_text())
    for section in ("overall", "by_category"):
        for row in payload.get(section, []):
            dist = row.get("judge_distribution") or {}
            total = sum(int(value) for value in dist.values())
            if total:
                row["judge_rounded_ge_0_5"] = sum(int(dist.get(key, 0)) for key in ("0.5", "0.75", "1")) / total
    payload["reporting"] = {"judge_mean": "direct arithmetic mean",
                            "judge_rounded_ge_0_5": "fraction with score >= 0.5"}
    temporary = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    for row in payload.get("overall", []):
        print(json.dumps({"dataset": row["dataset"], "method": row["method"],
                          **{key: row[key] for key in HEADLINE if key in row}}))


if __name__ == "__main__":
    main()
