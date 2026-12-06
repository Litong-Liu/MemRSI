#!/usr/bin/env python3
"""Merge answer shards into one predictions file that covers every test QA exactly once."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import common


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_dataset_arguments(parser)
    parser.add_argument("--shard-dir", type=Path, required=True, help="directory of shard-*.jsonl")
    parser.add_argument("--expected-shards", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    shards = sorted(args.shard_dir.glob("shard-*.jsonl"))
    if len(shards) != args.expected_shards:
        raise RuntimeError(f"expected {args.expected_shards} shards, found {len(shards)}")
    expected = {qa.qa_key for qa in common.load_split(args).qas}
    rows = [json.loads(line) for path in shards for line in path.read_text().splitlines() if line.strip()]
    keys = [row["qa_key"] for row in rows]
    if len(rows) != len(expected) or set(keys) != expected or len(keys) != len(set(keys)):
        raise RuntimeError(
            f"coverage mismatch: rows={len(rows)} expected={len(expected)} unique={len(set(keys))}"
        )
    failed = [row["qa_key"] for row in rows if row.get("status") != "ok"]
    if failed:
        raise RuntimeError(f"non-success rows: {failed[:10]}")
    rows.sort(key=lambda row: (row["data_name"], int(row["qa_index"])))
    content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(content)
    os.replace(temporary, args.output)
    print(json.dumps({
        "dataset": args.dataset,
        "rows": len(rows),
        "sha256": hashlib.sha256(content.encode()).hexdigest(),
        "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
