#!/usr/bin/env python3
"""Rank frozen memory banks with the fixed GME retriever.

Every record is embedded from its text and first image; each question (and its
image, if any) is scored by cosine similarity.  MemEyes keeps the top-30
candidates and groups them into the top-10 source rounds; every other dataset
keeps the cosine top-10.  Run with exactly one visible GPU and the GME
transformers overlay on PYTHONPATH (see docs/EVALUATION.md).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import common
from memengine.function.MultiModalEncoder import GMEEncoder


def normalized(value) -> np.ndarray:
    row = np.asarray(value, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(row)
    if not np.isfinite(row).all() or not norm > 0:
        raise RuntimeError("invalid embedding")
    return row / norm


def dialogue_ids(record: dict) -> list[str]:
    values = []
    for key in ("dialogue_id", "merged_dialogue_ids", "_merged_from_dialogue_ids"):
        value = record.get(key)
        values.extend(value if isinstance(value, list) else ([] if not value else [value]))
    return list(dict.fromkeys(str(value) for value in values if value))


def rounded_units(records: list[dict], order: list[int], top_k: int) -> list[dict]:
    image_by_round: dict[str, int] = {}
    for index, record in enumerate(records):
        if record.get("images") or record.get("image"):
            for dialogue_id in dialogue_ids(record):
                image_by_round.setdefault(dialogue_id, index)
    grouped: dict[str, list[int]] = {}
    for index in order:
        ids = dialogue_ids(records[index])
        key = ids[0] if ids else f"__record_{index}"
        grouped.setdefault(key, []).append(index)
    units = []
    for key, indices in list(grouped.items())[:top_k]:
        image_index = next(
            (index for index in indices if records[index].get("images") or records[index].get("image")),
            image_by_round.get(key),
        )
        units.append({"round_id": key, "indices": indices, "image_source_index": image_index})
    return units


def rank_bank(encoder, report: dict, args: argparse.Namespace, bank_path: Path, bank: dict) -> dict:
    records = bank["records"]
    data_name = common.bank_data_name(bank, bank_path)
    snapshot_id = bank.get("snapshot_id") or bank.get("state_hash")
    loaded = common.load_split(args, conversation_names=[data_name])
    conversation = next(item for item in loaded.conversations if item.data_name == data_name)
    image_root = Path(args.image_root)
    vectors = None
    if records:
        vectors = np.stack([
            normalized(encoder({"text": str(record.get("text") or ""),
                                "image": common.image_of(record, data_name, image_root)}))
            for record in records
        ])
    rows = []
    for qa in conversation.qas:
        query_image = common.local_image(dict(qa.question_image) if qa.question_image else None,
                                         data_name, image_root)
        if vectors is None:
            scores = np.asarray([], dtype=np.float32)
            order = []
        else:
            query = normalized(encoder({"text": str(qa.question), "image": query_image}))
            scores = vectors @ query
            candidate_k = min(args.candidate_top_k if args.dataset == "memeye" else args.top_k,
                              len(records))
            order = sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))[:candidate_k]
        row = {"qa_index": int(qa.qa_index), "candidate_indices": order,
               "candidate_scores": [float(scores[index]) for index in order]}
        if args.dataset == "memeye":
            row["selected_units"] = rounded_units(records, order, args.top_k)
            row["selected_indices"] = [index for unit in row["selected_units"] for index in unit["indices"]]
        else:
            row["selected_indices"] = order[:args.top_k]
        rows.append(row)
    return {
        "schema_version": 1,
        "status": "PASS",
        "dataset": args.dataset,
        "data_name": data_name,
        "bank": str(bank_path.resolve()),
        "snapshot_id": snapshot_id,
        "retriever": "gme",
        "retriever_model": str(Path(args.model_path).resolve()),
        "retrieval_mode": "rounding_candidate30_top10_image_join" if args.dataset == "memeye" else "cosine_top10",
        "top_k": args.top_k,
        "candidate_top_k": args.candidate_top_k if args.dataset == "memeye" else args.top_k,
        "record_count": len(records),
        "qa_count": len(rows),
        "checkpoint_load_report": report,
        "rows": rows,
    }


def main(args: argparse.Namespace) -> None:
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected one visible GPU, got {torch.cuda.device_count()}")
    encoder = GMEEncoder(SimpleNamespace(path=args.model_path))
    report = getattr(encoder, "checkpoint_load_report", {})
    if report.get("integrity_ok") is not True:
        raise RuntimeError(f"retriever checkpoint did not load exactly: {report}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for bank_path in map(Path, args.bank):
        bank = json.loads(bank_path.read_text())
        output = output_dir / f"{common.bank_data_name(bank, bank_path)}.json"
        if output.is_file() and json.loads(output.read_text()).get("status") == "PASS":
            continue
        payload = rank_bank(encoder, report, args, bank_path, bank)
        temporary = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        os.replace(temporary, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_dataset_arguments(parser)
    parser.add_argument("--bank", action="append", required=True,
                        help="<conversation>_memory_bank.json; repeat to rank several banks with one encoder load")
    parser.add_argument("--model-path", required=True, help="local gme-Qwen2-VL-2B-Instruct directory")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-top-k", type=int, default=30)
    parser.add_argument("--output-dir", required=True, help="one <conversation>.json ranking per bank")
    main(parser.parse_args())
