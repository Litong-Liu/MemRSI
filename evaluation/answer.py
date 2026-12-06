#!/usr/bin/env python3
"""Source-linked answering over ranked memory banks (Mem-Gallery, MemEyes, LoCoMo).

Each question is answered by Qwen3.5-9B from its top-10 memory units.  With
``--prompt-variant evidence`` the prompt also carries the original
conversation rounds that the retrieved records cite, deduplicated and in
chronological order.  QAs are split into ``--shard-count`` shards by a stable
hash; run one shard per GPU and merge them with merge_answers.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import common
from benchmark.baselines.schema import LocalImageContent, Message, TextContent
from benchmark.baselines.vllm_qwen_backend import VLLMQwenBackend


def ids_of(record: dict) -> list[str]:
    metadata = record.get("metadata") or {}
    explicit = metadata.get("source_dialogue_ids")
    if explicit:
        values = explicit if isinstance(explicit, list) else [explicit]
        return list(dict.fromkeys(str(value) for value in values if value))
    values = []
    for value in (record.get("merged_dialogue_ids"),
                  record.get("_merged_from_dialogue_ids"), record.get("dialogue_id")):
        values.extend(value if isinstance(value, list) else ([] if not value else [value]))
    return list(dict.fromkeys(str(value) for value in values if value))


def augmented_units(bank: dict, ranking_row: dict, data_name: str, image_root: Path) -> list[dict]:
    records = bank["records"]
    if not ranking_row.get("selected_units"):
        selected = [dict(records[int(index)]) for index in ranking_row["selected_indices"]]
        for unit in selected:
            unit["_source_dialogue_ids"] = ids_of(unit)
        if ranking_row.get("drop_images"):
            selected = [{**record, "images": [], "image": None} for record in selected]
        return selected

    units = []
    for trace in ranking_row["selected_units"]:
        members = [records[int(index)] for index in trace["indices"]]
        texts = list(dict.fromkeys(
            str(member.get("text") or "").strip()
            for member in members if str(member.get("text") or "").strip()
        ))
        image = next((common.image_of(member, data_name, image_root) for member in members
                      if common.image_of(member, data_name, image_root)), None)
        if image is None and trace.get("image_source_index") is not None:
            image = common.image_of(records[int(trace["image_source_index"])], data_name, image_root)
        metadata = dict(members[0].get("metadata") or {}) if members else {}
        source_ids = list(dict.fromkeys(value for member in members for value in ids_of(member)))
        # Preserve all requested metadata when MemEyes round joining combines records.
        metadata["source_image_ids"] = list(dict.fromkeys(
            str(value) for member in members
            for value in ((member.get("metadata") or {}).get("source_image_ids") or [])
        ))
        previous = [
            (member.get("metadata") or {}).get("previous_state")
            for member in members
            if (member.get("metadata") or {}).get("previous_state") not in (None, "", [], {})
        ]
        if previous:
            metadata["previous_state"] = previous[0] if len(previous) == 1 else previous
        events = [
            (member.get("metadata") or {}).get("event_time")
            for member in members
            if (member.get("metadata") or {}).get("event_time") not in (None, "", [], {})
        ]
        if events:
            metadata["event_time"] = events[0] if len(events) == 1 else events
        units.append({
            "text": "\n".join(texts),
            "images": [] if image is None else [image],
            "image": image,
            "metadata": metadata,
            "_source_dialogue_ids": source_ids,
        })
    return units


def compact(value) -> str:
    if value in (None, "", [], {}):
        return "none"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def evidence_rows(conversation, units: list[dict]) -> tuple[list[dict], list[str]]:
    refs: dict[str, list[int]] = {}
    for index, unit in enumerate(units):
        for dialogue_id in unit.get("_source_dialogue_ids") or []:
            refs.setdefault(str(dialogue_id), []).append(index)
    rows, seen = [], set()
    for observation in conversation.observations:
        dialogue_id = str(observation.get("dialogue_id") or "")
        if dialogue_id not in refs or dialogue_id in seen:
            continue
        seen.add(dialogue_id)
        rows.append({
            "dialogue_id": dialogue_id,
            "timestamp": str(observation.get("timestamp") or ""),
            "text": str(observation.get("text") or ""),
            "memory_indices": refs[dialogue_id],
        })
    missing = sorted(set(refs) - seen)
    return rows, missing


def answer_messages(data_name: str, conversation, qa, units: list[dict],
                    image_root: Path, prompt_variant: str) -> tuple[list[Message], dict]:
    add_metadata = prompt_variant in {"metadata", "both"}
    add_evidence = prompt_variant in {"evidence", "both"}
    blocks = [TextContent("The retrieved memory contents are as follows:\n\n")]
    for index, unit in enumerate(units):
        metadata = unit.get("metadata") or {}
        stamp = metadata.get("timestamp") or metadata.get("date") or unit.get("timestamp") or ""
        lines = [f"[Memory {index}]", f"timestamp: {stamp}"]
        if add_metadata:
            lines.extend([
                f"event_time: {compact(metadata.get('event_time'))}",
                f"previous_state: {compact(metadata.get('previous_state'))}",
                f"source_image_ids: {compact(metadata.get('source_image_ids'))}",
            ])
        lines.append(f"memory_content: {unit.get('text', '')}")
        text = "\n".join(lines)
        image = common.image_of(unit, data_name, image_root)
        if image:
            blocks.append(TextContent(
                f"{text}\nimage:\nimage_id: {image.get('img_id', '')}\nimage_content:\n"
            ))
            blocks.append(LocalImageContent(image["path"]))
        else:
            blocks.append(TextContent(text))

    evidence, missing = evidence_rows(conversation, units)
    if add_evidence:
        blocks.append(TextContent(
            "\nOriginal source-round evidence for the retrieved memories follows. "
            "These are deduplicated original conversation rounds, ordered chronologically. "
            "Use them to verify the memory summaries; if a summary conflicts with its source "
            "round, prefer the original evidence.\n"
        ))
        for row in evidence:
            related = ",".join(str(index) for index in row["memory_indices"])
            blocks.append(TextContent(
                f"[Evidence Round {row['dialogue_id']}] related_memories: [{related}]\n"
                f"timestamp: {row['timestamp']}\n{row['text']}"
            ))

    constraint = common.FORMATS.get(str(qa.category).upper(), "")
    guidance = ""
    if add_metadata:
        guidance += (
            "Use event_time and previous_state for temporal/state reasoning, and use "
            "source_image_ids to associate memory claims with their source images.\n"
        )
    if add_evidence:
        guidance += (
            "The original source-round evidence is supporting context for the retrieved "
            "memories and should be used when it provides more precise wording or facts.\n"
        )
    blocks.append(TextContent(
        "Your task is to answer the question about the conversation between "
        f"{conversation.speaker_a} and {conversation.speaker_b} in a concise manner with the help of memory content.\n"
        f"{guidance}"
        "Please only provide the content of the answer, without including introductory phrases like 'answer:'.\n"
        "For questions that require answering a date or time, strictly follow the format and provide a specific date or time whenever possible.\n"
        "Generate answers primarily concise, yet complete enough to accurately answer the questions.\n\n"
        f"The current question is as follows:\n{qa.question}\n\n{constraint}"
    ))
    question_image = common.local_image(dict(qa.question_image) if qa.question_image else None,
                                        data_name, image_root)
    if question_image:
        blocks.extend([TextContent("Here is the attached image of the question:\n"),
                       LocalImageContent(question_image["path"])])
    audit = {
        "selected_memory_count": len(units),
        "evidence_round_count": len(evidence) if add_evidence else 0,
        "missing_evidence_ids": missing if add_evidence else [],
        "metadata_enabled": add_metadata,
        "evidence_enabled": add_evidence,
    }
    return [Message.text("system", common.SYSTEM), Message("user", blocks)], audit


def main(args: argparse.Namespace) -> None:
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected one visible GPU, got {torch.cuda.device_count()}")
    image_root = Path(args.image_root)
    loaded = common.load_split(args)
    conversations = {item.data_name: item for item in loaded.conversations}
    examples = []
    for bank_path in sorted(Path(args.bank_root).glob("*.json")):
        bank = json.loads(bank_path.read_text())
        data_name = common.bank_data_name(bank, bank_path)
        if data_name not in conversations:
            continue
        conversation = conversations[data_name]
        ranking = json.loads((Path(args.ranking_root) / f"{data_name}.json").read_text())
        snapshot_id = bank.get("snapshot_id") or bank.get("state_hash")
        if ranking.get("status") != "PASS" or ranking.get("snapshot_id") != snapshot_id:
            raise RuntimeError(f"ranking identity mismatch: {data_name}")
        by_index = {int(row["qa_index"]): row for row in ranking["rows"]}
        for qa in conversation.qas:
            qa_index = int(qa.qa_index)
            key = f"{data_name}:{qa_index}"
            bucket = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % args.shard_count
            if bucket != args.shard_index:
                continue
            trace = by_index[qa_index]
            units = augmented_units(bank, trace, data_name, image_root)
            if args.drop_memory_images:
                # Keep record text, captions embedded in record text, source-round
                # evidence, and question images fixed.  This removes only the
                # retrieved memory's source-pixel attachments.
                units = [{**unit, "images": [], "image": None} for unit in units]
            messages, audit = answer_messages(data_name, conversation, qa, units, image_root,
                                              args.prompt_variant)
            audit["memory_images_enabled"] = not args.drop_memory_images
            examples.append((data_name, qa_index, qa, trace, audit, messages))

    backend = VLLMQwenBackend(
        args.model_path, max_context_tokens=32768, max_images_per_prompt=20,
        tensor_parallel_size=1, gpu_memory_utilization=0.90, seed=42, eager_load=True,
    )
    outputs = common.generate(backend, [item[-1] for item in examples])
    rows = []
    for example, result in zip(examples, outputs):
        data_name, qa_index, qa, trace, audit, _messages = example
        text, raw, attempts, elapsed = result
        completion = raw.outputs[0]
        identity = {
            "dataset": args.dataset, "manager_variant": args.manager_variant,
            "prompt_variant": args.prompt_variant, "data_name": data_name,
            "qa_index": qa_index, "selected_indices": trace["selected_indices"],
            "evidence_round_count": audit["evidence_round_count"],
            "memory_images_enabled": audit["memory_images_enabled"],
        }
        context_hash = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        input_tokens = len(raw.prompt_token_ids)
        output_tokens = len(completion.token_ids)
        rows.append({
            "schema_version": 1, "dataset": args.dataset, "data_name": data_name,
            "qa_index": qa_index, "qa_key": qa.qa_key,
            "method": (
                f"ours_{args.manager_variant}_top10_{args.prompt_variant}_"
                f"{'multimodal' if audit['memory_images_enabled'] else 'text_only'}"
            ),
            "model_id": args.model_id, "status": "ok", "question": qa.question,
            "gold_answer": qa.answer, "category": qa.category, "system_answer": text,
            "context_hash": context_hash, "augmentation": audit,
            "generation": {
                "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                          "total_tokens": input_tokens + output_tokens},
                "stop_reason": str(completion.finish_reason or ""),
                "resolved_model_id": args.model_id, "latency": float(elapsed),
                "attempts": int(attempts),
            },
        })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    os.replace(temporary, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_dataset_arguments(parser, choices=("memgallery", "memeye", "locomo"))
    parser.add_argument("--prompt-variant", choices=("metadata", "evidence", "both"), required=True)
    parser.add_argument("--bank-root", required=True, help="directory of <conversation>_memory_bank.json")
    parser.add_argument("--ranking-root", required=True, help="directory of rank.py outputs")
    parser.add_argument("--model-path", required=True, help="local Qwen3.5-9B directory")
    parser.add_argument("--model-id", default="qwen3.5-9b")
    parser.add_argument("--manager-variant", required=True, help="label recorded in the method name")
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=8)
    parser.add_argument("--output", required=True)
    parser.add_argument("--drop-memory-images", action="store_true")
    main(parser.parse_args())
