#!/usr/bin/env python3
"""Plain top-10 answering over ranked memory banks, without source-round evidence.

The same Qwen3.5-9B answer protocol as answer.py, but each prompt holds only
the retrieved memory text (capped at 24,000 characters, 4,000 per unit) and
images.  The paper's baseline rows were answered this way.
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


def selected_units(bank: dict, ranking_row: dict, data_name: str, image_root: Path) -> list[dict]:
    records = bank["records"]
    if ranking_row.get("selected_units"):
        units = []
        for trace in ranking_row["selected_units"]:
            members = [records[int(index)] for index in trace["indices"]]
            texts = list(dict.fromkeys(str(member.get("text") or "").strip()
                                       for member in members if str(member.get("text") or "").strip()))
            image = next((common.image_of(member, data_name, image_root) for member in members
                          if common.image_of(member, data_name, image_root)), None)
            if image is None and trace.get("image_source_index") is not None:
                image = common.image_of(records[int(trace["image_source_index"])], data_name, image_root)
            metadata = dict(members[0].get("metadata") or {}) if members else {}
            units.append({"text": "\n".join(texts), "images": [] if image is None else [image],
                          "metadata": metadata})
        return units
    selected = [records[int(index)] for index in ranking_row["selected_indices"]]
    if ranking_row.get("drop_images"):
        selected = [{**record, "images": [], "image": None} for record in selected]
    return selected


def answer_messages(data_name: str, conversation, qa, units: list[dict], image_root: Path) -> list[Message]:
    blocks = [TextContent("The retrieved memory contents are as follows:\n\n")]
    remaining = common.MAX_MEMORY_CHARS
    for index, unit in enumerate(units):
        content, remaining, _ = common.bounded_memory_text(unit.get("text", ""), remaining)
        if not content:
            break
        metadata = unit.get("metadata") or {}
        stamp = metadata.get("timestamp") or metadata.get("date") or unit.get("timestamp") or ""
        text = f"[Memory {index}] timestamp: {stamp}\n{content}"
        image = common.image_of(unit, data_name, image_root)
        if image:
            blocks.append(TextContent(
                f"{text}\nimage:\nimage_id: {image.get('img_id', '')}\nimage_content:\n"
            ))
            blocks.append(LocalImageContent(image["path"]))
        else:
            blocks.append(TextContent(text))
    constraint = common.FORMATS.get(str(qa.category).upper(), "")
    blocks.append(TextContent(
        "Your task is to answer the question about the conversation between "
        f"{conversation.speaker_a} and {conversation.speaker_b} in a concise manner with the help of memory content.\n"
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
    return [Message.text("system", common.SYSTEM), Message("user", blocks)]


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
            units = selected_units(bank, trace, data_name, image_root)
            examples.append((data_name, qa_index, qa, trace, units,
                             answer_messages(data_name, conversation, qa, units, image_root)))
    backend = VLLMQwenBackend(
        args.model_path,
        max_context_tokens=32768,
        max_images_per_prompt=20,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.90,
        seed=42,
        eager_load=True,
    )
    outputs = common.generate(backend, [item[-1] for item in examples])
    rows = []
    for example, result in zip(examples, outputs):
        data_name, qa_index, qa, trace, _, _ = example
        text, raw, attempts, elapsed = result
        completion = raw.outputs[0]
        identity = {
            "dataset": args.dataset,
            "manager_variant": args.manager_variant,
            "method_name": args.method_name,
            "manager_setting": args.manager_setting,
            "retriever": "method_native_light_adaptation" if args.method_name else "gme",
            "retrieval_mode": trace.get(
                "retrieval_mode",
                "rounding_candidate30_top10_image_join" if args.dataset == "memeye" else "cosine_top10",
            ),
            "data_name": data_name,
            "qa_index": qa_index,
            "selected_indices": trace["selected_indices"],
        }
        context_hash = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        input_tokens = len(raw.prompt_token_ids)
        output_tokens = len(completion.token_ids)
        method = args.method_name or (
            f"ours_{args.manager_variant}_gme_top10"
            if args.manager_variant in {"base", "sft", "rl"}
            else f"repo_memory_{args.manager_variant}_gme_top10"
        )
        rows.append({
            "schema_version": 1,
            "dataset": args.dataset,
            "data_name": data_name,
            "qa_index": qa_index,
            "qa_key": qa.qa_key,
            "method": method,
            "model_id": "qwen3.5-9b",
            "status": "ok",
            "question": qa.question,
            "gold_answer": qa.answer,
            "category": qa.category,
            "system_answer": text,
            "context_hash": context_hash,
            "generation": {
                "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                          "total_tokens": input_tokens + output_tokens},
                "stop_reason": str(completion.finish_reason or ""),
                "resolved_model_id": "qwen3.5-9b",
                "latency": float(elapsed),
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
    common.add_dataset_arguments(parser)
    parser.add_argument("--bank-root", required=True, help="directory of <conversation>_memory_bank.json")
    parser.add_argument("--ranking-root", required=True, help="directory of rank.py outputs")
    parser.add_argument("--model-path", required=True, help="local Qwen3.5-9B directory")
    parser.add_argument("--manager-variant", required=True, help="label recorded in the method name")
    parser.add_argument("--manager-setting", default="max_no_think")
    parser.add_argument("--method-name")
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output", required=True)
    main(parser.parse_args())
