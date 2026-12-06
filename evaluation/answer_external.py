#!/usr/bin/env python3
"""Source-linked answering for the external benchmarks.

Same protocol as answer.py with bounded prompts, used for MemLens,
LongMemEval, LongMemEval-V2, and PersonaMem: memory text is capped at 24,000
characters (4,000 per unit) and source-round evidence at
``--evidence-total-char-cap`` / ``--evidence-round-char-cap`` characters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import common
from answer import augmented_units, compact, evidence_rows
from benchmark.baselines.schema import LocalImageContent, Message, TextContent
from benchmark.baselines.vllm_qwen_backend import VLLMQwenBackend


def answer_messages(data_name: str, conversation, qa, units: list[dict],
                    image_root: Path, prompt_variant: str,
                    evidence_total_char_cap: int = 12000,
                    evidence_round_char_cap: int = 2000) -> tuple[list[Message], dict]:
    add_metadata = prompt_variant in {"metadata", "both"}
    add_evidence = prompt_variant in {"evidence", "both"}
    blocks = [TextContent("The retrieved memory contents are as follows:\n\n")]
    remaining_memory = common.MAX_MEMORY_CHARS
    rendered_memory_count = 0
    memory_text_truncated = False
    for index, unit in enumerate(units):
        content, remaining_memory, clipped = common.bounded_memory_text(
            unit.get("text", ""), remaining_memory
        )
        memory_text_truncated = memory_text_truncated or clipped
        if not content:
            break
        rendered_memory_count += 1
        metadata = unit.get("metadata") or {}
        stamp = metadata.get("timestamp") or metadata.get("date") or unit.get("timestamp") or ""
        lines = [f"[Memory {index}]", f"timestamp: {stamp}"]
        if add_metadata:
            lines.extend([
                f"event_time: {compact(metadata.get('event_time'))}",
                f"previous_state: {compact(metadata.get('previous_state'))}",
                f"source_image_ids: {compact(metadata.get('source_image_ids'))}",
            ])
        lines.append(f"memory_content: {content}")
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
    original_evidence_count = len(evidence)
    rendered_evidence = []
    evidence_chars = None if evidence_total_char_cap <= 0 else evidence_total_char_cap
    clipped_evidence_rounds = 0
    for original_index, row in sorted(
        enumerate(evidence), key=lambda item: (min(item[1]["memory_indices"]), item[0])
    ):
        if evidence_chars is not None and evidence_chars <= 0:
            break
        text = str(row["text"])
        limits = []
        if evidence_round_char_cap > 0:
            limits.append(evidence_round_char_cap)
        if evidence_chars is not None:
            limits.append(evidence_chars)
        limit = min(limits) if limits else None
        clipped = text if limit is None else text[:limit]
        clipped_evidence_rounds += int(len(clipped) < len(text))
        if evidence_chars is not None:
            evidence_chars -= len(clipped)
        rendered_evidence.append((original_index, {**row, "text": clipped}))
    evidence = [row for _, row in sorted(rendered_evidence)]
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
        "rendered_memory_count": rendered_memory_count,
        "memory_text_truncated": memory_text_truncated or rendered_memory_count < len(units),
        "evidence_round_count": len(evidence) if add_evidence else 0,
        "original_evidence_round_count": original_evidence_count if add_evidence else 0,
        "evidence_truncated": bool(add_evidence and len(evidence) < original_evidence_count),
        "evidence_text_clipped": bool(add_evidence and clipped_evidence_rounds),
        "evidence_text_clipped_round_count": clipped_evidence_rounds if add_evidence else 0,
        "evidence_omitted_round_count": (
            original_evidence_count - len(evidence) if add_evidence else 0
        ),
        "evidence_total_char_cap": evidence_total_char_cap if add_evidence else 0,
        "evidence_round_char_cap": evidence_round_char_cap if add_evidence else 0,
        "missing_evidence_ids": missing if add_evidence else [],
        "metadata_enabled": add_metadata,
        "evidence_enabled": add_evidence,
    }
    return [Message.text("system", common.SYSTEM), Message("user", blocks)], audit


def main(args: argparse.Namespace) -> None:
    import torch
    if torch.cuda.device_count() != args.tensor_parallel_size:
        raise RuntimeError(
            f"expected {args.tensor_parallel_size} visible GPUs, got {torch.cuda.device_count()}"
        )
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
            messages, audit = answer_messages(
                data_name, conversation, qa, units, image_root, args.prompt_variant,
                args.evidence_total_char_cap, args.evidence_round_char_cap,
            )
            examples.append((data_name, qa_index, qa, trace, audit, messages))

    backend = VLLMQwenBackend(
        args.model_path, max_context_tokens=args.max_context_tokens, max_images_per_prompt=20,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=0.90, seed=42, eager_load=True,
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
            "evidence_total_char_cap": audit["evidence_total_char_cap"],
            "evidence_round_char_cap": audit["evidence_round_char_cap"],
        }
        context_hash = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        input_tokens = len(raw.prompt_token_ids); output_tokens = len(completion.token_ids)
        rows.append({
            "schema_version": 1, "dataset": args.dataset, "data_name": data_name,
            "qa_index": qa_index, "qa_key": qa.qa_key,
            "method": f"ours_{args.manager_variant}_top10_{args.prompt_variant}",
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
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    os.replace(temporary, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_dataset_arguments(parser)
    parser.add_argument("--prompt-variant", choices=("metadata", "evidence", "both"), required=True)
    parser.add_argument("--bank-root", required=True, help="directory of <conversation>_memory_bank.json")
    parser.add_argument("--ranking-root", required=True, help="directory of rank.py outputs")
    parser.add_argument("--model-path", required=True, help="local Qwen3.5-9B directory")
    parser.add_argument("--manager-variant", required=True, help="label recorded in the method name")
    parser.add_argument("--model-id", default="qwen3.5-9b")
    parser.add_argument("--max-context-tokens", type=int, default=32768)
    parser.add_argument(
        "--evidence-total-char-cap", type=int, default=12000,
        help="Total source-evidence character cap; 0 disables this cap.",
    )
    parser.add_argument(
        "--evidence-round-char-cap", type=int, default=2000,
        help="Per-source-round character cap; 0 disables this cap.",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=8)
    parser.add_argument("--output", required=True)
    main(parser.parse_args())
