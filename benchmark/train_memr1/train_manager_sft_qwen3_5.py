#!/usr/bin/env python3
"""
Caption-only LoRA SFT for the Qwen3.5-9B memory manager (new stack).

Adapted from train_manager_sft_qwen2vl.py with the image path removed entirely:
the Gemini train6 caption-only rows are raw text (prompt -> completion), so no
processor, placeholders, or pixel tensors are involved. Differences:
  * model = Qwen3_5ForConditionalGeneration (transformers>=5.x, qwen_sft env);
  * tokenizer = AutoTokenizer from the model path; sample token lengths are
    re-verified against THIS tokenizer (raise, never truncate) — the dataset's
    manifest was length-checked with the Qwen2-VL tokenizer, and Qwen3.5's
    larger vocab can only shrink counts, but we verify instead of assuming;
  * default LoRA targets include the hybrid linear-attention projections
    (in_proj_qkv, in_proj_z, out_proj) alongside q/k/v/o and the MLP;
  * manifest gate: input_mode must be text_only; a tokenizer-name mismatch is a
    WARNING (see above), not an error.
Output: a PEFT adapter directory consumable by train_manager_grpo_episodes.py
--init_adapter_path / --ref_adapter_path and by MEMORY_R1_MANAGER_ADAPTER.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    Qwen3_5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)

SFT_MANIFEST = "_sft_manifest.json"
DEFAULT_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
]


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class Qwen35SFTDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, Any]], tokenizer,
                 max_total_length: int) -> None:
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_total_length = max_total_length
        self.eos_id = tokenizer.eos_token_id
        if self.eos_id is None:
            raise ValueError("tokenizer has no EOS token")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row = self.rows[index]
        prompt_ids = self.tokenizer(
            row["prompt"], add_special_tokens=False, truncation=False,
            return_tensors="pt")["input_ids"][0]
        completion_ids = self.tokenizer(
            row["completion"], add_special_tokens=False, truncation=False,
            return_tensors="pt")["input_ids"][0]
        completion_ids = torch.cat(
            (completion_ids, torch.tensor([self.eos_id], dtype=torch.long)))
        total = int(prompt_ids.numel() + completion_ids.numel())
        if total > self.max_total_length:
            raise ValueError(
                f"SFT sample {index} has {total} tokens (prompt={prompt_ids.numel()}, "
                f"completion={completion_ids.numel()}) > --max-total-length="
                f"{self.max_total_length}; targets are never silently truncated")
        return {
            "input_ids": torch.cat((prompt_ids, completion_ids)),
            "attention_mask": torch.ones(total, dtype=torch.long),
            "labels": torch.cat(
                (torch.full_like(prompt_ids, -100), completion_ids)),
            "prompt_length": torch.tensor(prompt_ids.numel(), dtype=torch.long),
            "completion_length": torch.tensor(completion_ids.numel(), dtype=torch.long),
        }


@dataclass
class PadCollator:
    pad_token_id: int

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_length = max(int(f["input_ids"].numel()) for f in features)
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in features:
            pad = max_length - int(f["input_ids"].numel())
            out["input_ids"].append(torch.cat(
                (f["input_ids"], torch.full((pad,), self.pad_token_id, dtype=torch.long))))
            out["attention_mask"].append(torch.cat(
                (f["attention_mask"], torch.zeros(pad, dtype=torch.long))))
            out["labels"].append(torch.cat(
                (f["labels"], torch.full((pad,), -100, dtype=torch.long))))
        return {k: torch.stack(v) for k, v in out.items()}


def _preflight(dataset: Qwen35SFTDataset, name: str) -> None:
    prompt_lengths, completion_lengths = [], []
    for i in range(len(dataset)):
        item = dataset[i]          # raises on overflow — that IS the check
        prompt_lengths.append(int(item["prompt_length"]))
        completion_lengths.append(int(item["completion_length"]))
    def pct(vals, f):
        s = sorted(vals)
        return s[min(len(s) - 1, int(f * len(s)))]
    print(f"[qwen35-sft] {name}: n={len(dataset)} "
          f"prompt p50/p95/max={pct(prompt_lengths,.5)}/{pct(prompt_lengths,.95)}/{max(prompt_lengths)} "
          f"completion p50/p95/max={pct(completion_lengths,.5)}/{pct(completion_lengths,.95)}/{max(completion_lengths)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", default=None)
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-total-length", type=int, default=32768)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-targets", default=",".join(DEFAULT_LORA_TARGETS))
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)

    manifest_path = os.path.join(os.path.dirname(args.train_file), SFT_MANIFEST)
    if not os.path.isfile(manifest_path):
        raise SystemExit(f"missing SFT manifest: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("input_mode") != "text_only":
        raise SystemExit(
            f"dataset input_mode={manifest.get('input_mode')!r}; this trainer is "
            "caption-only (text_only)")
    if manifest.get("tokenizer") and manifest["tokenizer"] not in args.model_name_or_path:
        print(f"[qwen35-sft] WARNING: dataset was length-checked with tokenizer "
              f"{manifest['tokenizer']!r}; lengths are re-verified with the "
              f"{args.model_name_or_path!r} tokenizer below (raise on overflow).")

    train_rows = read_jsonl(args.train_file)
    val_rows = read_jsonl(args.val_file) if args.val_file and os.path.isfile(args.val_file) else []
    if args.max_train_samples is not None:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_eval_samples is not None:
        val_rows = val_rows[: args.max_eval_samples]
    if not train_rows:
        raise SystemExit("training split is empty")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = Qwen35SFTDataset(train_rows, tokenizer, args.max_total_length)
    eval_dataset = Qwen35SFTDataset(val_rows, tokenizer, args.max_total_length) if val_rows else None
    _preflight(train_dataset, "train")
    if eval_dataset is not None:
        _preflight(eval_dataset, "val")
    if args.preflight_only:
        print("[qwen35-sft] preflight passed; model was not loaded")
        return

    dtype = torch.bfloat16 if args.bf16 else torch.float32
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_name_or_path, dtype=dtype, trust_remote_code=True,
        low_cpu_mem_usage=True)
    model.config.use_cache = False

    from peft import LoraConfig, TaskType, get_peft_model
    lora_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=[v.strip() for v in args.lora_targets.split(",") if v.strip()],
        task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if args.gradient_checkpointing:
        model.enable_input_require_grads()
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
        visual = getattr(getattr(base_model, "model", base_model), "visual", None)
        if visual is not None and hasattr(visual, "gradient_checkpointing"):
            visual.gradient_checkpointing = False
            print("[qwen35-sft] disabled checkpointing on frozen vision tower")

    # transformers 5.x slimmed TrainingArguments (e.g. save_safetensors is gone —
    # safetensors is always used). Filter kwargs against the installed signature
    # so this trainer survives minor API drift; log anything dropped.
    import inspect
    ta_kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.eval_steps,
        bf16=args.bf16,
        gradient_checkpointing=False,
        label_names=["labels"],
        remove_unused_columns=False,
        report_to=[],
        save_safetensors=True,
        ddp_find_unused_parameters=False,
        dataloader_num_workers=0,
    )
    supported = set(inspect.signature(TrainingArguments.__init__).parameters)
    dropped = sorted(k for k in ta_kwargs if k not in supported)
    if dropped:
        print(f"[qwen35-sft] dropping TrainingArguments kwargs unsupported by this "
              f"transformers version: {dropped}")
    training_args = TrainingArguments(**{k: v for k, v in ta_kwargs.items() if k in supported})
    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_dataset, eval_dataset=eval_dataset,
        data_collator=PadCollator(tokenizer.pad_token_id))
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"[qwen35-sft] saved manager adapter -> {args.output_dir}")


if __name__ == "__main__":
    main()
