#!/usr/bin/env python3
"""Run one auditable Qwen BF16 frontier-proposal session."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


MODEL_CONTEXT_TOKENS = 262_144
MIN_FREE_VRAM_BYTES = 120 * 1024**3
REQUIRED_KEYS = {
    "title",
    "hypothesis",
    "measured_bottleneck",
    "algorithm",
    "temporal_granularity",
    "credit_assignment",
    "correctness_invariants",
    "implementation_plan",
    "cli_contract",
    "prelaunch_tests",
    "runtime_activation_gate",
    "logging_contract",
    "extra_cost",
    "ten_step_success_criteria",
    "risks_and_guards",
    "next_round_if_retained",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def visible_text(value: str) -> str:
    if "</think>" in value:
        return value.rsplit("</think>", 1)[1].strip()
    if "<think>" in value:
        return ""
    return value.strip()


def parse_json_object(value: str) -> dict[str, Any]:
    stripped = value.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    parsed = json.loads(stripped)
    if not isinstance(parsed, dict):
        raise ValueError("proposal is not one JSON object")
    missing = sorted(REQUIRED_KEYS - set(parsed))
    extra = sorted(set(parsed) - REQUIRED_KEYS)
    if missing or extra:
        raise ValueError(f"schema mismatch: missing={missing}, extra={extra}")
    return parsed


def parse_evidence(spec: str, code_root: Path) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"evidence must be LABEL=PATH: {spec}")
    label, raw_path = spec.split("=", 1)
    if not label.strip():
        raise ValueError(f"empty evidence label: {spec}")
    path = Path(raw_path)
    if not path.is_absolute():
        path = code_root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"missing evidence {label}: {path}")
    return label.strip(), path


def assemble_prompt(
    prompt_path: Path, evidence: list[tuple[str, Path]]
) -> tuple[str, list[dict[str, Any]]]:
    sections = [prompt_path.read_text(encoding="utf-8")]
    manifest: list[dict[str, Any]] = []
    for label, path in evidence:
        raw = path.read_bytes()
        manifest.append(
            {
                "label": label,
                "path": str(path),
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
            }
        )
        sections.extend(
            [
                f"\n\n### BEGIN {label}\n",
                raw.decode("utf-8"),
                f"\n### END {label}\n",
            ]
        )
    return "".join(sections), manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--evidence", action="append", default=[])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()

    code_root = args.code_root.resolve()
    prompt_path = args.prompt
    if not prompt_path.is_absolute():
        prompt_path = code_root / prompt_path
    prompt_path = prompt_path.resolve()
    if not prompt_path.is_file():
        raise FileNotFoundError(prompt_path)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise RuntimeError(f"refusing to overwrite proposal output: {output_dir}")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected exactly one visible GPU, got {torch.cuda.device_count()}")
    free, _ = torch.cuda.mem_get_info(0)
    if free < MIN_FREE_VRAM_BYTES:
        raise RuntimeError(f"proposal GPU has insufficient free VRAM: {free}")

    evidence = [parse_evidence(spec, code_root) for spec in args.evidence]
    prompt, evidence_manifest = assemble_prompt(prompt_path, evidence)
    model = args.model.resolve()
    tokenizer = AutoTokenizer.from_pretrained(
        str(model), trust_remote_code=True, local_files_only=True
    )
    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=not args.disable_thinking,
    )
    prompt_tokens = len(tokenizer.encode(rendered, add_special_tokens=False))
    if prompt_tokens >= MODEL_CONTEXT_TOKENS:
        raise RuntimeError(f"assembled proposer prompt is too long: {prompt_tokens}")

    output_dir.mkdir(parents=True)
    (output_dir / "assembled_prompt.txt").write_text(prompt, encoding="utf-8")
    (output_dir / "evidence_manifest.json").write_text(
        json.dumps(evidence_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    started = time.perf_counter()
    engine = LLM(
        model=str(model),
        tokenizer=str(model),
        dtype="bfloat16",
        max_model_len=MODEL_CONTEXT_TOKENS,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=True,
        trust_remote_code=True,
        seed=42,
    )

    attempts: list[dict[str, Any]] = []
    proposal: dict[str, Any] | None = None
    for attempt_index in range(3):
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=not args.disable_thinking,
        )
        input_ids = tokenizer.encode(rendered, add_special_tokens=False)
        remaining = MODEL_CONTEXT_TOKENS - len(input_ids)
        if remaining <= 0:
            raise RuntimeError("proposal repair history exhausted model context")
        response = engine.generate(
            [rendered],
            SamplingParams(
                temperature=0.0,
                top_p=1.0,
                max_tokens=remaining,
                seed=42 + attempt_index,
            ),
            use_tqdm=False,
        )[0]
        sample = response.outputs[0]
        public = visible_text(sample.text)
        attempt: dict[str, Any] = {
            "index": attempt_index,
            "finish_reason": sample.finish_reason,
            "prompt_tokens": len(response.prompt_token_ids),
            "output_tokens_including_reasoning": len(sample.token_ids),
            "raw_text_sha256": sha256_bytes(sample.text.encode()),
            "visible_text_sha256": sha256_bytes(public.encode()),
        }
        (output_dir / f"response_attempt_{attempt_index}.txt").write_text(
            sample.text, encoding="utf-8"
        )
        try:
            proposal = parse_json_object(public)
            attempt["validation"] = "valid"
            attempts.append(attempt)
            break
        except (ValueError, json.JSONDecodeError) as exc:
            attempt["validation"] = "invalid"
            attempt["validation_error"] = str(exc)
            attempts.append(attempt)
            messages.extend(
                [
                    {"role": "assistant", "content": public},
                    {
                        "role": "user",
                        "content": (
                            "The sole proposal failed mechanical validation: "
                            f"{exc}. Repair only this same causal proposal into the required "
                            "single JSON object; do not introduce an alternative."
                        ),
                    },
                ]
            )
    if proposal is None:
        raise RuntimeError("Qwen did not emit one valid proposal in three attempts")

    proposal_bytes = (json.dumps(proposal, indent=2, ensure_ascii=False) + "\n").encode()
    (output_dir / "proposal.json").write_bytes(proposal_bytes)
    receipt = {
        "schema_version": "learning-harness-qwen-proposal-receipt-v1",
        "status": "ONE_VALID_PROPOSAL",
        "round": args.round,
        "model": str(model),
        "precision": "bfloat16",
        "thinking": not args.disable_thinking,
        "temperature": 0.0,
        "top_p": 1.0,
        "base_seed": 42,
        "context_tokens": MODEL_CONTEXT_TOKENS,
        "proposal_output_cap": "context_remainder_only",
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=code_root, text=True
        ).strip(),
        "prompt_sha256": sha256_file(prompt_path),
        "assembled_prompt_sha256": sha256_bytes(prompt.encode()),
        "proposal_sha256": sha256_bytes(proposal_bytes),
        "evidence": evidence_manifest,
        "attempts": attempts,
        "started_utc": started_utc,
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "candidate_count": 1,
        "portfolio_search": False,
        "hidden_reasoning_persisted_in_proposal": False,
    }
    (output_dir / "proposal_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"proposal": str(output_dir / "proposal.json"), "receipt": receipt},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
