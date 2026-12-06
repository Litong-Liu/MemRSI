"""Shared pieces of the evaluation scripts: dataset loading, image lookup, and the frozen answer protocol."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmark")]

from benchmark.baselines.datasets import load_dataset  # noqa: E402

SYSTEM = (ROOT / "benchmark/prompt/sys_prompt.txt").read_text().strip()
FORMATS = {
    name: (ROOT / f"benchmark/prompt/{name.lower()}_prompt.txt").read_text().strip()
    for name in ("AR", "CD", "VS")
}

# The answer protocol uses a 32K total sequence and reserves 4K tokens for
# generation.  Where a script applies these budgets, the highest-ranked
# memories are kept and only their tail text is trimmed.
MAX_MEMORY_CHARS = 24000
MAX_MEMORY_UNIT_CHARS = 4000


def add_dataset_arguments(parser: argparse.ArgumentParser, choices: tuple[str, ...] | None = None) -> None:
    parser.add_argument("--dataset", choices=choices, required=True)
    parser.add_argument("--data-root", required=True, help="directory containing dialog/")
    parser.add_argument("--image-root", required=True, help="directory containing <conversation>/ image folders")
    parser.add_argument("--image-availability-manifest",
                        help="LoCoMo image-recovery manifest written by recover_locomo_images.py")
    parser.add_argument("--dead-image-manifest",
                        help="LoCoMo dead-image manifest (default: benchmark/baselines/locomo_dead_images_test.json)")


def load_split(args: argparse.Namespace, **kwargs):
    if args.image_availability_manifest:
        kwargs["image_availability_manifest"] = Path(args.image_availability_manifest)
    if args.dead_image_manifest:
        kwargs["dead_image_manifest"] = Path(args.dead_image_manifest)
    return load_dataset(args.dataset, data_root=Path(args.data_root), image_root=Path(args.image_root), **kwargs)


def bank_data_name(bank: dict, bank_path: Path) -> str:
    return (
        bank.get("metadata", {}).get("data_name")
        or bank.get("data_name")
        or bank_path.name.removesuffix("_memory_bank.json")
    )


def bounded_memory_text(value: object, remaining: int) -> tuple[str, int, bool]:
    text = str(value or "").strip()
    limit = min(MAX_MEMORY_UNIT_CHARS, max(0, remaining))
    if not text or limit <= 0:
        return "", remaining, bool(text)
    clipped = text[:limit]
    return clipped, remaining - len(clipped), len(clipped) < len(text)


def local_image(item: dict | None, data_name: str, image_root: Path) -> dict | None:
    """Re-root a bank or QA image reference under ``image_root/<data_name>/``."""
    if not item:
        return None
    value = dict(item)
    old = str(value.get("path") or "")
    if old:
        candidate = image_root / data_name / Path(old).name
        if candidate.is_file():
            value["path"] = str(candidate.resolve())
    return value if value.get("path") and Path(value["path"]).is_file() else None


def image_of(record: dict, data_name: str, image_root: Path) -> dict | None:
    images = record.get("images") or ([] if not record.get("image") else [record["image"]])
    return local_image(images[0] if images else None, data_name, image_root)


def prepare_openai(backend, messages) -> list[dict]:
    openai_messages, _, opened_images, _ = backend._prepare_messages(tuple(messages))
    for image in opened_images:
        image.close()
    return openai_messages


def generate(backend, messages):
    """Thinking-mode greedy answers; empty or truncated outputs get one short non-thinking retry."""
    runtime = backend._ensure_runtime()
    prepared = [prepare_openai(backend, item) for item in messages]
    sampling = runtime.sampling_params_cls(
        n=1, max_tokens=4096, temperature=0.0, seed=42,
    )
    started = time.perf_counter()
    outputs = runtime.engine.chat(
        messages=prepared,
        sampling_params=sampling,
        use_tqdm=True,
        chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "medium"},
    )
    elapsed = time.perf_counter() - started
    results = [None] * len(outputs)
    retry_indices = []
    for index, output in enumerate(outputs):
        completion = output.outputs[0]
        try:
            text = backend._strip_hidden_reasoning(completion.text, thinking=True).strip()
        except Exception:
            text = ""
        if not text or completion.finish_reason == "length":
            retry_indices.append(index)
        else:
            results[index] = (text, output, 1, elapsed)
    if retry_indices:
        fallback = runtime.sampling_params_cls(
            n=1, max_tokens=256, temperature=0.0, seed=42,
        )
        started = time.perf_counter()
        retried = runtime.engine.chat(
            messages=[prepared[index] for index in retry_indices],
            sampling_params=fallback,
            use_tqdm=True,
            chat_template_kwargs={"enable_thinking": False},
        )
        fallback_elapsed = time.perf_counter() - started
        for index, output in zip(retry_indices, retried):
            text = backend._strip_hidden_reasoning(output.outputs[0].text, thinking=False).strip()
            if not text:
                raise RuntimeError(f"empty fallback answer at local index {index}")
            results[index] = (text, output, 2, fallback_elapsed)
    return results
