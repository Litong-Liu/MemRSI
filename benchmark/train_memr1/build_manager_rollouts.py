#!/usr/bin/env python3
"""
Build per-decision memory-manager states from Mem-Gallery dialogues.

build_manager_episodes.py reuses the split, QA-matching, and clue-resolution
helpers of this module; the per-decision rollout rows it writes itself are not
used by the paper's pipeline.

What this script builds
-----------------------
Each output JSONL row is one Memory Manager decision state:

    new observation o_t
    + related old memories from M_{t-1}
    + prompt asking manager to choose ADD / UPDATE / DELETE / NOOP

The row also stores hidden reward context:

    previous_memory_records
    remaining_dialogue_records
    linked downstream QA
    gold/original answer
    clue IDs

The hidden reward context is NOT shown in the manager prompt. It is only used
to compute rewards.

Why we use clue IDs
-------------------
Mem-Gallery QAs contain evidence clue IDs, such as:
    D1:4
    D3:10

We use these clue IDs to sample useful manager training states. If a QA depends
on D1:4, then the memory update decision at observation D1:4 is potentially
important.

Important:
    The manager prompt does NOT see the future QA, gold answer, or clue IDs.
    Those are only used for constructing reward during training.

Example
-------
    python benchmark/train_memr1/build_manager_rollouts.py \
      --split_file benchmark/splits/file_order_dev_fashion.jsonl \
      --output_file runs/rollouts/manager_dev_fashion.jsonl \
      --related_topk 10 \
      --overwrite
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


# =============================================================================
# 1. Path setup and imports from Mem-Gallery
# =============================================================================

def repo_root_from_this_file() -> str:
    """
    Expected location:
        benchmark/train_memr1/build_manager_rollouts.py
    """
    this_file = os.path.abspath(__file__)
    benchmark_dir = os.path.dirname(os.path.dirname(this_file))
    repo_root = os.path.dirname(benchmark_dir)
    
    return repo_root

REPO_ROOT = repo_root_from_this_file()
BENCHMARK_DIR = os.path.join(REPO_ROOT, "benchmark")
RUN_DIR = os.path.join(BENCHMARK_DIR, "run")
THIS_DIR = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, BENCHMARK_DIR)
sys.path.insert(0, RUN_DIR)
sys.path.insert(0, THIS_DIR)

import run_bench as rb 

from memory_ops import (
    MANAGER_SYSTEM_PROMPT,
    compact_record_for_prompt,
    json_safe,
    truncate_text,
)


# =============================================================================
# 2. Basic helpers
# =============================================================================

def read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
    
def read_jsonl_or_json(path: str) -> List[Dict[str, Any]]:
    """
    Read either JSONL or a JSON list.
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if not text:
        return []

    if text.startswith("["):
        obj = json.loads(text)
        if not isinstance(obj, list):
            raise ValueError(f"Expected JSON list in {path}")
        return obj

    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))

    return rows

def append_jsonl(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(json_safe(row), ensure_ascii=False) + "\n")

def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_safe(obj), f, ensure_ascii=False, indent=2)
        
def normalize_point(value: Any) -> str:
    return str(value or "").strip().upper()


def ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]

def flatten_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        return [value]

    out = []
    for item in value:
        if isinstance(item, list):
            out.extend(flatten_list(item))
        else:
            out.append(item)
    return out

def data_name_from_path(path: str) -> str:
    return os.path.splitext(os.path.basename(str(path)))[0]

def autodetect_data_dir(repo_root: str) -> str:
    """
    Supports:
        Mem-Gallery/data/dialog
        Mem-Gallery/benchmark/data/dialog
    """
    root_data = os.path.join(repo_root, "data")
    benchmark_data = os.path.join(repo_root, "benchmark", "data")

    if os.path.exists(os.path.join(root_data, "dialog")):
        return root_data

    if os.path.exists(os.path.join(benchmark_data, "dialog")):
        return benchmark_data

    return root_data

def patch_run_bench_data_paths(data_dir: str) -> None:
    """
    run_bench.process_conversation(...) uses rb.IMAGE_DIR for image paths.
    """
    rb.DATA_DIR = data_dir
    rb.DIALOG_DIR = os.path.join(data_dir, "dialog")
    rb.IMAGE_DIR = os.path.join(data_dir, "image")
    
def group_split_rows_by_data_name(
    rows: Sequence[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for row in rows:
        data_name = row.get("data_name")

        if not data_name:
            dialog_file = row.get("dialog_file")
            if dialog_file:
                data_name = data_name_from_path(dialog_file)

        if not data_name:
            raise ValueError(f"Split row missing data_name/dialog_file: {row}")

        grouped[str(data_name)].append(row)

    return dict(grouped)

def qa_row_matches_split_row(
    qa_idx: int,
    qa: Dict[str, Any],
    split_row: Dict[str, Any],
) -> bool:
    """
    Preferred matching:
        qa_index
    Fallback:
        exact question
    """
    if split_row.get("qa_index") is not None:
        try:
            return int(split_row["qa_index"]) == int(qa_idx)
        except Exception:
            return str(split_row["qa_index"]) == str(qa_idx)

    if split_row.get("question"):
        return str(split_row["question"]) == str(qa.get("question", ""))

    return False

def get_selected_qas(
    dataset: Dict[str, Any],
    split_rows: Sequence[Dict[str, Any]],
) -> List[Tuple[int, Dict[str, Any], Dict[str, Any]]]:
    """
    Return:
        [(qa_index, raw_qa, split_row), ...]
    """
    qa_pairs = dataset.get("human-annotated QAs", [])
    if not isinstance(qa_pairs, list):
        raise ValueError("'human-annotated QAs' must be a list.")

    selected = []

    for split_row in split_rows:
        matched = False

        for qa_idx, qa in enumerate(qa_pairs):
            if qa_row_matches_split_row(qa_idx, qa, split_row):
                selected.append((qa_idx, qa, split_row))
                matched = True
                break

        if not matched:
            print(f"Warning: could not match split row: {split_row}")

    # Stable order and dedup by QA index.
    seen = set()
    deduped = []
    for qa_idx, qa, split_row in selected:
        if qa_idx in seen:
            continue
        seen.add(qa_idx)
        deduped.append((qa_idx, qa, split_row))

    deduped.sort(key=lambda x: x[0])
    return deduped


# =============================================================================
# 3. Simple CLIP memory bank for related-memory retrieval
# =============================================================================

class SimpleCLIPMemoryBank:
    """
    A simple CLIP-based memory bank for manager rollout construction.

    It stores:
        raw memory records
        normalized CLIP embeddings

    It retrieves:
        top-k records by cosine similarity

    This is used because the original GME/MultiModalRetrieval path previously
    produced empty candidate memories in our environment.
    """
    
    def __init__(
        self,
        clip_path: str = "openai/clip-vit-base-patch32",
        device: str = "auto",
    ) -> None:
        self.clip_path = clip_path
        self.requested_device = device or "auto"
        self.device = self._resolve_device(self.requested_device)

        print(f"Loading CLIP retriever for manager rollouts: {clip_path} on {self.device}")
        self.processor = CLIPProcessor.from_pretrained(clip_path)
        model = CLIPModel.from_pretrained(clip_path, use_safetensors=True)
        try:
            self.model = model.to(self.device)
        except RuntimeError as exc:
            if self.requested_device == "auto" and self.device.startswith("cuda"):
                print(f"Warning: CUDA unavailable for CLIP ({exc}); falling back to CPU.")
                self.device = "cpu"
                self.model = CLIPModel.from_pretrained(clip_path, use_safetensors=True).to(self.device)
            else:
                raise
        self.model.eval()

        self.records: List[Dict[str, Any]] = []
        self.embeddings: Optional[torch.Tensor] = None

    @staticmethod
    def _resolve_device(device: str) -> str:
        device = str(device or "auto").strip().lower()
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" or device == "cuda" or device.startswith("cuda:"):
            return device
        raise ValueError(f"Unsupported device: {device}. Use auto, cpu, cuda, or cuda:N.")
        
    def reset(self) -> None:
        self.records = []
        self.embeddings = None

    @staticmethod
    def _normalize(x: torch.Tensor) -> torch.Tensor:
        # Usually used for L2 normalization before cosine similarity/RL/GRPO...
        return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    @staticmethod
    def _feature_tensor(output: Any) -> torch.Tensor:
        """
        Transformers versions differ here: some return the feature tensor
        directly, while newer builds return a BaseModelOutputWithPooling.
        """
        if isinstance(output, torch.Tensor):
            return output
        if hasattr(output, "pooler_output") and output.pooler_output is not None:
            return output.pooler_output
        if isinstance(output, (tuple, list)) and output:
            first = output[0]
            if isinstance(first, torch.Tensor):
                return first
        raise TypeError(f"Unexpected CLIP feature output type: {type(output).__name__}")
    
    def _image_path_from_observation(self, observation: Dict[str, Any]) -> str:
        image = observation.get("image")
        if isinstance(image, dict):
            return str(image.get("path", "") or "")
        return ""
    
    @torch.no_grad()
    def _encode_text(self, text: str) -> Optional[torch.Tensor]:
        text = str(text or "").strip()
        if not text:
            return None
        
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        emb = self._feature_tensor(self.model.get_text_features(**inputs))
        return self._normalize(emb)
    
    @torch.no_grad()
    def _encode_image(self, image_path: Any) -> Optional[torch.Tensor]:
        image_path = str(image_path or "").strip()
        if not image_path or not os.path.exists(image_path):
            return None
        
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as exc:
            print(f"Warning: Failed to open image {image_path}: {exc}")
            return None
        
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        emb = self._feature_tensor(self.model.get_image_features(**inputs))
        return self._normalize(emb)
    
    @torch.no_grad()
    def _encode_observation(self, observation: Dict[str, Any]) -> torch.Tensor:
        """
        Encode text and image. If both exist, average normalized embeddings.
        """
        embs = []
        
        text_emb = self._encode_text(observation.get("text", ""))
        if text_emb is not None:
            embs.append(text_emb)
            
        image_path = self._image_path_from_observation(observation)
        image_emb = self._encode_image(image_path)
        if image_emb is not None:
            embs.append(image_emb)
            
        if not embs:
            fallback = self._encode_text("empty memory")
            if fallback is None:
                raise RuntimeError("Failed to create fallback CLIP embedding.")
            embs.append(fallback)
            
        emb = torch.stack(embs, dim=0).mean(dim=0)
        return self._normalize(emb)
    
    def store(self, observation: Dict[str, Any]) -> None:
        """
        Store one memory record.

        Embedding is computed first. If embedding fails, the script should fail
        rather than silently producing empty retrieval states.
        """
        record = copy.deepcopy(observation)
        record["_record_index"] = len(self.records)
        record["_mid"] = len(self.records)
        
        emb = self._encode_observation(record).detach().cpu() # detach: stop tracking gradients, cpu: move to CPU memory
        
        self.records.append(json_safe(record))
        
        if self.embeddings is None:
            self.embeddings = emb
        else:
            self.embeddings = torch.cat([self.embeddings, emb], dim=0)
    
    def retrieve(self, query: Dict[str, Any], topk: int) -> List[Dict[str, Any]]:
        """
        Retrieve related old memories.
        """
        if not self.records or self.embeddings is None:
            return []
        
        k = min(topk, len(self.records))
        if k <= 0:
            return []
        
        query_emb = self._encode_observation(query).detach().cpu()
        scores = torch.matmul(self.embeddings, query_emb.T).squeeze(-1)
        top = torch.topk(scores, k=k)
        
        out = []
        for rank, mid in enumerate(top.indices.tolist()):
            record = copy.deepcopy(self.records[int(mid)])
            record["_record_index"] = int(mid)
            record["_mid"] = int(mid)
            record["_rank"] = int(rank)
            record["_score"] = float(top.values[rank].item())
            out.append(json_safe(record))
        
        return out
    
    def get_records_copy(self) -> List[Dict[str, Any]]:
        return [json_safe(copy.deepcopy(r)) for r in self.records]
    
    def get_element_number(self) -> int:
        return len(self.records)
    

# =============================================================================
# 4. Clue-to-turn mapping
# =============================================================================

def normalize_id(value: Any) -> str:
    """
    Normalize IDs for fuzzy matching.

    Examples:
        D1:4       -> d1:4
        D1_IMG_02  -> d1:img:02
        D1:IMG_02  -> d1:img:02
    """
    text = str(value or "").strip().lower()
    text = text.replace(" ", "")
    text = text.replace("_", ":")
    text = re.sub(r":+", ":", text)
    return text

def image_id_variants(image_id: Any) -> List[str]:
    image_id = str(image_id or "").strip()
    if not image_id:
        return []
    
    variants = {
        image_id,
        image_id.replace("_", ":"),
        image_id.replace(":IMG_", "_IMG_"),
        image_id.replace(":img_", "_img_"),
    }    
    
    return list(variants)

def build_turn_index_maps(
    processed_dialogs: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, List[int]], Dict[str, List[int]]]:
    """
    Build:
        dialogue_id map
        image_id map
    """
    dialogue_map: Dict[str, List[int]] = defaultdict(list)
    image_map: Dict[str, List[int]] = defaultdict(list)

    for idx, record in enumerate(processed_dialogs):
        dialogue_id = record.get("dialogue_id", "")
        if dialogue_id:
            dialogue_map[normalize_id(dialogue_id)].append(idx)

        image = record.get("image")
        if isinstance(image, dict):
            img_id = image.get("img_id", "")
            for variant in image_id_variants(img_id):
                image_map[normalize_id(variant)].append(idx)

    return dict(dialogue_map), dict(image_map)

def clue_to_turn_indices(
    clue: Any,
    dialogue_map: Dict[str, List[int]],
    image_map: Dict[str, List[int]],
) -> List[int]:
    """
    Map one clue value to processed_dialog indices.
    """
    key = normalize_id(clue)

    if key in dialogue_map:
        return dialogue_map[key]

    if key in image_map:
        return image_map[key]

    # Fuzzy fallback: substring matching.
    matches = []
    for did, indices in dialogue_map.items():
        if key and (key in did or did in key):
            matches.extend(indices)

    if matches:
        return sorted(set(matches))

    for iid, indices in image_map.items():
        if key and (key in iid or iid in key):
            matches.extend(indices)

    return sorted(set(matches))

def selected_qas_to_target_states(
    selected_qas: Sequence[Tuple[int, Dict[str, Any], Dict[str, Any]]],
    processed_dialogs: Sequence[Dict[str, Any]],
) -> Tuple[Dict[int, List[Tuple[int, Dict[str, Any], Dict[str, Any], Any]]], Dict[str, Any]]:
    """
    Return mapping:
        target_turn_index -> list of linked QA tuples

    Each linked tuple:
        (qa_idx, qa, split_row, matched_clue)
    """
    dialogue_map, image_map = build_turn_index_maps(processed_dialogs)

    target_map: Dict[int, List[Tuple[int, Dict[str, Any], Dict[str, Any], Any]]] = defaultdict(list)

    stats = {
        "num_qas": len(selected_qas),
        "num_clues": 0,
        "matched_clues": 0,
        "unmatched_clues": [],
    }

    for qa_idx, qa, split_row in selected_qas:
        clues = flatten_list(qa.get("clue", []))
        stats["num_clues"] += len(clues)

        for clue in clues:
            indices = clue_to_turn_indices(
                clue=clue,
                dialogue_map=dialogue_map,
                image_map=image_map,
            )

            if not indices:
                stats["unmatched_clues"].append(
                    {
                        "qa_index": qa_idx,
                        "clue": clue,
                        "question": qa.get("question", ""),
                    }
                )
                continue

            stats["matched_clues"] += 1

            for turn_idx in indices:
                target_map[int(turn_idx)].append((qa_idx, qa, split_row, clue))

    return dict(target_map), stats

            
# =============================================================================
# 5. Manager prompt construction
# =============================================================================

MANAGER_OUTPUT_SCHEMA = {
    "operation": "ADD|UPDATE|DELETE|NOOP",
    "target_memory_indices": [0],
    "updated_memory": "merged or new memory text",
    "new_memory": {
        "text": "optional memory text",
        "image_policy": "keep_new|keep_old|merge|none",
    },
}

# MANAGER_SYSTEM_PROMPT is imported from memory_ops
# (= memengine/operation/manager_system_prompt.txt, the single source of truth).

def compact_observation_for_prompt(
    record: Dict[str, Any],
    max_text_chars: int = 700,
) -> Dict[str, Any]:
    image = record.get("image")
    image_info = {}

    if isinstance(image, dict):
        image_info = {
            "img_id": image.get("img_id", ""),
            "caption": image.get("caption", ""),
            "path": image.get("path", ""),
        }

    return {
        "dialogue_id": record.get("dialogue_id", ""),
        "timestamp": record.get("timestamp", ""),
        "text": truncate_text(record.get("text", ""), max_text_chars),
        "image": image_info,
    }

def format_related_memory_for_prompt(
    record: Dict[str, Any],
    local_index: int,
    max_text_chars: int,
) -> str:
    compact = compact_record_for_prompt(
        record=record,
        memory_index=local_index,
        max_text_chars=max_text_chars,
    )

    image = compact.get("image", {}) or {}

    lines = [
        f"[Memory {local_index}]",
        f"dialogue_id: {compact.get('dialogue_id', '')}",
        f"timestamp: {compact.get('timestamp', '')}",
    ]

    if image.get("img_id"):
        lines.append(f"image_id: {image.get('img_id')}")
    if image.get("caption"):
        lines.append(f"image_caption: {image.get('caption')}")

    lines.append("text:")
    lines.append(str(compact.get("text", "")))

    return "\n".join(lines)

def build_manager_prompt(
    new_observation: Dict[str, Any],
    related_old_memories: Sequence[Dict[str, Any]],
    max_text_chars: int,
) -> str:
    """
    Build prompt shown to the Memory Manager.

    Important:
        This prompt does NOT include future question/gold answer/clue.
    """
    obs = compact_observation_for_prompt(
        new_observation,
        max_text_chars=max_text_chars,
    )

    image = obs.get("image", {}) or {}

    new_obs_lines = [
        "New observation:",
        f"dialogue_id: {obs.get('dialogue_id', '')}",
        f"timestamp: {obs.get('timestamp', '')}",
    ]

    if image.get("img_id"):
        new_obs_lines.append(f"image_id: {image.get('img_id')}")
    if image.get("caption"):
        new_obs_lines.append(f"image_caption: {image.get('caption')}")

    new_obs_lines.append("text:")
    new_obs_lines.append(str(obs.get("text", "")))

    related_blocks = []
    for i, memory in enumerate(related_old_memories):
        related_blocks.append(
            format_related_memory_for_prompt(
                record=memory,
                local_index=i,
                max_text_chars=max_text_chars,
            )
        )

    related_text = "\n\n".join(related_blocks) if related_blocks else "None"

    return (
        f"{MANAGER_SYSTEM_PROMPT}\n\n"
        f"{chr(10).join(new_obs_lines)}\n\n"
        f"Related memories:\n"
        f"{related_text}\n\n"
        f"Return JSON only."
    )
    

# =============================================================================
# 6. Manager rollout construction for one dataset
# =============================================================================

def build_manager_rollouts_for_dataset(
    data_name: str,
    split_rows: Sequence[Dict[str, Any]],
    data_dir: str,
    related_topk: int,
    max_text_chars: int,
    clip_path: str,
    device: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Build manager rollout rows for one dialogue file.
    """
    dialog_path = os.path.join(data_dir, "dialog", f"{data_name}.json")
    if not os.path.exists(dialog_path):
        raise FileNotFoundError(f"Dialog file not found: {dialog_path}")
    
    dataset = read_json(dialog_path)
    character_profile = dataset.get("character_profile", {}) or {}
    sample_id = character_profile.get("name", data_name)

    # Speakers needed by the answer prompt (mirror run_mm_bench).
    if character_profile.get("name"):
        speaker_a = f"user ({character_profile.get('name')})"
    else:
        speaker_a = "user"
    speaker_b = "assistant"
    
    conversation_data = dataset.get("multi_session_dialogues", [])

    processed_dialogs = rb.process_conversation(
        conversation_data,
        data_dir=data_dir,
        character_profile=character_profile,
    )
    
    selected_qas = get_selected_qas(dataset, split_rows)
    
    target_map, clue_stats = selected_qas_to_target_states(
        selected_qas=selected_qas,
        processed_dialogs=processed_dialogs,
    )
    
    memory_bank = SimpleCLIPMemoryBank(clip_path=clip_path, device=device)
    memory_bank.reset()
    
    rows: List[Dict[str, Any]] = []
    
    # Chronological replay. Before storing turn t, M_{t-1} is the current bank.
    for turn_idx, new_observation in enumerate(
        tqdm(processed_dialogs, desc=f"Manager states: {data_name}", leave=False)
    ):
        linked_items = target_map.get(turn_idx, [])
        
        if linked_items:
            previous_records = memory_bank.get_records_copy()
            related_old_memories = memory_bank.retrieve(
                query=new_observation,
                topk=related_topk,
            )
            
            prompt = build_manager_prompt(
                new_observation=new_observation,
                related_old_memories=related_old_memories,
                max_text_chars=max_text_chars,
            )
            
            remaining_records = [
                json_safe(copy.deepcopy(r))
                for r in processed_dialogs[turn_idx + 1 :]
            ]
            
            for qa_idx, qa, split_row, matched_clue in linked_items:
                qa_id = split_row.get(
                    "qa_id",
                    split_row.get("id", f"{data_name}::qa_{qa_idx:04d}"),
                )

                category = normalize_point(qa.get("point", qa.get("category", "")))
                
                row = {
                    "rollout_type": "memory_manager",
                    "data_name": data_name,
                    "dialog_file": os.path.relpath(dialog_path, REPO_ROOT),
                    "sample_id": sample_id,
                    
                    # Which observation the manager is deciding on
                    "turn_index": int(turn_idx),
                    "new_observation_dialogue_id": new_observation.get("dialogue_id", ""),
                    "new_observation": json_safe(copy.deepcopy(new_observation)),
                    
                    # Related memories shown to manager
                    "related_topk": int(related_topk),
                    "num_related_old_memories": len(related_old_memories),
                    "related_old_memories": json_safe(copy.deepcopy(related_old_memories)),
                    
                    # Prompt shown to manager
                    "prompt": prompt,
                    "expected_output_schema": MANAGER_OUTPUT_SCHEMA,
                    
                    # Hidden reward context
                    # Do NOT include this in manager prompt!
                    "hidden_reward_context": {
                        "qa_index": int(qa_idx),
                        "qa_id": qa_id,
                        "question": qa.get("question", ""),
                        "gold_answer": qa.get("answer", ""),
                        "original_answer": qa.get("answer", ""),
                        "category": category,
                        "session_id": qa.get("session_id", ""),
                        "clue": ensure_list(qa.get("clue", [])),
                        "matched_clue": matched_clue,

                        # Fields needed by the answer-model reward path.
                        # Raw question_image is kept
                        # unresolved; the reward env resolves it against
                        # run_bench.IMAGE_DIR exactly like run_mm_bench.
                        "question_image": qa.get("question_image", "") or "",
                        "image_caption": qa.get("image_caption", "") or "",
                        "speaker_a": speaker_a,
                        "speaker_b": speaker_b,

                        "previous_memory_records": previous_records,
                        "remaining_dialogue_records": remaining_records,
                    },
                }
                
                rows.append(json_safe(row))
                
        # Baseline replay behavior for constructing later states:
        # before manager training, current memory is just blind ADD.
        memory_bank.store(new_observation)
        
    stats = {
        "data_name": data_name,
        "num_processed_dialogue_records": len(processed_dialogs),
        "num_selected_qas": len(selected_qas),
        "num_target_turns": len(target_map),
        "num_manager_rows": len(rows),
        "clue_stats": clue_stats,
    }
    
    return rows, stats


# =============================================================================
# 7. Main
# =============================================================================

def main() -> None:
    default_data_dir = autodetect_data_dir(REPO_ROOT)

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split_file",
        required=True,
        help="Split JSONL, e.g. benchmark/splits/file_order_train_first3.jsonl.",
    )
    parser.add_argument(
        "--output_file",
        required=True,
        help="Output manager rollout JSONL.",
    )
    parser.add_argument(
        "--data_dir",
        default=default_data_dir,
        help="Data directory containing dialog/ and image/.",
    )
    parser.add_argument(
        "--related_topk",
        type=int,
        default=10,
        help="Number of related old memories shown to the manager.",
    )
    parser.add_argument(
        "--max_text_chars",
        type=int,
        default=700,
        help="Max text chars per observation/memory inside manager prompt.",
    )
    parser.add_argument(
        "--clip_path",
        default="openai/clip-vit-base-patch32",
        help="CLIP checkpoint used for related-memory retrieval.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device for CLIP retrieval: auto, cpu, cuda, or cuda:N.",
    )
    parser.add_argument(
        "--max_states",
        type=int,
        default=None,
        help="Optional maximum total manager states for debugging.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output_file if it exists.",
    )

    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    split_file = os.path.abspath(args.split_file)
    output_file = os.path.abspath(args.output_file)

    if not os.path.exists(split_file):
        raise FileNotFoundError(f"Split file not found: {split_file}")

    if not os.path.exists(os.path.join(data_dir, "dialog")):
        raise FileNotFoundError(f"data_dir/dialog not found: {os.path.join(data_dir, 'dialog')}")

    if not os.path.exists(os.path.join(data_dir, "image")):
        raise FileNotFoundError(f"data_dir/image not found: {os.path.join(data_dir, 'image')}")

    if os.path.exists(output_file):
        if not args.overwrite:
            raise FileExistsError(
                f"Output file already exists: {output_file}\n"
                "Use --overwrite to replace it."
            )
        os.remove(output_file)

    patch_run_bench_data_paths(data_dir)

    print(f"Repo root:        {REPO_ROOT}")
    print(f"Data dir:         {data_dir}")
    print(f"Split file:       {split_file}")
    print(f"Output file:      {output_file}")
    print(f"Related top-k:    {args.related_topk}")
    print(f"Max text chars:   {args.max_text_chars}")
    print(f"CLIP path:        {args.clip_path}")
    print(f"Device:           {args.device}")

    split_rows = read_jsonl_or_json(split_file)
    grouped = group_split_rows_by_data_name(split_rows)

    total_rows = 0
    all_stats = []

    for data_name, rows_for_data in tqdm(grouped.items(), desc="Datasets"):
        rollout_rows, stats = build_manager_rollouts_for_dataset(
            data_name=data_name,
            split_rows=rows_for_data,
            data_dir=data_dir,
            related_topk=args.related_topk,
            max_text_chars=args.max_text_chars,
            clip_path=args.clip_path,
            device=args.device,
        )

        if args.max_states is not None and args.max_states > 0:
            remaining = args.max_states - total_rows
            if remaining <= 0:
                break
            rollout_rows = rollout_rows[:remaining]

        append_jsonl(output_file, rollout_rows)

        total_rows += len(rollout_rows)
        stats["written_rows"] = len(rollout_rows)
        all_stats.append(stats)

        print(
            f"Wrote {len(rollout_rows)} manager rows for {data_name} "
            f"(target_turns={stats['num_target_turns']})"
        )

        if args.max_states is not None and args.max_states > 0 and total_rows >= args.max_states:
            break

    summary = {
        "rollout_type": "memory_manager",
        "split_file": split_file,
        "output_file": output_file,
        "data_dir": data_dir,
        "related_topk": args.related_topk,
        "max_text_chars": args.max_text_chars,
        "clip_path": args.clip_path,
        "device": args.device,
        "max_states": args.max_states,
        "num_datasets": len(all_stats),
        "num_rows": total_rows,
        "dataset_stats": all_stats,
    }

    summary_path = output_file + ".summary.json"
    write_json(summary_path, summary)

    print("")
    print("Done.")
    print(f"Wrote {total_rows} manager rollout rows to:")
    print(f"  {output_file}")
    print(f"Wrote summary to:")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()
        
            
            



    
