#!/usr/bin/env python3
"""Rounding-retrieval: an OPT-IN answer-side recall mode.

Default recall (unchanged when the mode is off): rank RECORDS, take the top-k (k = retrieval topk, 10),
format each as one "[Memory i]" block; a record can show at most its own image.

Rounding mode (--rounding_retrieval):
  1. retrieve a larger candidate pool of records (rounding_candidate_topk, default 3 x k);
  2. GROUP candidates by their source round (record `dialogue_id`), rank rounds by their best-ranked member;
  3. keep the top-k ROUNDS and merge each round's member texts into ONE memory unit (rank order, exact-dup texts dropped);
  4. IMAGE JOIN: if no member of a round carries an image, attach the round's image from the bank-wide
     round -> image index (any record whose `images` entry cites that round), so text-only records written
     about an image round still deliver the pixels to the answerer.
The unit list is passed through the same utilization formatting as the default path, so the answerer prompt
shape is unchanged (one block per unit, <= 1 image per unit). Motivation: on MemEye the trained managers split
an image round into 2-4 records with the image on only one, and text-only records crowded the top-10.
"""
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple


def dialogue_ids_of(mem: Dict[str, Any]) -> List[str]:
    """All round ids a record represents (primary + merged provenance), deduplicated, in order."""
    if not isinstance(mem, dict):
        return []
    ids: List[Any] = []
    d = mem.get("dialogue_id")
    if isinstance(d, list):
        ids.extend(d)
    elif d:
        ids.append(d)
    for key in ("merged_dialogue_ids", "_merged_from_dialogue_ids"):
        v = mem.get(key)
        if isinstance(v, list):
            ids.extend(v)
        elif v:
            ids.append(v)
    out, seen = [], set()
    for x in ids:
        x = str(x)
        if x and x not in seen:
            seen.add(x); out.append(x)
    return out


def primary_round_of(mem: Dict[str, Any]) -> Optional[str]:
    d = mem.get("dialogue_id") if isinstance(mem, dict) else None
    if isinstance(d, str) and d:
        return d
    if isinstance(d, list) and d and d[0]:
        return str(d[0])
    ids = dialogue_ids_of(mem)
    return ids[0] if ids else None


def images_of(mem: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Image dicts with a usable path: the `images` list first, else the legacy single `image`."""
    if not isinstance(mem, dict):
        return []
    out: List[Dict[str, Any]] = []
    imgs = mem.get("images")
    if isinstance(imgs, list):
        out = [im for im in imgs if isinstance(im, dict) and im.get("path")]
    if not out:
        legacy = mem.get("image")
        if isinstance(legacy, dict) and legacy.get("path"):
            out = [legacy]
    return out


def build_round_image_index(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """round id -> one legacy-format image dict ({path, caption, img_id, description, dialogue_id}).
    Primary-role images win over others; otherwise first occurrence wins."""
    index: Dict[str, Dict[str, Any]] = {}
    for prefer_primary in (True, False):
        for rec in records:
            for im in images_of(rec):
                if prefer_primary and str(im.get("role", "primary")) != "primary":
                    continue
                rid = im.get("dialogue_id") or primary_round_of(rec)
                if not rid or rid in index:
                    continue
                cap = im.get("caption", "") or ""
                index[str(rid)] = {
                    "path": im.get("path"), "caption": cap, "img_id": im.get("img_id", ""),
                    "description": im.get("description") or cap, "dialogue_id": str(rid),
                    "timestamp": im.get("timestamp") or rec.get("timestamp"), "role": "joined",
                }
    return index


def rounding_recall(memory: Any, query: Any, topk_rounds: int, candidate_topk: int, image_join: bool = True,
                    index_cache: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Round-grouped recall over `memory` (an MMMemory-like object exposing recall_op with
    .storage / .multimodal_retrieval / .utilization). Returns (formatted units, stats)."""
    recall_op = memory.recall_op
    storage, retriever = recall_op.storage, recall_op.multimodal_retrieval
    stats: Dict[str, Any] = {"mode": "rounding", "topk_rounds": int(topk_rounds), "candidate_topk": int(candidate_topk),
                             "image_join": bool(image_join), "candidates": 0, "rounds_total": 0, "rounds_used": 0,
                             "units_with_image": 0, "images_joined": 0, "members_per_round": []}
    if storage.is_empty():
        recall_op.last_retrieved_ids = []
        return [], stats
    if isinstance(query, str):
        query = {"text": query}
    records = storage.get_all_memory_in_order()
    select_records = getattr(retriever, "select_records", None)
    if callable(select_records):
        memories = select_records(query, records, topk=int(candidate_topk), context="answer_read")
    else:
        indices = retriever(query, topk=int(candidate_topk))
        idx = indices.detach().cpu().tolist() if hasattr(indices, "detach") else list(indices)
        memories = [storage.get_memory_element_by_mid(int(i)) for i in idx if 0 <= int(i) < len(records)]
    stats["candidates"] = len(memories)
    if index_cache is not None and index_cache.get("size") == len(records) and "index" in index_cache:
        index = index_cache["index"]
    else:
        index = build_round_image_index(records) if image_join else {}
        if index_cache is not None:
            index_cache.update(size=len(records), index=index)
    groups: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict()
    for rank, mem in enumerate(memories):
        rid = primary_round_of(mem) or f"__record_{rank}"
        groups.setdefault(rid, []).append(mem)
    stats["rounds_total"] = len(groups)
    units: List[Dict[str, Any]] = []; retrieved_ids: List[str] = []
    for rid, mems in list(groups.items())[: int(topk_rounds)]:
        texts, seen = [], set()
        for m in mems:
            t = str(m.get("text") or "").strip()
            if t and t not in seen:
                seen.add(t); texts.append(t)
        image, src = None, None
        for m in mems:
            ims = images_of(m)
            if ims:
                image, src = dict(ims[0]), "member"; break
        if image is None and image_join:
            cand = index.get(rid)
            if cand is None:
                for m in mems:
                    for did in dialogue_ids_of(m):
                        if did in index:
                            cand = index[did]; break
                    if cand is not None:
                        break
            if cand is not None:
                image, src = dict(cand), "joined"; stats["images_joined"] += 1
        if image is not None:
            stats["units_with_image"] += 1
        merged = []
        for m in mems:
            for did in dialogue_ids_of(m):
                if did not in merged:
                    merged.append(did)
        units.append({"text": "\n".join(texts), "image": image, "timestamp": mems[0].get("timestamp"),
                      "dialogue_id": rid, "merged_dialogue_ids": merged,
                      "rounding": {"members": len(mems), "image_source": src}})
        stats["members_per_round"].append(len(mems))
        retrieved_ids.extend(merged)
    stats["rounds_used"] = len(units)
    recall_op.last_retrieved_ids = list(dict.fromkeys(retrieved_ids))
    return recall_op.utilization(units), stats
