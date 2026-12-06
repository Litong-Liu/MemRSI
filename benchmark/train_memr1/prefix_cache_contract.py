#!/usr/bin/env python3
"""Sealed deterministic prefix-bank cache for the evolution rounds."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile
from typing import Any, Mapping


class PrefixCacheContractError(RuntimeError):
    pass


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def write_prefix_cache(
    cache_path: os.PathLike[str] | str,
    manifest_path: os.PathLike[str] | str,
    *,
    prefix_map: Mapping[tuple[str, int], list[dict[str, Any]]],
    binding: Mapping[str, Any],
    expected_keys: list[tuple[str, int]],
) -> dict[str, Any]:
    cache = pathlib.Path(cache_path)
    manifest = pathlib.Path(manifest_path)
    if cache.exists() or manifest.exists():
        raise PrefixCacheContractError("refusing to overwrite a prefix cache")
    ordered_expected_keys = [
        (str(name), int(turn)) for name, turn in expected_keys
    ]
    if len(set(ordered_expected_keys)) != len(ordered_expected_keys):
        raise PrefixCacheContractError("expected prefix keys are not unique")
    canonical_expected_keys = sorted(ordered_expected_keys)
    if sorted(prefix_map) != canonical_expected_keys:
        raise PrefixCacheContractError("computed prefix-map keys differ from expected episodes")
    rows = []
    for (data_name, start_turn), records in sorted(prefix_map.items()):
        records_hash = _sha(records)
        rows.append({
            "data_name": str(data_name),
            "start_turn": int(start_turn),
            "records": records,
            "records_sha256": records_hash,
        })
    document = {
        "schema_version": "learning-harness-prefix-cache-v1",
        "binding": dict(binding),
        "rows": rows,
    }
    payload = _canonical(document) + b"\n"
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=cache.parent, delete=False) as stream:
        stream.write(payload)
        temporary = pathlib.Path(stream.name)
    os.replace(temporary, cache)
    cache_sha = hashlib.sha256(payload).hexdigest()
    manifest_document = {
        "schema_version": "learning-harness-prefix-cache-manifest-v1",
        "status": "SEALED",
        "cache": str(cache.resolve()),
        "cache_sha256": cache_sha,
        "binding_sha256": _sha(dict(binding)),
        "row_count": len(rows),
        "expected_keys_sha256": _sha(canonical_expected_keys),
        "expected_key_order_sha256": _sha(ordered_expected_keys),
        "row_keys_sha256": _sha([
            [row["data_name"], row["start_turn"], row["records_sha256"]]
            for row in rows
        ]),
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=manifest.parent, delete=False) as stream:
        json.dump(manifest_document, stream, indent=2, sort_keys=True)
        stream.write("\n")
        temporary = pathlib.Path(stream.name)
    os.replace(temporary, manifest)
    return manifest_document


def load_prefix_cache(
    cache_path: os.PathLike[str] | str,
    manifest_path: os.PathLike[str] | str,
    *,
    expected_binding: Mapping[str, Any],
    expected_keys: list[tuple[str, int]],
) -> tuple[dict[tuple[str, int], list[dict[str, Any]]], dict[str, Any]]:
    cache = pathlib.Path(cache_path).resolve()
    manifest = pathlib.Path(manifest_path).resolve()
    try:
        manifest_document = json.loads(manifest.read_text(encoding="utf-8"))
        payload = cache.read_bytes()
        document = json.loads(payload)
    except (OSError, json.JSONDecodeError) as error:
        raise PrefixCacheContractError(f"cannot read prefix cache: {error}") from error
    if manifest_document.get("status") != "SEALED":
        raise PrefixCacheContractError("prefix cache manifest is not sealed")
    if manifest_document.get("cache") != str(cache):
        raise PrefixCacheContractError("prefix cache path binding mismatch")
    if manifest_document.get("cache_sha256") != hashlib.sha256(payload).hexdigest():
        raise PrefixCacheContractError("prefix cache SHA mismatch")
    if document.get("schema_version") != "learning-harness-prefix-cache-v1":
        raise PrefixCacheContractError("prefix cache schema mismatch")
    if document.get("binding") != dict(expected_binding):
        raise PrefixCacheContractError("prefix cache experiment binding mismatch")
    if manifest_document.get("binding_sha256") != _sha(dict(expected_binding)):
        raise PrefixCacheContractError("prefix cache binding SHA mismatch")
    output: dict[tuple[str, int], list[dict[str, Any]]] = {}
    keys = []
    for row in document.get("rows") or []:
        records = row.get("records")
        if not isinstance(records, list) or row.get("records_sha256") != _sha(records):
            raise PrefixCacheContractError("prefix cache row hash mismatch")
        key = (str(row.get("data_name")), int(row.get("start_turn")))
        if key in output:
            raise PrefixCacheContractError("duplicate prefix cache key")
        output[key] = records
        keys.append([key[0], key[1], row["records_sha256"]])
    if manifest_document.get("row_count") != len(output):
        raise PrefixCacheContractError("prefix cache row-count mismatch")
    ordered_expected_keys = [
        (str(name), int(turn)) for name, turn in expected_keys
    ]
    if len(set(ordered_expected_keys)) != len(ordered_expected_keys):
        raise PrefixCacheContractError("expected prefix keys are not unique")
    canonical_expected_keys = sorted(ordered_expected_keys)
    if sorted(output) != canonical_expected_keys:
        raise PrefixCacheContractError("loaded prefix-map keys differ from expected episodes")
    if manifest_document.get("expected_keys_sha256") != _sha(canonical_expected_keys):
        raise PrefixCacheContractError("prefix cache expected-key SHA mismatch")
    if manifest_document.get("expected_key_order_sha256") != _sha(
        ordered_expected_keys
    ):
        raise PrefixCacheContractError("prefix cache expected-key order SHA mismatch")
    if manifest_document.get("row_keys_sha256") != _sha(keys):
        raise PrefixCacheContractError("prefix cache row-key SHA mismatch")
    return output, manifest_document
