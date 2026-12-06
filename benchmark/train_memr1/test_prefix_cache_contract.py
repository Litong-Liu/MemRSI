from __future__ import annotations

import json

import pytest

from prefix_cache_contract import (
    PrefixCacheContractError,
    load_prefix_cache,
    write_prefix_cache,
)


def _fixture():
    keys = [("dialogue-a", 3), ("dialogue-b", 9)]
    prefix = {
        keys[0]: [{"text": "first", "images": []}],
        keys[1]: [{"text": "second", "images": ["D2_IMG_001"]}],
    }
    binding = {
        "schema_version": "learning-harness-prefix-binding-v1",
        "episodes_sha256": "a" * 64,
        "raw_inputs_semantic_sha256": "b" * 64,
        "initializer_semantic_sha256": "c" * 64,
        "prefix_affecting_code_sha256": {"episode_rollout": "d" * 64},
    }
    return keys, prefix, binding


def test_prefix_cache_sealed_reuse_and_binding_fail_closed(tmp_path) -> None:
    keys, prefix, binding = _fixture()
    cache = tmp_path / "prefix.json"
    manifest = tmp_path / "prefix.manifest.json"
    receipt = write_prefix_cache(
        cache, manifest, prefix_map=prefix, binding=binding, expected_keys=keys
    )
    loaded, loaded_receipt = load_prefix_cache(
        cache, manifest, expected_binding=binding, expected_keys=keys
    )
    assert loaded == prefix
    assert loaded_receipt == receipt
    with pytest.raises(PrefixCacheContractError, match="binding"):
        load_prefix_cache(
            cache, manifest,
            expected_binding={**binding, "episodes_sha256": "e" * 64},
            expected_keys=keys,
        )


def test_prefix_cache_content_tamper_is_rejected(tmp_path) -> None:
    keys, prefix, binding = _fixture()
    cache = tmp_path / "prefix.json"
    manifest = tmp_path / "prefix.manifest.json"
    write_prefix_cache(
        cache, manifest, prefix_map=prefix, binding=binding, expected_keys=keys
    )
    document = json.loads(cache.read_text())
    document["rows"][0]["records"][0]["text"] = "tampered"
    cache.write_text(json.dumps(document) + "\n")
    with pytest.raises(PrefixCacheContractError, match="cache SHA"):
        load_prefix_cache(
            cache, manifest, expected_binding=binding, expected_keys=keys
        )


def test_prefix_cache_missing_or_extra_key_is_rejected_on_write_and_load(tmp_path) -> None:
    keys, prefix, binding = _fixture()
    with pytest.raises(PrefixCacheContractError, match="keys differ"):
        write_prefix_cache(
            tmp_path / "bad.json", tmp_path / "bad.manifest.json",
            prefix_map={keys[0]: prefix[keys[0]]},
            binding=binding, expected_keys=keys,
        )
    cache = tmp_path / "prefix.json"
    manifest = tmp_path / "prefix.manifest.json"
    write_prefix_cache(
        cache, manifest, prefix_map=prefix, binding=binding, expected_keys=keys
    )
    with pytest.raises(PrefixCacheContractError, match="keys differ"):
        load_prefix_cache(
            cache, manifest, expected_binding=binding,
            expected_keys=keys + [("missing", 11)],
        )


def test_prefix_cache_manifest_row_count_tamper_is_rejected(tmp_path) -> None:
    keys, prefix, binding = _fixture()
    cache = tmp_path / "prefix.json"
    manifest = tmp_path / "prefix.manifest.json"
    write_prefix_cache(
        cache, manifest, prefix_map=prefix, binding=binding, expected_keys=keys
    )
    document = json.loads(manifest.read_text())
    document["row_count"] = 1
    manifest.write_text(json.dumps(document) + "\n")
    with pytest.raises(PrefixCacheContractError, match="row-count"):
        load_prefix_cache(
            cache, manifest, expected_binding=binding, expected_keys=keys
        )


def test_prefix_cache_expected_key_order_is_sealed(tmp_path) -> None:
    keys, prefix, binding = _fixture()
    cache = tmp_path / "prefix.json"
    manifest = tmp_path / "prefix.manifest.json"
    write_prefix_cache(
        cache, manifest, prefix_map=prefix, binding=binding, expected_keys=keys
    )
    with pytest.raises(PrefixCacheContractError, match="order SHA"):
        load_prefix_cache(
            cache, manifest, expected_binding=binding,
            expected_keys=list(reversed(keys)),
        )


def test_prefix_cache_duplicate_expected_key_is_rejected(tmp_path) -> None:
    keys, prefix, binding = _fixture()
    with pytest.raises(PrefixCacheContractError, match="not unique"):
        write_prefix_cache(
            tmp_path / "prefix.json", tmp_path / "prefix.manifest.json",
            prefix_map=prefix, binding=binding,
            expected_keys=keys + [keys[0]],
        )
