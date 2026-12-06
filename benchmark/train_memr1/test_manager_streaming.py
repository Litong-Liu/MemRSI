#!/usr/bin/env python3
"""CPU-only regression tests for streamed manager JSON stopping."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
import types
import unittest
from unittest import mock


BENCHMARK_DIR = Path(__file__).resolve().parents[1]


def load_store_module():
    memory_manager = types.ModuleType("memengine.operation.memory_manager")
    for name in (
        "apply_manager_action",
        "build_manager_prompt",
        "build_record_from_observation",
        "json_safe",
        "normalize_images",
        "parse_manager_batch",
        "pin_entity_overviews",
    ):
        setattr(memory_manager, name, lambda *args, **kwargs: None)
    memory_manager.MANAGER_SYSTEM_PROMPT = "system"
    retrieval_trace = types.ModuleType("memengine.utils.RetrievalTrace")
    retrieval_trace.write_retrieval_trace = lambda *args, **kwargs: None

    stubs = {
        "memengine.operation.memory_manager": memory_manager,
        "memengine.utils.RetrievalTrace": retrieval_trace,
    }
    for package in ("memengine", "memengine.operation", "memengine.utils"):
        if package not in sys.modules:
            stubs[package] = types.ModuleType(package)

    name = "_manager_streaming_store"
    spec = importlib.util.spec_from_file_location(
        name, BENCHMARK_DIR / "memengine/operation/MemoryR1Store.py"
    )
    module = importlib.util.module_from_spec(spec)
    # Load against the stubs without leaking them into other test modules.
    with mock.patch.dict(sys.modules, {**stubs, name: module}):
        spec.loader.exec_module(module)
    return module


STORE = load_store_module()


class FakeStream:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.closed = False
        self.consumed = 0

    def __iter__(self):
        for text in self.chunks:
            self.consumed += 1
            yield SimpleNamespace(choices=[SimpleNamespace(text=text)])

    def close(self):
        self.closed = True


class ManagerStreamingTest(unittest.TestCase):
    def test_boundary_handles_nested_strings_and_leading_brace(self):
        text = 'stray } prefix {"actions":[{"text":"literal } brace"}]} suffix'
        end = STORE._first_json_object_end(text)
        self.assertEqual(
            text[:end],
            'stray } prefix {"actions":[{"text":"literal } brace"}]}',
        )

    def test_stream_ignores_unrelated_object_and_stops_at_manager_batch(self):
        stream = FakeStream([
            'preamble {"unrelated": true} ',
            '{"actions":',
            "[]}",
            " repeated suffix that must not be consumed",
        ])
        output = STORE._stream_first_manager_batch(stream)
        self.assertEqual(
            output,
            'preamble {"unrelated": true} {"actions":[]}',
        )
        self.assertEqual(stream.consumed, 3)
        self.assertTrue(stream.closed)

    def test_stream_without_complete_object_is_preserved(self):
        stream = FakeStream(['{"actions":[', '{"operation":"ADD"}'])
        output = STORE._stream_first_manager_batch(stream)
        self.assertEqual(output, '{"actions":[{"operation":"ADD"}')
        self.assertEqual(stream.consumed, 2)
        self.assertTrue(stream.closed)


if __name__ == "__main__":
    unittest.main()
