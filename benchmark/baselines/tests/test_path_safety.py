from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.baselines import path_safety
from benchmark.baselines.path_safety import (
    ArtifactPathError,
    atomic_write_bytes,
    durable_mkdir,
)


class PathSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_recursive_mkdir_fsyncs_parent_for_every_new_component(self):
        target = self.root / "one" / "two" / "three"
        real_fsync = os.fsync
        with patch.object(path_safety.os, "fsync", wraps=real_fsync) as fsync:
            durable_mkdir(target, label="nested artifact directory")
        self.assertEqual(fsync.call_count, 3)
        self.assertTrue(target.is_dir())

    def test_atomic_write_fsyncs_file_and_parent_directory(self):
        destination = self.root / "nested" / "artifact.bin"
        real_fsync = os.fsync
        with patch.object(path_safety.os, "fsync", wraps=real_fsync) as fsync:
            atomic_write_bytes(destination, b"sealed", label="test artifact")
        self.assertGreaterEqual(fsync.call_count, 3)
        self.assertEqual(destination.read_bytes(), b"sealed")

    def test_atomic_write_rejects_symlink_ancestor_without_touching_target(self):
        outside = self.root / "outside"
        outside.mkdir()
        linked = self.root / "linked"
        linked.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ArtifactPathError, "symlink"):
            atomic_write_bytes(
                linked / "artifact.bin", b"forbidden", label="test artifact"
            )
        self.assertFalse((outside / "artifact.bin").exists())

    def test_atomic_write_rejects_intermediate_symlink_swap_before_open(self):
        root = self.root / "authorized"
        parent = root / "safe"
        nested = parent / "nested"
        outside = self.root / "outside-race"
        nested.mkdir(parents=True)
        outside.mkdir()
        original = parent / "nested-original"
        injected = False

        def swap(opened_path, descriptor):
            nonlocal injected
            del descriptor
            if not injected and opened_path == parent:
                nested.rename(original)
                nested.symlink_to(outside, target_is_directory=True)
                injected = True

        with (
            patch.object(path_safety, "_after_open_directory_component", swap),
            self.assertRaisesRegex(ArtifactPathError, "symlink|non-directory"),
        ):
            atomic_write_bytes(
                nested / "artifact.bin",
                b"forbidden",
                label="raced artifact",
                root=root,
            )
        self.assertTrue(injected)
        self.assertFalse((outside / "artifact.bin").exists())
        self.assertFalse((original / "artifact.bin").exists())

    def test_atomic_write_uses_pinned_parent_after_post_open_swap(self):
        root = self.root / "authorized-pinned"
        nested = root / "safe" / "nested"
        outside = self.root / "outside-pinned"
        nested.mkdir(parents=True)
        outside.mkdir()
        pinned = nested.with_name("pinned-parent")
        injected = False

        def swap(opened_path, descriptor):
            nonlocal injected
            del descriptor
            if not injected and opened_path == nested:
                nested.rename(pinned)
                nested.symlink_to(outside, target_is_directory=True)
                injected = True

        with patch.object(path_safety, "_after_open_directory_component", swap):
            atomic_write_bytes(
                nested / "artifact.bin",
                b"sealed",
                label="pinned artifact",
                root=root,
            )
        self.assertTrue(injected)
        self.assertFalse((outside / "artifact.bin").exists())
        self.assertEqual((pinned / "artifact.bin").read_bytes(), b"sealed")


if __name__ == "__main__":
    unittest.main()
