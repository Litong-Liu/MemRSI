from __future__ import annotations

import importlib.util
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path

from benchmark.baselines.images import prepare_local_image
from benchmark.baselines.schema import (
    GenerationOptions,
    GenerationResult,
    LocalImageContent,
    Message,
    TextContent,
    validate_messages,
)


class SchemaTests(unittest.TestCase):
    def test_message_schema_and_portable_validation(self) -> None:
        turns = validate_messages(
            [
                Message.text("system", "Be concise."),
                Message("user", [TextContent("question"), LocalImageContent("x.jpg")]),
            ]
        )
        self.assertEqual(turns[1].content[1].path, Path("x.jpg"))

    def test_images_are_restricted_to_user_messages(self) -> None:
        with self.assertRaisesRegex(ValueError, "only allowed in user"):
            validate_messages(
                [
                    Message("assistant", LocalImageContent("x.jpg")),
                    Message.text("user", "question"),
                ]
            )

    def test_chat_must_end_in_user_turn(self) -> None:
        with self.assertRaisesRegex(ValueError, "final message"):
            validate_messages([Message.text("assistant", "answer")])

    def test_generation_options_validate_limits(self) -> None:
        with self.assertRaises(ValueError):
            GenerationOptions(max_output_tokens=0)
        with self.assertRaises(ValueError):
            GenerationOptions(top_p=1.1)
        with self.assertRaises(ValueError):
            GenerationOptions(seed=-1)

    def test_empty_image_path_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LocalImageContent("")

    def test_generation_result_has_only_public_persisted_fields(self) -> None:
        self.assertEqual(
            [item.name for item in fields(GenerationResult)],
            [
                "text",
                "usage",
                "stop_reason",
                "resolved_model_id",
                "latency",
                "attempts",
            ],
        )

    def test_empty_public_generation_is_phase_valid_transport_data(self) -> None:
        result = GenerationResult(text="", resolved_model_id="fixture://model")
        self.assertEqual(result.text, "")


class ImageTests(unittest.TestCase):
    def test_missing_image_is_strict_by_default(self) -> None:
        with self.assertRaises(FileNotFoundError):
            prepare_local_image("/definitely/not/present/image.png")

    def test_missing_image_can_be_explicitly_non_strict(self) -> None:
        result = prepare_local_image(
            "/definitely/not/present/image.png", strict_missing=False
        )
        self.assertIsNone(result)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is not installed")
    def test_rgb_jpeg_normalization_and_pixel_limit(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rgba.png"
            Image.new("RGBA", (3, 2), (10, 20, 30, 127)).save(source)
            prepared = prepare_local_image(source, max_pixels=6)
            assert prepared is not None
            self.assertEqual((prepared.width, prepared.height), (3, 2))
            self.assertTrue(prepared.jpeg_bytes.startswith(b"\xff\xd8"))
            with prepared.to_pil() as normalized:
                self.assertEqual(normalized.mode, "RGB")
            downsampled = prepare_local_image(source, max_pixels=5)
            assert downsampled is not None
            self.assertLessEqual(downsampled.width * downsampled.height, 5)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is not installed")
    def test_image_above_benchmark_cap_is_downsampled(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "large.png"
            Image.new("RGB", (1200, 1000), (10, 20, 30)).save(source)
            prepared = prepare_local_image(source)
            assert prepared is not None
            self.assertLessEqual(prepared.width * prepared.height, 1_003_520)
            self.assertGreater(prepared.width, prepared.height)


if __name__ == "__main__":
    unittest.main()
