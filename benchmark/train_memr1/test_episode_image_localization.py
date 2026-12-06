#!/usr/bin/env python3

import os
import tempfile
import unittest

from episode_memory_env import localize_episode_turn_images


class EpisodeImageLocalizationTest(unittest.TestCase):
    def test_rewrites_frozen_old_cluster_path_without_mutating_source(self):
        with tempfile.TemporaryDirectory() as root:
            image_dir = os.path.join(root, "image", "demo")
            os.makedirs(image_dir)
            expected = os.path.join(image_dir, "D1_IMG_001.jpg")
            with open(expected, "wb") as handle:
                handle.write(b"image")
            old = "/old/cluster/project/data/image/demo/D1_IMG_001.jpg"
            turns = [{
                "image": {"path": old},
                "images": [{"path": old, "img_id": "D1:IMG_001"}],
            }]
            localized = localize_episode_turn_images(turns, root, "demo")
            self.assertEqual(localized[0]["image"]["path"], expected)
            self.assertEqual(localized[0]["images"][0]["path"], expected)
            self.assertEqual(turns[0]["image"]["path"], old)

    def test_missing_image_fails_instead_of_returning_blank_pixels(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "image", "demo"))
            turns = [{"images": [{
                "path": "/old/data/image/demo/missing.jpg"
            }]}]
            with self.assertRaises(FileNotFoundError):
                localize_episode_turn_images(turns, root, "demo")


if __name__ == "__main__":
    unittest.main()
