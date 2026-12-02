from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

from prism.config import PrismConfig


class PrismConfigDefaultsTests(unittest.TestCase):
    def test_defaults_are_frozen(self) -> None:
        cfg = PrismConfig()
        with self.assertRaises(Exception):
            cfg.k_final = 99

    def test_default_types(self) -> None:
        cfg = PrismConfig()
        self.assertIsInstance(cfg.persist_dir, Path)
        self.assertIsInstance(cfg.figure_crops_dir, Path)
        self.assertIsInstance(cfg.caption_cache_dir, Path)
        self.assertIsInstance(cfg.k_each, int)
        self.assertIsInstance(cfg.min_rerank_score, float)


class PrismConfigFromEnvTests(unittest.TestCase):
    def test_no_env_matches_defaults(self) -> None:
        prism_keys = [k for k in os.environ if k.startswith("PRISM_")]
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in prism_keys:
                os.environ.pop(k, None)
            self.assertEqual(PrismConfig.from_env(), PrismConfig())

    def test_env_overrides_paths_and_numbers(self) -> None:
        overrides = {
            "PRISM_PERSIST_DIR": "/tmp/x-persist",
            "PRISM_FIGURE_CROPS_DIR": "/tmp/x-figs",
            "PRISM_COLLECTION_NAME": "alt_coll",
            "PRISM_K_FINAL": "9",
            "PRISM_MIN_RERANK_SCORE": "0.25",
            "PRISM_GENERATION_BACKEND": "anthropic",
            "PRISM_GENERATION_MODEL": "claude-sonnet-4-6",
        }
        with mock.patch.dict(os.environ, overrides, clear=False):
            cfg = PrismConfig.from_env()
        self.assertEqual(cfg.persist_dir, Path("/tmp/x-persist"))
        self.assertEqual(cfg.figure_crops_dir, Path("/tmp/x-figs"))
        self.assertEqual(cfg.collection_name, "alt_coll")
        self.assertEqual(cfg.k_final, 9)
        self.assertAlmostEqual(cfg.min_rerank_score, 0.25)
        self.assertEqual(cfg.generation_backend, "anthropic")
        self.assertEqual(cfg.generation_model, "claude-sonnet-4-6")

    def test_env_bad_number_raises(self) -> None:
        with mock.patch.dict(os.environ, {"PRISM_K_FINAL": "not-a-number"}, clear=False):
            with self.assertRaises(ValueError):
                PrismConfig.from_env()


if __name__ == "__main__":
    unittest.main(verbosity=2)
