import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class CaptionCacheKeyTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="prism_caption_test_")
        self.img_path = Path(self.tmpdir) / "figure.png"
        self.img_path.write_bytes(b"\x89PNG\r\n\x1a\nfake image bytes for testing")

        self._patchers = [
            mock.patch.dict(
                os.environ,
                {"PRISM_CAPTION_CACHE": self.tmpdir},
                clear=False,
            ),
        ]
        for p in self._patchers:
            p.start()

        import importlib
        import prism.caption as _caption

        importlib.reload(_caption)
        self.caption_mod = _caption

    def tearDown(self):
        import shutil

        for p in self._patchers:
            p.stop()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _key(self, backend: str) -> str:
        return self.caption_mod._cache_key(
            self.img_path, backend, self.caption_mod._model_tag(backend)
        )

    def test_stub_backend_writes_empty_and_cached(self):
        with mock.patch.dict(os.environ, {"PRISM_CAPTION_BACKEND": "stub"}):
            result = self.caption_mod.caption_image(self.img_path)
        self.assertEqual(result, "")

        cache_file = Path(self.tmpdir) / f"{self._key('stub')}.txt"
        self.assertTrue(cache_file.exists())
        self.assertEqual(cache_file.read_text(encoding="utf-8"), "")

    def test_stub_cache_does_not_poison_qwen2vl(self):
        with mock.patch.dict(os.environ, {"PRISM_CAPTION_BACKEND": "stub"}):
            self.caption_mod.caption_image(self.img_path)

        stub_key = self._key("stub")
        qwen_key = self._key("qwen2vl")
        self.assertNotEqual(stub_key, qwen_key)

        stub_cache = Path(self.tmpdir) / f"{stub_key}.txt"
        qwen_cache = Path(self.tmpdir) / f"{qwen_key}.txt"
        self.assertTrue(stub_cache.exists())
        self.assertFalse(qwen_cache.exists())

    def test_model_tag_differences_change_key(self):
        with mock.patch.dict(
            os.environ,
            {"PRISM_QWEN_VL_MODEL": "Qwen/Qwen2-VL-2B-Instruct"},
        ):
            key_a = self.caption_mod._cache_key(
                self.img_path, "qwen2vl", "Qwen/Qwen2-VL-2B-Instruct"
            )
        key_b = self.caption_mod._cache_key(
            self.img_path, "qwen2vl", "Qwen/Qwen2-VL-7B-Instruct"
        )
        self.assertNotEqual(key_a, key_b)

    def test_unknown_backend_raises(self):
        with mock.patch.dict(os.environ, {"PRISM_CAPTION_BACKEND": "totally-fake"}):
            with self.assertRaises(ValueError):
                self.caption_mod.caption_image(self.img_path)


if __name__ == "__main__":
    unittest.main()
