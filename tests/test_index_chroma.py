import shutil
import tempfile
import unittest

import numpy as np

from prism.embed import Encoded
from prism.parse import Element

try:
    import chromadb  # noqa: F401
    HAS_CHROMA = True
except ImportError:
    HAS_CHROMA = False


class _StubEmbedder:
    def encode(self, texts):
        vecs = np.zeros((len(texts), 8), dtype=np.float32)
        for i, t in enumerate(texts):
            for j, c in enumerate(t[:8]):
                vecs[i, j] = (ord(c) % 32) / 32.0
            vecs[i, 7] = 1.0
        return Encoded(dense=vecs, lexical_weights=[{} for _ in texts])


def _sample_elements() -> list[Element]:
    return [
        Element(doc_id="d::text::0", modality="text", text="alpha beta gamma", page=1),
        Element(doc_id="d::text::1", modality="text", text="revenue was 42 million dollars", page=2),
        Element(doc_id="d::table::0", modality="table",
                text="| Q | Rev |\n|---|-----|\n| 4 | 42 |", page=2,
                meta={"parent_id": "d::table::0"}),
    ]


def _sample_elements_with_arbitrary_meta() -> list[Element]:
    return [
        Element(
            doc_id="d::text::0::chunk::0",
            modality="text",
            text="alpha beta gamma",
            page=1,
            meta={
                "parent_id": "d::text::0",
                "chunk_ix": 0,
                "section_title": "Introduction",
                "caption_source": "qwen2vl",
                "chunk_of_n": 3,
                "should_drop_none": None,
                "should_drop_dict": {"nested": True},
            },
        ),
    ]


class HybridIndexInMemoryTests(unittest.TestCase):
    def test_build_and_search_no_persistence(self):
        from prism.index import HybridIndex
        ix = HybridIndex(_StubEmbedder())
        ix.build(_sample_elements())
        results = ix.search("revenue", k_each=3, k_final=2)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(isinstance(e, Element) for e, _ in results))

    def test_empty_elements_raises(self):
        from prism.index import HybridIndex
        ix = HybridIndex(_StubEmbedder())
        empty = [Element(doc_id="x", modality="text", text="  ")]
        with self.assertRaises(ValueError):
            ix.build(empty)

    def test_upsert_without_persist_dir_raises(self):
        from prism.index import HybridIndex
        ix = HybridIndex(_StubEmbedder())
        with self.assertRaises(RuntimeError):
            ix.upsert(_sample_elements())

    def test_search_on_empty_index_returns_empty_list(self):
        from prism.index import HybridIndex
        ix = HybridIndex(_StubEmbedder())
        self.assertEqual(ix.search("anything"), [])
        self.assertEqual(ix.search("anything", mode="dense"), [])
        self.assertEqual(ix.search("anything", mode="sparse"), [])


@unittest.skipUnless(HAS_CHROMA, "chromadb not installed")
class HybridIndexChromaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="prism_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _open(self, name: str):
        from prism.index import HybridIndex
        return HybridIndex(_StubEmbedder(), persist_dir=self.tmp, collection_name=name)

    def test_build_persist_reload_produces_same_ranking(self):
        ix = self._open("prism_t1")
        ix.build(_sample_elements())
        r1 = [e.doc_id for e, _ in ix.search("revenue", k_each=3, k_final=2)]

        ix2 = self._open("prism_t1")
        r2 = [e.doc_id for e, _ in ix2.search("revenue", k_each=3, k_final=2)]

        self.assertEqual(r1, r2)
        self.assertEqual(len(ix2._elements), 3)

    def test_existing_ids_and_idempotent_upsert(self):
        ix = self._open("prism_t2")
        ix.build(_sample_elements())

        got = set(ix.existing_ids(["d::text::0", "d::text::99"]))
        self.assertEqual(got, {"d::text::0"})

        before = len(ix._elements)
        ix.upsert(_sample_elements())
        self.assertEqual(len(ix._elements), before)

    def test_metadata_survives_roundtrip(self):
        ix = self._open("prism_t3")
        ix.build(_sample_elements())

        ix2 = self._open("prism_t3")
        by_id = {e.doc_id: e for e in ix2._elements}
        self.assertEqual(by_id["d::table::0"].modality, "table")
        self.assertEqual(by_id["d::table::0"].page, 2)
        self.assertEqual(by_id["d::text::0"].modality, "text")
        self.assertEqual(by_id["d::text::0"].page, 1)

    def test_arbitrary_scalar_meta_roundtrips(self):
        ix = self._open("prism_t4")
        ix.build(_sample_elements_with_arbitrary_meta())

        ix2 = self._open("prism_t4")
        loaded = ix2._elements[0]

        self.assertEqual(loaded.meta["parent_id"], "d::text::0")
        self.assertEqual(loaded.meta["chunk_ix"], 0)
        self.assertEqual(loaded.meta["section_title"], "Introduction")
        self.assertEqual(loaded.meta["caption_source"], "qwen2vl")
        self.assertEqual(loaded.meta["chunk_of_n"], 3)
        self.assertNotIn("should_drop_none", loaded.meta)
        self.assertNotIn("should_drop_dict", loaded.meta)
        self.assertNotIn("modality", loaded.meta)
        self.assertNotIn("page", loaded.meta)


class HybridIndexHttpModeTests(unittest.TestCase):
    def _install_fake_chromadb(self):
        import sys
        from types import SimpleNamespace
        from unittest import mock

        records: list[tuple[str, dict]] = []

        class _FakeCollection:
            def get(self, ids=None, include=None):
                return {
                    "ids": [],
                    "documents": [],
                    "metadatas": [],
                    "embeddings": [],
                }

            def upsert(self, **kwargs):
                pass

            def delete(self, **kwargs):
                pass

        collection = _FakeCollection()

        class _FakeClient:
            def __init__(self, kind: str, **kwargs):
                records.append((kind, kwargs))
                self._collection = collection

            def get_or_create_collection(self, name, metadata=None):
                return self._collection

        fake_module = SimpleNamespace(
            HttpClient=lambda **kwargs: _FakeClient("http", **kwargs),
            PersistentClient=lambda path=None: _FakeClient("persistent", path=path),
        )
        patcher = mock.patch.dict(sys.modules, {"chromadb": fake_module})
        patcher.start()
        self.addCleanup(patcher.stop)
        return records

    def _clean_env(self):
        import os
        from unittest import mock

        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for key in ("PRISM_CHROMA_MODE", "PRISM_CHROMA_HOST", "PRISM_CHROMA_PORT"):
            os.environ.pop(key, None)

    def test_http_mode_uses_httpclient_with_default_host_port(self):
        records = self._install_fake_chromadb()
        self._clean_env()
        from prism.index import HybridIndex

        HybridIndex(_StubEmbedder(), chroma_mode="http")

        self.assertEqual(len(records), 1)
        kind, kwargs = records[0]
        self.assertEqual(kind, "http")
        self.assertEqual(kwargs, {"host": "localhost", "port": 8001})

    def test_http_mode_reads_host_port_from_env(self):
        import os
        from unittest import mock

        records = self._install_fake_chromadb()
        self._clean_env()
        with mock.patch.dict(
            os.environ,
            {
                "PRISM_CHROMA_MODE": "http",
                "PRISM_CHROMA_HOST": "chroma.internal",
                "PRISM_CHROMA_PORT": "9000",
            },
        ):
            from prism.index import HybridIndex

            HybridIndex(_StubEmbedder())

        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0], ("http", {"host": "chroma.internal", "port": 9000})
        )

    def test_unknown_chroma_mode_raises_at_init(self):
        self._install_fake_chromadb()
        self._clean_env()
        from prism.index import HybridIndex

        with self.assertRaises(ValueError):
            HybridIndex(_StubEmbedder(), chroma_mode="fabricated")

    def test_persistent_mode_without_persist_dir_raises(self):
        self._install_fake_chromadb()
        self._clean_env()
        from prism.index import HybridIndex

        with self.assertRaises(ValueError) as ctx:
            HybridIndex(_StubEmbedder(), chroma_mode="persistent")
        self.assertIn("persist_dir", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
