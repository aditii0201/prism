import unittest
from unittest import mock

import numpy as np

from prism.embed import Encoded
from prism.parse import Element


class _StubEmbedder:
    def encode(self, texts, **_):
        vecs = np.zeros((len(texts), 8), dtype=np.float32)
        for i, t in enumerate(texts):
            for j, c in enumerate(t[:8]):
                vecs[i, j] = (ord(c) % 32) / 32.0
            vecs[i, 7] = 1.0
        return Encoded(dense=vecs, lexical_weights=[{} for _ in texts])


class _StubReranker:
    def rerank(self, question, candidates, *, top_k):
        return candidates[:top_k]


def _fake_parse_pdf(path, *, export_figure_crops_to=None):
    long_text = " ".join(f"word{i}" for i in range(2000))
    return [
        Element(doc_id="doc.pdf::text::0", modality="text", text=long_text, page=1),
        Element(
            doc_id="doc.pdf::text::1",
            modality="text",
            text="revenue was 42 million dollars",
            page=2,
        ),
        Element(
            doc_id="doc.pdf::table::0",
            modality="table",
            text="| Q | Rev |\n|---|-----|\n| 4 | 42 |",
            page=2,
        ),
    ]


class PipelineIngestChunksTests(unittest.TestCase):
    def test_ingest_actually_chunks_long_text(self):
        with mock.patch("prism.pipeline.parse_pdf", _fake_parse_pdf), mock.patch(
            "prism.embed.BGEM3Embedder", _StubEmbedder
        ):
            from prism.pipeline import PrismPipeline

            p = PrismPipeline()
            fresh, already = p.ingest("doc.pdf", caption_figures=False)

            self.assertEqual(already, 0)
            self.assertGreater(fresh, 3)

            ids = [e.doc_id for e in p.index._elements]
            chunk_ids = [i for i in ids if "::chunk::" in i]
            self.assertGreater(len(chunk_ids), 0)
            self.assertIn("doc.pdf::text::1", ids)
            self.assertIn("doc.pdf::table::0", ids)

    def test_ingest_in_memory_reports_zero_already_present(self):
        with mock.patch("prism.pipeline.parse_pdf", _fake_parse_pdf), mock.patch(
            "prism.embed.BGEM3Embedder", _StubEmbedder
        ):
            from prism.pipeline import PrismPipeline

            p = PrismPipeline()
            _, already1 = p.ingest("doc.pdf", caption_figures=False)
            _, already2 = p.ingest("doc.pdf", caption_figures=False)
            self.assertEqual(already1, 0)
            self.assertEqual(already2, 0)

    def test_query_uses_reranker(self):
        with mock.patch("prism.pipeline.parse_pdf", _fake_parse_pdf), mock.patch(
            "prism.embed.BGEM3Embedder", _StubEmbedder
        ):
            from prism.pipeline import PrismPipeline

            p = PrismPipeline()
            p.ingest("doc.pdf", caption_figures=False)
            p._reranker = _StubReranker()

            results = p.query("revenue", k_each=5, k_retrieve=5, k_final=3)
            self.assertLessEqual(len(results), 3)
            self.assertTrue(all(isinstance(e, Element) for e, _ in results))


if __name__ == "__main__":
    unittest.main()
