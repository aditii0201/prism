from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

import numpy as np

from prism.config import PrismConfig, _parse_bool
from prism.parse import Element
from prism.timing import TimingRecorder


class _StubEmbedder:
    class Enc:
        def __init__(self, dense):
            self.dense = dense

    def encode(self, texts, **kwargs):
        vecs = []
        for t in texts:
            v = np.zeros(8, dtype=np.float32)
            for i, c in enumerate(t[:8]):
                v[i] = (ord(c) % 32) / 32
            v[7] = 1.0
            vecs.append(v)
        return self.Enc(np.array(vecs))


def _text_elem(doc_id, text, page=None):
    return Element(doc_id=doc_id, modality="text", text=text, page=page)


class ConfigNewFieldsTests(unittest.TestCase):
    def test_defaults(self):
        cfg = PrismConfig()
        self.assertEqual(cfg.retrieval_mode, "hybrid")
        self.assertTrue(cfg.use_reranker)
        self.assertEqual(cfg.rrf_k, 60)

    def test_env_reads_new_fields(self):
        with mock.patch.dict(os.environ, {
            "PRISM_RETRIEVAL_MODE": "dense",
            "PRISM_USE_RERANKER": "false",
            "PRISM_RRF_K": "42",
        }, clear=False):
            cfg = PrismConfig.from_env()
        self.assertEqual(cfg.retrieval_mode, "dense")
        self.assertFalse(cfg.use_reranker)
        self.assertEqual(cfg.rrf_k, 42)

    def test_parse_bool_variants(self):
        self.assertTrue(_parse_bool("1", False))
        self.assertTrue(_parse_bool("TRUE", False))
        self.assertTrue(_parse_bool("yes", False))
        self.assertFalse(_parse_bool("0", True))
        self.assertFalse(_parse_bool("no", True))
        self.assertTrue(_parse_bool(None, True))


class IndexModesTests(unittest.TestCase):
    def _build(self):
        from prism.index import HybridIndex

        idx = HybridIndex(_StubEmbedder(), persist_dir=None)
        idx.build([
            _text_elem("d::text::0", "alpha beta gamma"),
            _text_elem("d::text::1", "revenue was 42 million"),
            _text_elem("d::text::2", "another totally different topic"),
        ])
        return idx

    def test_dense_only_returns_k_final(self):
        idx = self._build()
        results = idx.search("revenue", mode="dense", k_final=2)
        self.assertEqual(len(results), 2)
        for e, s in results:
            self.assertIsInstance(e, Element)
            self.assertIsInstance(s, float)

    def test_sparse_only_surfaces_bm25_match(self):
        idx = self._build()
        results = idx.search("revenue", mode="sparse", k_final=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][0].doc_id, "d::text::1")

    def test_hybrid_with_custom_rrf_k(self):
        idx = self._build()
        results = idx.search("revenue", mode="hybrid", rrf_k=30, k_each=3, k_final=2)
        self.assertEqual(len(results), 2)

    def test_unknown_mode_raises(self):
        idx = self._build()
        with self.assertRaises(ValueError):
            idx.search("revenue", mode="unknown")


class PipelineNoRerankerTests(unittest.TestCase):
    def test_query_skips_reranker_when_disabled(self):
        from rank_bm25 import BM25Okapi

        from prism.pipeline import PrismPipeline

        with mock.patch("prism.embed.BGEM3Embedder", _StubEmbedder):
            p = PrismPipeline(persist_dir=None)

        p.index._elements = [
            _text_elem("d::text::0", "alpha"),
            _text_elem("d::text::1", "revenue"),
        ]
        enc = p.embedder.encode([e.text for e in p.index._elements])
        p.index._dense = enc.dense
        p.index._bm25 = BM25Okapi(
            [e.text.lower().split() for e in p.index._elements]
        )

        results = p.query("revenue", use_reranker=False, k_final=1)
        self.assertEqual(len(results), 1)
        self.assertIsNone(p._reranker)


class TimingTests(unittest.TestCase):
    def test_summary_computes_n_mean_p50_p95(self):
        rec = TimingRecorder()
        for ms in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]:
            rec.record("retrieve", ms)
        s = rec.summary()["retrieve"]
        self.assertEqual(s["n"], 10)
        self.assertAlmostEqual(s["mean_ms"], 5.5)
        self.assertAlmostEqual(s["p50_ms"], 5.5)
        self.assertAlmostEqual(s["p95_ms"], 10.0)

    def test_time_context_records_positive_ms(self):
        rec = TimingRecorder()
        with rec.time("sleep"):
            time.sleep(0.001)
        s = rec.summary()["sleep"]
        self.assertEqual(s["n"], 1)
        self.assertGreater(s["mean_ms"], 0.0)

    def test_empty_stage_gives_zeros(self):
        rec = TimingRecorder()
        rec.stages["empty"] = []
        s = rec.summary()["empty"]
        self.assertEqual(s["n"], 0)
        self.assertEqual(s["mean_ms"], 0.0)


@dataclass
class _AblAns:
    text: str
    contexts: list = field(default_factory=list)


class AblationsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="prism_abl_"))
        self.gold = self.tmp / "gold.jsonl"
        self.gold.write_text(json.dumps({
            "id": "q1", "question": "?", "answer": "a",
            "modality": "text", "gold_ids": ["doc::text::0"],
        }) + "\n")
        self.cfg_file = self.tmp / "configs.json"
        self.cfg_file.write_text(json.dumps([
            {"name": "hybrid", "overrides": {"retrieval_mode": "hybrid"}},
            {"name": "dense", "overrides": {"retrieval_mode": "dense"}},
        ]))
        self.out_dir = self.tmp / "out"

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_apply_overrides_accepts_known_keys(self):
        from eval.ablations import _apply_overrides

        cfg = _apply_overrides(PrismConfig(), {"retrieval_mode": "dense", "rrf_k": 100})
        self.assertEqual(cfg.retrieval_mode, "dense")
        self.assertEqual(cfg.rrf_k, 100)

    def test_apply_overrides_rejects_unknown_key(self):
        from eval.ablations import _apply_overrides

        with self.assertRaises(ValueError):
            _apply_overrides(PrismConfig(), {"nonsense": 1})

    def test_colpali_overrides_reject_hybrid_only_keys(self):
        from eval.ablations import _validate_colpali_overrides

        entry = {
            "name": "colpali_bad",
            "retriever": "colpali",
            "overrides": {"use_reranker": False, "rrf_k": 30, "k_final": 3},
        }
        with self.assertRaises(ValueError) as ctx:
            _validate_colpali_overrides(entry)
        msg = str(ctx.exception)
        self.assertIn("use_reranker", msg)
        self.assertIn("rrf_k", msg)
        self.assertIn("ignores:", msg)
        ignored_section = msg.split("ignores:")[1].split(".")[0]
        self.assertNotIn("k_final", ignored_section)

    def test_colpali_overrides_accepts_allowed_keys(self):
        from eval.ablations import _validate_colpali_overrides

        entry = {
            "name": "colpali_ok",
            "retriever": "colpali",
            "overrides": {"k_final": 3, "generation_backend": "stub"},
        }
        _validate_colpali_overrides(entry)

    def test_sweep_writes_one_jsonl_per_config(self):
        from eval.ablations import main

        elem = _text_elem("doc::text::0::chunk::0", "ctx")
        elem.meta["parent_id"] = "doc::text::0"
        fake_pipeline = mock.MagicMock()
        fake_pipeline.query.return_value = [(elem, 0.9)]
        fake_pipeline.timings = TimingRecorder()
        fake_pipeline.reset_timings.side_effect = lambda: setattr(
            fake_pipeline, "timings", TimingRecorder()
        )

        def fake_ans(q, contexts, *, config=None, backend=None):
            return _AblAns(text=f"ans-{config.retrieval_mode}", contexts=list(contexts))

        with mock.patch(
            "eval.ablations.PrismPipeline", return_value=fake_pipeline
        ), mock.patch("eval.ablations.generate_answer", side_effect=fake_ans):
            code = main([
                "--gold", str(self.gold),
                "--config", str(self.cfg_file),
                "--persist-dir", str(self.tmp / "chroma"),
                "--out-dir", str(self.out_dir),
            ])
        self.assertEqual(code, 0)
        files = sorted(p.name for p in self.out_dir.iterdir())
        self.assertEqual(
            files,
            [
                "comparison.json",
                "comparison.md",
                "dense.jsonl",
                "dense.timings.json",
                "hybrid.jsonl",
                "hybrid.timings.json",
            ],
        )
        dense_row = json.loads((self.out_dir / "dense.jsonl").read_text().strip())
        self.assertEqual(dense_row["answer"], "ans-dense")
        self.assertEqual(dense_row["question"], "?")
        comparison = json.loads((self.out_dir / "comparison.json").read_text())
        self.assertEqual(
            sorted(r["config"] for r in comparison), ["dense", "hybrid"]
        )
        md = (self.out_dir / "comparison.md").read_text()
        self.assertIn("hybrid", md)
        self.assertIn("dense", md)


class PipelineModeIntegrationTests(unittest.TestCase):
    def _build_pipeline(self):
        from rank_bm25 import BM25Okapi

        from prism.pipeline import PrismPipeline

        with mock.patch("prism.embed.BGEM3Embedder", _StubEmbedder):
            p = PrismPipeline(persist_dir=None)

        p.index._elements = [
            _text_elem("d::text::0", "revenue was strong Q4 report"),
            _text_elem("d::text::1", "zzzzzzzz totally unrelated subject entirely"),
            _text_elem("d::text::2", "aaaaaaaa growth accelerated across revenue lines"),
            _text_elem("d::text::3", "yyyyyyyy misc noise data unrelated content"),
            _text_elem("d::text::4", "revenue projections declined"),
        ]
        enc = p.embedder.encode([e.text for e in p.index._elements])
        p.index._dense = enc.dense
        p.index._bm25 = BM25Okapi(
            [e.text.lower().split() for e in p.index._elements]
        )
        return p

    def test_dense_and_sparse_modes_produce_different_top1(self):
        p = self._build_pipeline()
        dense_top = p.query("revenue", mode="dense", use_reranker=False, k_final=1)
        sparse_top = p.query("revenue", mode="sparse", use_reranker=False, k_final=1)
        self.assertNotEqual(dense_top[0][0].doc_id, sparse_top[0][0].doc_id)

    def test_query_populates_timings(self):
        p = self._build_pipeline()
        p.reset_timings()
        p.query("revenue", mode="dense", use_reranker=False, k_final=2)
        self.assertIn("retrieve", p.timings.stages)
        self.assertGreater(len(p.timings.stages["retrieve"]), 0)



if __name__ == "__main__":
    unittest.main()
