from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

from eval.generate_results import main


@dataclass
class _Elem:
    doc_id: str
    text: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class _Answer:
    text: str
    contexts: list = field(default_factory=list)


class GenerateResultsCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="prism_genres_"))
        self.gold = self.tmp / "gold.jsonl"
        self.out = self.tmp / "results.jsonl"
        self.gold.write_text(
            json.dumps({
                "id": "q1", "question": "text Q?", "answer": "alpha",
                "modality": "text", "gold_ids": ["doc::text::0"],
            }) + "\n"
            + json.dumps({
                "id": "q2", "question": "table Q?", "answer": "$42",
                "modality": "table", "gold_ids": ["doc::table::0"],
                "numeric": {"value": 42.0, "tol_abs": 0.5},
            }) + "\n"
        )

    def tearDown(self):
        for p in self.tmp.iterdir():
            p.unlink()
        self.tmp.rmdir()

    def test_writes_one_row_per_gold_item(self):
        elem = _Elem(
            doc_id="doc::text::0::chunk::0",
            text="alpha context",
            meta={"parent_id": "doc::text::0"},
        )
        fake_pipeline = mock.MagicMock()
        fake_pipeline.query.return_value = [(elem, 0.9)]

        def fake_answer(question, contexts, *, config=None, backend=None):
            return _Answer(text=f"answer-for-{question}", contexts=list(contexts))

        with mock.patch(
            "eval.generate_results.PrismPipeline", return_value=fake_pipeline
        ), mock.patch("eval.generate_results.generate_answer", side_effect=fake_answer):
            code = main([
                "--gold", str(self.gold),
                "--out", str(self.out),
                "--persist-dir", str(self.tmp / "chroma"),
            ])

        self.assertEqual(code, 0)
        rows = [
            json.loads(line)
            for line in self.out.read_text().splitlines()
            if line.strip()
        ]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["id"], "q1")
        self.assertEqual(rows[0]["answer"], "answer-for-text Q?")
        self.assertEqual(rows[0]["retrieved"][0]["doc_id"], "doc::text::0::chunk::0")
        self.assertEqual(
            rows[0]["retrieved"][0]["meta"]["parent_id"], "doc::text::0"
        )

    def test_config_overrides_flow_through(self):
        fake_pipeline = mock.MagicMock()
        fake_pipeline.query.return_value = []

        def fake_answer(question, contexts, *, config=None, backend=None):
            return _Answer(text="x", contexts=[])

        with mock.patch(
            "eval.generate_results.PrismPipeline"
        ) as pipeline_cls, mock.patch(
            "eval.generate_results.generate_answer", side_effect=fake_answer
        ):
            pipeline_cls.return_value = fake_pipeline
            main([
                "--gold", str(self.gold),
                "--out", str(self.out),
                "--persist-dir", str(self.tmp / "chroma"),
                "--backend", "openai",
                "--k-final", "7",
            ])
            _, kwargs = pipeline_cls.call_args
            cfg = kwargs["config"]
            self.assertEqual(cfg.generation_backend, "openai")
            self.assertEqual(cfg.k_final, 7)


if __name__ == "__main__":
    unittest.main()
