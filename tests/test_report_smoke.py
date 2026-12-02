from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from eval.gold_set import load_gold_jsonl
from eval.report import (
    ModalitySummary,
    load_results_jsonl,
    main,
    summarise_by_modality,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _gold_rows() -> list[dict]:
    return [
        {
            "id": "q1", "question": "text Q?", "answer": "alpha",
            "modality": "text", "gold_ids": ["doc.pdf::text::0"],
        },
        {
            "id": "q2", "question": "table Q?", "answer": "42.5",
            "modality": "table", "gold_ids": ["doc.pdf::table::0"],
            "numeric": {"value": 42.5, "tol_abs": 0.1},
        },
        {
            "id": "q3", "question": "figure Q?", "answer": "up-and-to-the-right",
            "modality": "figure", "gold_ids": ["doc.pdf::figure::0"],
        },
    ]


def _results_rows() -> list[dict]:
    return [
        {
            "id": "q1", "answer": "alpha here",
            "contexts": ["alpha appears in section 1"],
            "retrieved": [
                {"doc_id": "doc.pdf::text::0::chunk::0",
                 "meta": {"parent_id": "doc.pdf::text::0"}},
            ],
        },
        {
            "id": "q2", "answer": "revenue was $42.5M",
            "contexts": ["| Q4 | 42.5 |"],
            "retrieved": [{"doc_id": "doc.pdf::table::0", "meta": {}}],
        },
        {
            "id": "q3", "answer": "trend rises",
            "contexts": ["chart shows growth"],
            "retrieved": [{"doc_id": "doc.pdf::figure::99", "meta": {}}],
        },
    ]


class ReportSmokeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="prism_report_"))
        self.gold_path = self.tmp / "gold.jsonl"
        self.results_path = self.tmp / "results.jsonl"
        _write_jsonl(self.gold_path, _gold_rows())
        _write_jsonl(self.results_path, _results_rows())

    def tearDown(self):
        for p in self.tmp.iterdir():
            p.unlink()
        self.tmp.rmdir()

    def test_load_results(self):
        results = load_results_jsonl(self.results_path)
        self.assertEqual(set(results.keys()), {"q1", "q2", "q3"})
        self.assertEqual(results["q2"].answer, "revenue was $42.5M")

    def test_summarise_by_modality(self):
        gold = load_gold_jsonl(self.gold_path)
        results = load_results_jsonl(self.results_path)
        summaries = summarise_by_modality(gold, results)
        self.assertEqual([s.modality for s in summaries], ["figure", "table", "text"])
        by_mod = {s.modality: s for s in summaries}
        self.assertEqual(by_mod["text"].hit_at_k, 1.0)
        self.assertEqual(by_mod["table"].hit_at_k, 1.0)
        self.assertAlmostEqual(by_mod["table"].numeric_accuracy, 1.0)
        self.assertEqual(by_mod["figure"].hit_at_k, 0.0)

    def test_main_prints_table(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([
                "--gold", str(self.gold_path),
                "--results", str(self.results_path),
            ])
        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("modality", out)
        self.assertIn("text", out)
        self.assertIn("table", out)
        self.assertIn("figure", out)
        self.assertIn("overall recall@k", out)

    def test_main_with_judge_labels(self):
        judge_path = self.tmp / "judge.jsonl"
        human_path = self.tmp / "human.jsonl"
        _write_jsonl(judge_path, [{"id": "q1", "label": 1}, {"id": "q2", "label": 0}])
        _write_jsonl(human_path, [{"id": "q1", "label": 1}, {"id": "q2", "label": 1}])
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([
                "--gold", str(self.gold_path),
                "--results", str(self.results_path),
                "--judge-labels", str(judge_path),
                "--human-labels", str(human_path),
            ])
        self.assertEqual(code, 0)
        self.assertIn("judge-vs-human", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
