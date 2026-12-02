from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from eval.gold_set import (
    GoldItem,
    NumericAnswer,
    iter_by_modality,
    load_gold_jsonl,
)


def _write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class LoadGoldJsonlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="prism_gold_"))

    def tearDown(self):
        for p in self.tmp.iterdir():
            p.unlink()
        self.tmp.rmdir()

    def test_valid_rows_parse(self):
        path = self.tmp / "gold.jsonl"
        _write(path, [
            {
                "id": "q1",
                "question": "Q1?",
                "answer": "42",
                "modality": "text",
                "gold_ids": ["doc.pdf::text::0"],
            },
            {
                "id": "q2",
                "question": "Q2?",
                "answer": "$42.5M",
                "modality": "table",
                "gold_ids": ["doc.pdf::table::0"],
                "numeric": {"value": 42.5, "tol_abs": 0.1, "unit": "M"},
            },
        ])
        items = load_gold_jsonl(path)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].modality, "text")
        self.assertEqual(items[1].numeric, NumericAnswer(value=42.5, tol_abs=0.1, unit="M"))

    def test_blank_and_comment_lines_skipped(self):
        path = self.tmp / "gold.jsonl"
        with open(path, "w") as f:
            f.write("# a comment\n\n")
            f.write(json.dumps({
                "id": "q1", "question": "?", "answer": "a",
                "modality": "text", "gold_ids": ["d::text::0"],
            }) + "\n")
            f.write("\n# trailing\n")
        items = load_gold_jsonl(path)
        self.assertEqual(len(items), 1)

    def test_missing_required_raises(self):
        path = self.tmp / "gold.jsonl"
        _write(path, [{"id": "q1", "question": "?", "modality": "text", "gold_ids": ["x"]}])
        with self.assertRaises(ValueError) as cm:
            load_gold_jsonl(path)
        self.assertIn("answer", str(cm.exception))

    def test_bad_modality_raises(self):
        path = self.tmp / "gold.jsonl"
        _write(path, [{
            "id": "q1", "question": "?", "answer": "a",
            "modality": "audio", "gold_ids": ["x"],
        }])
        with self.assertRaises(ValueError) as cm:
            load_gold_jsonl(path)
        self.assertIn("modality", str(cm.exception))

    def test_chunk_suffix_gold_id_rejected(self):
        path = self.tmp / "gold.jsonl"
        _write(path, [{
            "id": "q1", "question": "?", "answer": "a",
            "modality": "text", "gold_ids": ["doc.pdf::text::0::chunk::2"],
        }])
        with self.assertRaises(ValueError) as cm:
            load_gold_jsonl(path)
        self.assertIn("chunk", str(cm.exception))

    def test_empty_gold_ids_rejected(self):
        path = self.tmp / "gold.jsonl"
        _write(path, [{
            "id": "q1", "question": "?", "answer": "a",
            "modality": "text", "gold_ids": [],
        }])
        with self.assertRaises(ValueError):
            load_gold_jsonl(path)

    def test_duplicate_id_rejected(self):
        path = self.tmp / "gold.jsonl"
        row = {"id": "q1", "question": "?", "answer": "a",
               "modality": "text", "gold_ids": ["d::text::0"]}
        _write(path, [row, row])
        with self.assertRaises(ValueError) as cm:
            load_gold_jsonl(path)
        self.assertIn("duplicate", str(cm.exception))

    def test_numeric_without_value_rejected(self):
        path = self.tmp / "gold.jsonl"
        _write(path, [{
            "id": "q1", "question": "?", "answer": "a",
            "modality": "table", "gold_ids": ["d::table::0"],
            "numeric": {"tol_abs": 0.1},
        }])
        with self.assertRaises(ValueError):
            load_gold_jsonl(path)


class IterByModalityTests(unittest.TestCase):
    def test_groups_by_modality(self):
        items = [
            GoldItem(id="a", question="?", answer="a", modality="text", gold_ids=("x",)),
            GoldItem(id="b", question="?", answer="b", modality="table", gold_ids=("y",)),
            GoldItem(id="c", question="?", answer="c", modality="text", gold_ids=("z",)),
        ]
        grouped = iter_by_modality(items)
        self.assertEqual(set(grouped.keys()), {"text", "table"})
        self.assertEqual(len(grouped["text"]), 2)

    def test_empty_modalities_omitted(self):
        items = [GoldItem(id="a", question="?", answer="a", modality="text", gold_ids=("x",))]
        grouped = iter_by_modality(items)
        self.assertNotIn("figure", grouped)
        self.assertNotIn("table", grouped)


if __name__ == "__main__":
    unittest.main()
