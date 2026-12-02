from __future__ import annotations

import unittest
from dataclasses import dataclass, field

from eval.gold_set import GoldItem
from eval.retrieval import (
    covered_gold_ids,
    hit_at_k,
    per_modality_retrieval,
    recall_at_k,
)


@dataclass
class _Elem:
    doc_id: str
    meta: dict = field(default_factory=dict)


class SubChunkMatchTests(unittest.TestCase):
    def test_direct_doc_id_match(self):
        gold = ("doc.pdf::table::0",)
        retrieved = [_Elem(doc_id="doc.pdf::table::0")]
        self.assertEqual(covered_gold_ids(gold, retrieved), {"doc.pdf::table::0"})

    def test_parent_id_match_via_meta(self):
        gold = ("doc.pdf::text::5",)
        retrieved = [
            _Elem(doc_id="doc.pdf::text::5::chunk::2", meta={"parent_id": "doc.pdf::text::5"}),
        ]
        self.assertEqual(covered_gold_ids(gold, retrieved), {"doc.pdf::text::5"})

    def test_multiple_subchunks_count_once(self):
        gold = ("doc.pdf::text::5",)
        retrieved = [
            _Elem(doc_id="doc.pdf::text::5::chunk::0", meta={"parent_id": "doc.pdf::text::5"}),
            _Elem(doc_id="doc.pdf::text::5::chunk::1", meta={"parent_id": "doc.pdf::text::5"}),
            _Elem(doc_id="doc.pdf::text::5::chunk::2", meta={"parent_id": "doc.pdf::text::5"}),
        ]
        self.assertEqual(recall_at_k(gold, retrieved), 1.0)
        self.assertEqual(hit_at_k(gold, retrieved), 1)

    def test_no_match(self):
        gold = ("doc.pdf::text::0",)
        retrieved = [_Elem(doc_id="doc.pdf::text::9")]
        self.assertEqual(recall_at_k(gold, retrieved), 0.0)
        self.assertEqual(hit_at_k(gold, retrieved), 0)

    def test_dict_duck_typing(self):
        gold = ("doc.pdf::table::0",)
        retrieved = [{"doc_id": "doc.pdf::table::0::chunk::0",
                      "meta": {"parent_id": "doc.pdf::table::0"}}]
        self.assertEqual(hit_at_k(gold, retrieved), 1)

    def test_empty_gold_ids_returns_zero(self):
        self.assertEqual(recall_at_k((), [_Elem(doc_id="x")]), 0.0)

    def test_partial_recall(self):
        gold = ("d::text::0", "d::text::1", "d::text::2")
        retrieved = [_Elem(doc_id="d::text::0"), _Elem(doc_id="d::text::1")]
        self.assertAlmostEqual(recall_at_k(gold, retrieved), 2 / 3)


class PerModalityRetrievalTests(unittest.TestCase):
    def test_sorted_by_modality(self):
        pairs = [
            (GoldItem(id="a", question="?", answer="a", modality="text", gold_ids=("x",)),
             [_Elem(doc_id="x")]),
            (GoldItem(id="b", question="?", answer="b", modality="table", gold_ids=("y",)),
             [_Elem(doc_id="y")]),
            (GoldItem(id="c", question="?", answer="c", modality="figure", gold_ids=("z",)),
             [_Elem(doc_id="nope")]),
        ]
        scores = per_modality_retrieval(pairs)
        self.assertEqual([s.modality for s in scores], ["figure", "table", "text"])
        by_mod = {s.modality: s for s in scores}
        self.assertEqual(by_mod["figure"].hit_at_k, 0.0)
        self.assertEqual(by_mod["table"].hit_at_k, 1.0)
        self.assertEqual(by_mod["text"].n, 1)


if __name__ == "__main__":
    unittest.main()
