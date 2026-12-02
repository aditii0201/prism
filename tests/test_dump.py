from __future__ import annotations

import unittest
from dataclasses import dataclass, field

from eval.dump import dump_result_row, dump_retrieved


@dataclass
class _Elem:
    doc_id: str
    text: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class _Answer:
    text: str
    contexts: list = field(default_factory=list)


class DumpRetrievedTests(unittest.TestCase):
    def test_preserves_parent_id(self):
        e = _Elem(
            doc_id="doc::text::0::chunk::2",
            meta={"parent_id": "doc::text::0", "chunk_ix": 2},
        )
        rows = dump_retrieved([(e, 0.85)])
        self.assertEqual(rows[0]["doc_id"], "doc::text::0::chunk::2")
        self.assertAlmostEqual(rows[0]["score"], 0.85)
        self.assertEqual(rows[0]["meta"]["parent_id"], "doc::text::0")
        self.assertEqual(rows[0]["meta"]["chunk_ix"], 2)

    def test_meta_copied_not_shared(self):
        e = _Elem(doc_id="d1", meta={"parent_id": "p1"})
        rows = dump_retrieved([(e, 0.5)])
        rows[0]["meta"]["mutated"] = True
        self.assertNotIn("mutated", e.meta)

    def test_score_cast_to_float(self):
        import numpy as np
        e = _Elem(doc_id="d1")
        rows = dump_retrieved([(e, np.float32(0.7))])
        self.assertIsInstance(rows[0]["score"], float)


class DumpResultRowTests(unittest.TestCase):
    def test_uses_answer_contexts_when_present(self):
        ctx = _Elem(doc_id="d1", text="ctx-from-ans")
        e = _Elem(doc_id="d1", text="ctx-from-retrieved")
        ans = _Answer(text="the answer", contexts=[ctx])
        row = dump_result_row("q1", "Q?", ans, [(e, 0.5)])
        self.assertEqual(row["id"], "q1")
        self.assertEqual(row["answer"], "the answer")
        self.assertEqual(row["contexts"], ["ctx-from-ans"])
        self.assertEqual(row["retrieved"][0]["doc_id"], "d1")

    def test_falls_back_to_retrieved_text_when_no_answer_contexts(self):
        e = _Elem(doc_id="d1", text="from-retrieved")
        ans = _Answer(text="answer", contexts=[])
        row = dump_result_row("q1", "Q?", ans, [(e, 0.5)])
        self.assertEqual(row["contexts"], ["from-retrieved"])

    def test_answer_can_be_plain_string(self):
        e = _Elem(doc_id="d1", text="ctx")
        row = dump_result_row("q1", "Q?", "just-a-string", [(e, 0.5)])
        self.assertEqual(row["answer"], "just-a-string")
        self.assertEqual(row["contexts"], ["ctx"])


if __name__ == "__main__":
    unittest.main()
