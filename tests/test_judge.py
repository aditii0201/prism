from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval.gold_set import GoldItem
from eval.judge import (
    agreement_report,
    cohen_kappa,
    judge_all,
    judge_correctness,
    load_labels,
    save_labels,
)


def _item(id_: str = "q1", answer: str = "42") -> GoldItem:
    return GoldItem(id=id_, question="Q?", answer=answer, modality="text", gold_ids=("x",))


class JudgeCorrectnessTests(unittest.TestCase):
    def test_yes_reply_maps_to_one(self):
        result = judge_correctness(_item(), "42", lambda p: "YES")
        self.assertEqual(result, 1)

    def test_no_reply_maps_to_zero(self):
        result = judge_correctness(_item(), "999", lambda p: "NO")
        self.assertEqual(result, 0)

    def test_case_and_whitespace_tolerated(self):
        self.assertEqual(judge_correctness(_item(), "42", lambda p: "  yes  "), 1)
        self.assertEqual(judge_correctness(_item(), "42", lambda p: " no way"), 0)

    def test_backend_receives_all_fields(self):
        captured: list[str] = []
        def backend(p: str) -> str:
            captured.append(p)
            return "YES"
        judge_correctness(_item(id_="q7", answer="ref-ans"), "pred-ans", backend)
        self.assertIn("Q?", captured[0])
        self.assertIn("ref-ans", captured[0])
        self.assertIn("pred-ans", captured[0])


class JudgeAllTests(unittest.TestCase):
    def test_missing_prediction_labels_zero(self):
        items = [_item("q1"), _item("q2")]
        labels = judge_all(items, {"q1": "42"}, lambda p: "YES")
        self.assertEqual(labels, {"q1": 1, "q2": 0})


class LabelIOTests(unittest.TestCase):
    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            save_labels(path, {"q1": 1, "q2": 0, "q3": 1})
            self.assertEqual(load_labels(path), {"q1": 1, "q2": 0, "q3": 1})


class CohenKappaTests(unittest.TestCase):
    def test_perfect_agreement_is_one(self):
        a = {"q1": 1, "q2": 0, "q3": 1, "q4": 0}
        self.assertAlmostEqual(cohen_kappa(a, dict(a)), 1.0)

    def test_zero_agreement_when_all_disagree(self):
        a = {"q1": 1, "q2": 1, "q3": 0, "q4": 0}
        b = {"q1": 0, "q2": 0, "q3": 1, "q4": 1}
        self.assertLess(cohen_kappa(a, b), 0.0)

    def test_all_same_label_returns_zero(self):
        a = {"q1": 1, "q2": 1, "q3": 1}
        b = {"q1": 1, "q2": 1, "q3": 1}
        self.assertEqual(cohen_kappa(a, b), 0.0)

    def test_only_intersection_used(self):
        a = {"q1": 1, "q2": 0, "q99": 1}
        b = {"q1": 1, "q2": 0, "q88": 0}
        self.assertAlmostEqual(cohen_kappa(a, b), 1.0)

    def test_empty_intersection_returns_zero(self):
        self.assertEqual(cohen_kappa({"q1": 1}, {"q2": 0}), 0.0)


class AgreementReportTests(unittest.TestCase):
    def test_reports_raw_and_kappa(self):
        judge = {"q1": 1, "q2": 0, "q3": 1, "q4": 0}
        human = {"q1": 1, "q2": 1, "q3": 1, "q4": 0}
        rep = agreement_report(judge, human)
        self.assertEqual(rep.n_aligned, 4)
        self.assertAlmostEqual(rep.raw_agreement, 0.75)

    def test_empty_intersection(self):
        rep = agreement_report({"q1": 1}, {"q2": 0})
        self.assertEqual(rep.n_aligned, 0)
        self.assertEqual(rep.raw_agreement, 0.0)
        self.assertEqual(rep.kappa, 0.0)


if __name__ == "__main__":
    unittest.main()
