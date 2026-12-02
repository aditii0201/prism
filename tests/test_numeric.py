from __future__ import annotations

import unittest

from eval.gold_set import NumericAnswer
from eval.numeric import extract_numbers, numeric_accuracy, numeric_match


class ExtractNumbersTests(unittest.TestCase):
    def test_plain_integers_and_floats(self):
        self.assertEqual(extract_numbers("we had 42 apples and 3.14 pies"), [42.0, 3.14])

    def test_commas_stripped(self):
        self.assertEqual(extract_numbers("revenue was 42,500 dollars"), [42500.0])

    def test_negative_and_leading_dot(self):
        self.assertEqual(extract_numbers("change: -12 and .5"), [-12.0, 0.5])

    def test_no_numbers(self):
        self.assertEqual(extract_numbers("no digits here"), [])


class NumericMatchTests(unittest.TestCase):
    def test_exact_match_when_no_tolerance(self):
        self.assertTrue(numeric_match("$42", NumericAnswer(value=42.0)))
        self.assertFalse(numeric_match("$43", NumericAnswer(value=42.0)))

    def test_absolute_tolerance(self):
        gold = NumericAnswer(value=42.5, tol_abs=0.1)
        self.assertTrue(numeric_match("42.55", gold))
        self.assertFalse(numeric_match("42.7", gold))

    def test_relative_tolerance(self):
        gold = NumericAnswer(value=100.0, tol_rel=0.05)
        self.assertTrue(numeric_match("103", gold))
        self.assertFalse(numeric_match("110", gold))

    def test_tol_rel_ignored_when_gold_is_zero(self):
        gold = NumericAnswer(value=0.0, tol_rel=0.5)
        self.assertFalse(numeric_match("1", gold))
        self.assertTrue(numeric_match("0", gold))

    def test_tol_abs_and_tol_rel_union(self):
        gold = NumericAnswer(value=100.0, tol_abs=1.0, tol_rel=0.5)
        self.assertTrue(numeric_match("150", gold))
        self.assertTrue(numeric_match("100.5", gold))

    def test_any_candidate_matches(self):
        gold = NumericAnswer(value=42.0)
        self.assertTrue(numeric_match("first 10 then 42 then 99", gold))

    def test_no_candidates_is_miss(self):
        self.assertFalse(numeric_match("no numbers", NumericAnswer(value=42.0)))


class NumericAccuracyTests(unittest.TestCase):
    def test_fraction_correct(self):
        pairs = [
            ("$42", NumericAnswer(value=42.0)),
            ("$43", NumericAnswer(value=42.0)),
            ("$44", NumericAnswer(value=44.0)),
        ]
        self.assertAlmostEqual(numeric_accuracy(pairs), 2 / 3)

    def test_empty_returns_zero(self):
        self.assertEqual(numeric_accuracy([]), 0.0)


if __name__ == "__main__":
    unittest.main()
