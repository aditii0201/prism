"""Numeric-exactness scoring for table/figure QA.

RAGAS metrics are semantic; they don't reliably catch "42" vs "24" in a table
answer. This module extracts numbers from a predicted string and compares
against a reference value with optional absolute/relative tolerance.

Unit resolution is deliberately NOT attempted here. The extractor pulls raw
digit sequences (commas stripped), so "$42.5M" and "42.5 million" both yield
42.5, but "42,500 (in thousands)" yields 42500.0 — gold entries must specify
the number as it literally appears in the answer text, not the semantically
intended value.
"""
from __future__ import annotations

import re

from .gold_set import NumericAnswer

_NUMBER_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?|-?\.\d+")


def extract_numbers(text: str) -> list[float]:
    """Return every number-like token in ``text`` as float; commas stripped."""
    out: list[float] = []
    for m in _NUMBER_RE.finditer(text):
        raw = m.group(0).replace(",", "")
        try:
            out.append(float(raw))
        except ValueError:
            continue
    return out


def numeric_match(predicted: str, gold: NumericAnswer) -> bool:
    """True iff any number in ``predicted`` matches ``gold.value`` within tolerance.

    Defaults to exact match. If both tol_abs and tol_rel are set, either passing
    counts as a match (union, not intersection) — this matches how "give or take
    $1M or 1%" is usually intended.
    """
    candidates = extract_numbers(predicted)
    if not candidates:
        return False
    tol_abs = gold.tol_abs
    tol_rel = gold.tol_rel
    for c in candidates:
        if c == gold.value:
            return True
        if tol_abs is not None and abs(c - gold.value) <= tol_abs:
            return True
        if tol_rel is not None and gold.value != 0 and abs(c - gold.value) / abs(gold.value) <= tol_rel:
            return True
    return False


def numeric_accuracy(pairs: list[tuple[str, NumericAnswer]]) -> float:
    """Fraction of (predicted, gold) pairs where numeric_match holds. Empty → 0.0."""
    if not pairs:
        return 0.0
    return sum(1 for p, g in pairs if numeric_match(p, g)) / len(pairs)
