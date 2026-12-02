"""RAGAS metrics wrapper (faithfulness, answer_relevancy, context_precision,
context_recall).

Mirrors UniDoc-Bench's ``evaluation_ragas.py``: same four metrics, same input
schema. RAGAS is heavy (langchain + LLM clients + datasets), so this module
soft-imports on first call and raises a clean RuntimeError with the install
hint if unavailable. It is NOT imported by ``prism/*`` code.

This wrapper targets the legacy ``datasets.Dataset`` API (row key
``ground_truth`` — verified against the current RAGAS docs). The RAGAS
collections API is the future path; pin ``ragas>=0.2,<0.3`` in your env to
keep this schema working.

Input row shape::

    {
      "question":     str,
      "answer":       str,             # model's predicted answer
      "contexts":     list[str],       # retrieved context passages
      "ground_truth": str,             # reference answer
    }

Returns ``{metric_name: mean_over_rows}`` plus a ``per_row`` list of
``{metric_name: float}`` for stratification. On empty rows the means are NaN
(not 0.0) so callers can distinguish "not measured" from "0%".
"""
from __future__ import annotations

import math
from importlib.util import find_spec
from typing import Any


_METRIC_NAMES = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def _load_ragas() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as e:
        raise RuntimeError(
            "RAGAS not installed. Add 'ragas' and 'datasets' to your env "
            "(see requirements.txt) to run this evaluation."
        ) from e
    return Dataset, evaluate, faithfulness, answer_relevancy, context_precision, context_recall


def evaluate_rows(rows: list[dict]) -> dict:
    """Run all four RAGAS metrics; return means + per-row scores.

    Requires ``OPENAI_API_KEY`` (or equivalent) — RAGAS metrics call an LLM. On
    empty rows returns NaN means (not 0.0) with ``per_row=[]`` so callers can
    render "not measured" as ``-`` in reports.
    """
    if not rows:
        return {name: math.nan for name in _METRIC_NAMES} | {"per_row": []}

    Dataset, evaluate, faith, answ_rel, ctx_prec, ctx_recall = _load_ragas()
    ds = Dataset.from_list(rows)
    result = evaluate(ds, metrics=[faith, answ_rel, ctx_prec, ctx_recall])
    df = result.to_pandas()
    means = {name: float(df[name].mean()) for name in _METRIC_NAMES if name in df.columns}
    per_row = df[list(means.keys())].to_dict(orient="records")
    return means | {"per_row": per_row}


def is_available() -> bool:
    """True iff RAGAS + datasets are importable. Uses find_spec — no heavy import."""
    return find_spec("ragas") is not None and find_spec("datasets") is not None
