"""Canonical serializer from PrismPipeline outputs to results.jsonl rows.

Every eval run — ablations, backend swaps, k sweeps — must produce the same row
shape so ``eval.report`` can consume it. Hand-rolling ``{"doc_id": e.doc_id,
"meta": e.meta, ...}`` in each caller invariably drops ``meta['parent_id']``,
which silently torches recall for chunked text. Use these helpers instead.

Row shape emitted::

    {
      "id":        str,
      "question":  str,             # needed for RAGAS row + downstream judge
      "answer":    str,
      "contexts":  list[str],       # for RAGAS faithfulness/context_precision
      "retrieved": [{
          "doc_id": str,
          "score":  float,
          "meta":   dict[str, scalar]   # includes parent_id for sub-chunk match
      }]
    }
"""
from __future__ import annotations

from typing import Any


def dump_retrieved(pairs: list[tuple[Any, float]]) -> list[dict]:
    """Serialize (Element, score) pairs into the ``retrieved`` list.

    Preserves the full ``element.meta`` dict so ``parent_id`` reaches
    ``eval.retrieval.covered_gold_ids`` intact.
    """
    return [
        {"doc_id": e.doc_id, "score": float(s), "meta": dict(e.meta)}
        for e, s in pairs
    ]


def _contexts_from_answer(ans: Any, retrieved: list[tuple[Any, float]]) -> list[str]:
    ctx = getattr(ans, "contexts", None)
    if ctx:
        first = ctx[0]
        if isinstance(first, tuple):
            return [e.text for e, _ in ctx]
        return [e.text for e in ctx]
    return [e.text for e, _ in retrieved]


def dump_result_row(
    id_: str, question: str, ans: Any, retrieved: list[tuple[Any, float]]
) -> dict:
    """Build one results.jsonl row from an Answer + retrieved pairs.

    ``ans`` is duck-typed: needs ``.text`` (str) and optionally ``.contexts``
    (list[Element]). If ``ans.contexts`` is empty/missing, falls back to the
    retrieved elements' text.
    """
    return {
        "id": id_,
        "question": question,
        "answer": getattr(ans, "text", str(ans)),
        "contexts": _contexts_from_answer(ans, retrieved),
        "retrieved": dump_retrieved(retrieved),
    }
