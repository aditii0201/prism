"""Hybrid retrieval fusion.

Combines rankings from a dense retriever (BGE-M3 dense vectors, cosine) and a
sparse retriever (BM25 over lexical weights) into a single ranked list.

We use Reciprocal Rank Fusion (RRF) as the default because it is robust to the
fact that dense cosine scores and BM25 scores live on different, non-comparable
scales. A weighted-score alternative is also provided for when you have
calibrated both scorers to a shared scale.

This module has NO heavy dependencies (no torch / no HF weights) so it can be
unit-tested in isolation — the retrieval logic is the part most worth pinning
down with tests.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Scored:
    """A candidate chunk id with a retriever score."""
    doc_id: str
    score: float


def _to_rank_map(results: Iterable[Scored]) -> dict[str, int]:
    """Convert a score-sorted iterable into {doc_id: rank}, rank starting at 1.

    Assumes `results` is already sorted best-first. We sort defensively anyway.
    """
    ordered = sorted(results, key=lambda s: s.score, reverse=True)
    return {s.doc_id: rank for rank, s in enumerate(ordered, start=1)}


def reciprocal_rank_fusion(
    dense: Iterable[Scored],
    sparse: Iterable[Scored],
    *,
    k: int = 60,
    top_n: int | None = None,
) -> list[Scored]:
    """Fuse dense and sparse result lists with Reciprocal Rank Fusion.

    RRF score for a doc = sum over each list of 1 / (k + rank_in_that_list).
    Docs missing from a list simply contribute nothing from that list.

    Args:
        dense: dense-retriever results (any order; scored).
        sparse: sparse/BM25 results (any order; scored).
        k: RRF damping constant. 60 is the value from the original RRF paper and
           a sane default; larger k flattens the contribution of top ranks.
        top_n: if set, truncate the fused list to this many items.

    Returns:
        Fused, de-duplicated list sorted best-first. The `score` field holds the
        RRF score (higher is better).
    """
    dense_ranks = _to_rank_map(dense)
    sparse_ranks = _to_rank_map(sparse)

    fused: dict[str, float] = defaultdict(float)
    for ranks in (dense_ranks, sparse_ranks):
        for doc_id, rank in ranks.items():
            fused[doc_id] += 1.0 / (k + rank)

    out = [Scored(doc_id, score) for doc_id, score in fused.items()]
    out.sort(key=lambda s: s.score, reverse=True)
    return out[:top_n] if top_n is not None else out


def _min_max(scores: dict[str, float]) -> dict[str, float]:
    """Min-max normalise a {doc_id: score} map into [0, 1]. Flat maps -> all 1.0."""
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi == lo:
        return {d: 1.0 for d in scores}
    return {d: (s - lo) / (hi - lo) for d, s in scores.items()}


def weighted_fusion(
    dense: Iterable[Scored],
    sparse: Iterable[Scored],
    *,
    alpha: float = 0.5,
    top_n: int | None = None,
) -> list[Scored]:
    """Fuse by min-max normalising each list then blending.

    final = alpha * dense_norm + (1 - alpha) * sparse_norm

    Use this only when a blended relevance score (not just a ranking) is useful
    downstream. RRF is the safer default; this is here for experiments.

    Args:
        alpha: weight on the dense signal in [0, 1]. 1.0 = dense only.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    dense_norm = _min_max({s.doc_id: s.score for s in dense})
    sparse_norm = _min_max({s.doc_id: s.score for s in sparse})

    all_ids = set(dense_norm) | set(sparse_norm)
    blended = {
        doc_id: alpha * dense_norm.get(doc_id, 0.0)
        + (1.0 - alpha) * sparse_norm.get(doc_id, 0.0)
        for doc_id in all_ids
    }
    out = [Scored(d, s) for d, s in blended.items()]
    out.sort(key=lambda s: s.score, reverse=True)
    return out[:top_n] if top_n is not None else out
