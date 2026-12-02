"""Retrieval scoring with the sub-chunk match rule (BUILD_PLAN.md).

A retrieved chunk counts as a hit for a gold parent id iff its ``doc_id`` equals
the gold id OR its ``meta['parent_id']`` equals the gold id. Multiple sub-chunks
of the same parent count as ONE hit — this is 'any-sub-chunk with dedup' and
avoids inflating recall by simply retrieving overlapping windows of the same
paragraph.

Retrieved items are duck-typed: any object with ``doc_id: str`` and ``meta:
dict`` works (Element from prism.parse, dict rows from a JSONL cache, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

from .gold_set import GoldItem


class _HasDocId(Protocol):
    doc_id: str
    meta: dict


def _parent_id(retrieved) -> str:
    if isinstance(retrieved, dict):
        return retrieved.get("meta", {}).get("parent_id") or retrieved["doc_id"]
    return retrieved.meta.get("parent_id") or retrieved.doc_id


def covered_gold_ids(gold_ids: Iterable[str], retrieved: Iterable) -> set[str]:
    """Subset of ``gold_ids`` present in retrieved-parent-ids (dedup applied)."""
    parents = {_parent_id(r) for r in retrieved}
    return {gid for gid in gold_ids if gid in parents}


def recall_at_k(gold_ids: Iterable[str], retrieved: Iterable) -> float:
    """|covered| / |gold_ids|. Empty gold_ids → 0.0 (guarded, not NaN)."""
    gold = list(gold_ids)
    if not gold:
        return 0.0
    return len(covered_gold_ids(gold, retrieved)) / len(gold)


def hit_at_k(gold_ids: Iterable[str], retrieved: Iterable) -> int:
    """1 if ANY gold id is covered, else 0. Standard hit@k semantics."""
    return 1 if covered_gold_ids(gold_ids, retrieved) else 0


@dataclass(frozen=True)
class ModalityRetrievalScore:
    modality: str
    n: int
    recall_at_k: float
    hit_at_k: float


def per_modality_retrieval(
    scored_items: list[tuple[GoldItem, list]],
) -> list[ModalityRetrievalScore]:
    """Recall@k / hit@k averaged per modality across (gold, retrieved) pairs."""
    buckets: dict[str, list[tuple[float, int]]] = {}
    for gold, retrieved in scored_items:
        r = recall_at_k(gold.gold_ids, retrieved)
        h = hit_at_k(gold.gold_ids, retrieved)
        buckets.setdefault(gold.modality, []).append((r, h))
    out: list[ModalityRetrievalScore] = []
    for modality, rows in buckets.items():
        n = len(rows)
        avg_r = sum(r for r, _ in rows) / n
        avg_h = sum(h for _, h in rows) / n
        out.append(
            ModalityRetrievalScore(
                modality=modality, n=n, recall_at_k=avg_r, hit_at_k=avg_h
            )
        )
    out.sort(key=lambda s: s.modality)
    return out
