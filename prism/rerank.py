"""Cross-encoder reranking with FlagAutoReranker (bge-reranker-v2-m3).

The hybrid index returns a fast, recall-oriented candidate set. A cross-encoder
then scores each (query, chunk) pair jointly — slower but far more precise — and
we keep the top few for the generator's context.

Verified against the cloned FlagEmbedding source:
  - FlagAutoReranker.from_finetuned("BAAI/bge-reranker-v2-m3", ...)
  - .compute_score([[query, passage], ...])  -> list[float]

Runs on your machine (downloads the reranker from HF on first use).
"""
from __future__ import annotations

from .parse import Element


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        *,
        use_fp16: bool = True,
        devices: str | list[str] | None = None,
    ) -> None:
        from FlagEmbedding import FlagAutoReranker

        self.model = FlagAutoReranker.from_finetuned(
            model_name,
            use_fp16=use_fp16,
            devices=devices,
        )

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Element, float]],
        *,
        top_k: int = 5,
        normalize: bool = True,
    ) -> list[tuple[Element, float]]:
        """Rerank candidates by cross-encoder relevance to the query.

        Args:
            candidates: (Element, retrieval_score) pairs from HybridIndex.search.
            top_k: how many to keep.
            normalize: map scores through sigmoid to [0, 1] (nice for thresholds).

        Returns:
            (Element, rerank_score) pairs, best first, length <= top_k.
        """
        if not candidates:
            return []

        pairs = [[query, elem.text] for elem, _ in candidates]
        scores = self.model.compute_score(pairs, normalize=normalize)
        if isinstance(scores, float):  # single-pair edge case
            scores = [scores]

        ranked = sorted(
            zip((e for e, _ in candidates), scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [(e, float(s)) for e, s in ranked[:top_k]]
