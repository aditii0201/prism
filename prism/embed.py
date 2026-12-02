"""BGE-M3 embedding wrapper: one model, both dense and sparse signals.

BGE-M3 is what makes the "hybrid" in Prism cheap: a single forward pass yields a
dense vector AND lexical (sparse) weights. We expose both.

Verified against the cloned FlagEmbedding source:
  - FlagAutoModel.from_finetuned("BAAI/bge-m3", ...)
  - .encode(sentences, return_dense=?, return_sparse=?, return_colbert_vecs=?)
      -> dict with keys "dense_vecs", "lexical_weights", "colbert_vecs"
  - .compute_lexical_matching_score(lw_query, lw_docs) for sparse similarity

Runs on your machine. Weights (BAAI/bge-m3, ~2 GB) are downloaded on the first
``encode()`` call, not at construction time — that keeps ``PrismPipeline()``
cheap enough to import for tooling that only needs the API surface, and lets
docker healthchecks report ready without waiting for the HF cache to warm.
GPU recommended but CPU works for small corpora.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Encoded:
    """Encoded representation of one or more texts."""
    dense: np.ndarray                 # shape (n, d)
    lexical_weights: list[dict[str, float]]  # per-text token->weight maps


class BGEM3Embedder:
    """Thin wrapper over FlagEmbedding's BGE-M3 exposing dense + sparse."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        *,
        use_fp16: bool = True,
        devices: str | list[str] | None = None,
    ) -> None:
        self._model_name = model_name
        self._use_fp16 = use_fp16
        self._devices = devices
        self.model: Any | None = None

    def _ensure_model(self) -> None:
        if self.model is not None:
            return
        from FlagEmbedding import FlagAutoModel

        self.model = FlagAutoModel.from_finetuned(
            self._model_name,
            use_fp16=self._use_fp16,
            devices=self._devices,
        )

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 12,
        max_length: int = 8192,
    ) -> Encoded:
        """Encode texts, returning both dense vectors and lexical weights."""
        self._ensure_model()
        out: dict[str, Any] = self.model.encode(
            texts,
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense = np.asarray(out["dense_vecs"], dtype=np.float32)
        lw = out["lexical_weights"]
        if isinstance(lw, dict):  # single-input case -> normalise to list
            lw = [lw]
        return Encoded(dense=dense, lexical_weights=list(lw))

    def lexical_score(
        self, query_lw: dict[str, float], doc_lws: list[dict[str, float]]
    ) -> list[float]:
        """Sparse (lexical) similarity between a query and each doc.

        Uses BGE-M3's own lexical matching so the sparse leg is consistent with
        the dense leg. This is an alternative to plain BM25 for the sparse
        signal; retrieve.py can use either.
        """
        self._ensure_model()
        return [
            float(self.model.compute_lexical_matching_score(query_lw, d))
            for d in doc_lws
        ]


def cosine(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between a query vector and a matrix.

    BGE-M3 dense vectors are already L2-normalised, so this is effectively a dot
    product — but we normalise defensively so the function is correct for any
    inputs.
    """
    q = query / (np.linalg.norm(query) + 1e-12)
    m = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
    return m @ q
