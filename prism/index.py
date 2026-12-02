"""Hybrid index + retriever: dense (BGE-M3) + sparse (BM25), fused with RRF.

Three modes, one class:
  - ``chroma_mode='memory'`` (default when ``persist_dir=None``) -> in-memory
    (unit tests, quick experiments; nothing persists across restarts)
  - ``chroma_mode='persistent'`` (default when ``persist_dir=<Path>``) -> Chroma
    PersistentClient (SQLite-backed; single writer, safe for a single-worker
    uvicorn or CLI ingest). Passing ``chroma_mode='persistent'`` without a
    ``persist_dir`` raises ``ValueError`` — the previous silent fallback to
    in-memory made "why isn't my index surviving restarts?" bugs invisible.
  - ``chroma_mode='http'`` (or ``PRISM_CHROMA_MODE=http``) -> Chroma HttpClient
    against a chromadb server (safe across ``--workers > 1``). Set
    ``PRISM_CHROMA_HOST`` and ``PRISM_CHROMA_PORT`` (defaults: localhost:8001;
    chromadb's own default is 8000, so match your server) to point at the
    server; ``persist_dir`` is ignored in this mode. See
    ``docker-compose.chroma-server.yml`` for a ready-made deployment.

Chroma is used purely as durable key-value storage for (id, embedding, text,
metadata); ranking still runs in-process against the loaded arrays. This keeps
retrieval fast at the scales we target (100s-1000s of chunks) while giving us
"index survives restart" for free.

Only indexable elements are stored: text and tables, plus figures AFTER they've
been captioned (i.e. once ``element.text`` is non-empty).

Metadata policy: arbitrary scalar meta keys are round-tripped. Chroma rejects
``None`` and non-scalar values, so those are dropped on persist. Reserved keys
(``modality``, ``page``) are stored as top-level columns and reconstructed onto
``Element`` on load; everything else lands back in ``element.meta``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi

from .embed import BGEM3Embedder, cosine
from .fusion import Scored, reciprocal_rank_fusion
from .parse import Element


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


_RESERVED_META_KEYS = frozenset({"modality", "page"})
_SCALAR_TYPES = (str, int, float, bool)


def _to_chroma_meta(e: Element) -> dict:
    m: dict = {"modality": e.modality}
    if e.page is not None:
        m["page"] = e.page
    for k, v in e.meta.items():
        if k in _RESERVED_META_KEYS:
            continue
        if v is None:
            continue
        if not isinstance(v, _SCALAR_TYPES):
            continue
        m[k] = v
    return m


def _from_chroma(doc_id: str, text: str, meta: dict) -> Element:
    modality = meta.get("modality", "text")
    page = meta.get("page")
    element_meta = {
        k: v for k, v in meta.items() if k not in _RESERVED_META_KEYS
    }
    return Element(
        doc_id=doc_id,
        modality=modality,
        text=text,
        page=page,
        meta=element_meta,
    )


class HybridIndex:
    def __init__(
        self,
        embedder: BGEM3Embedder,
        *,
        persist_dir: str | Path | None = None,
        collection_name: str = "prism",
        chroma_mode: str | None = None,
        chroma_host: str | None = None,
        chroma_port: int | None = None,
    ) -> None:
        self.embedder = embedder
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self.collection_name = collection_name
        env_mode = os.environ.get("PRISM_CHROMA_MODE")
        if chroma_mode is not None:
            resolved_mode = chroma_mode.lower()
        elif env_mode:
            resolved_mode = env_mode.lower()
        elif self.persist_dir is not None:
            resolved_mode = "persistent"
        else:
            resolved_mode = "memory"
        self.chroma_mode = resolved_mode
        self.chroma_host = chroma_host or os.environ.get(
            "PRISM_CHROMA_HOST", "localhost"
        )
        self.chroma_port = int(
            chroma_port
            if chroma_port is not None
            else os.environ.get("PRISM_CHROMA_PORT", "8001")
        )
        if self.chroma_mode not in ("memory", "persistent", "http"):
            raise ValueError(
                f"Unknown chroma_mode: {self.chroma_mode!r} "
                "(expected 'memory'|'persistent'|'http')"
            )
        if self.chroma_mode == "persistent" and self.persist_dir is None:
            raise ValueError(
                "chroma_mode='persistent' requires persist_dir; "
                "pass persist_dir=<Path> or use chroma_mode='memory'"
            )
        self._elements: list[Element] = []
        self._dense: np.ndarray | None = None
        self._bm25: BM25Okapi | None = None
        self._collection = None
        if self.chroma_mode in ("http", "persistent"):
            self._collection = self._open_collection()
            self.load()

    def _open_collection(self):
        import chromadb

        if self.chroma_mode == "http":
            client = chromadb.HttpClient(
                host=self.chroma_host, port=self.chroma_port
            )
        else:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.persist_dir))
        return client.get_or_create_collection(
            self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def build(self, elements: list[Element]) -> "HybridIndex":
        """Wipe and repopulate. Use ``upsert`` for incremental ingest."""
        indexable = [e for e in elements if e.text.strip()]
        if not indexable:
            raise ValueError("No indexable elements (all text empty).")

        if self._collection is not None:
            existing = self._collection.get(include=[])
            if existing["ids"]:
                self._collection.delete(ids=existing["ids"])
            self._persist(indexable)
            self.load()
        else:
            self._elements = indexable
            self._dense = self.embedder.encode([e.text for e in indexable]).dense
            self._bm25 = BM25Okapi([_tokenize(e.text) for e in indexable])
        return self

    def upsert(self, elements: list[Element]) -> "HybridIndex":
        """Add-or-replace elements by ``doc_id``. Chroma mode only."""
        if self._collection is None:
            raise RuntimeError("upsert requires a persist_dir")
        indexable = [e for e in elements if e.text.strip()]
        if not indexable:
            return self
        self._persist(indexable)
        self.load()
        return self

    def existing_ids(self, candidate_ids: Iterable[str]) -> list[str]:
        """Subset of ``candidate_ids`` already present. Enables idempotent ingest."""
        candidates = list(candidate_ids)
        if not candidates:
            return []
        if self._collection is None:
            present = {e.doc_id for e in self._elements}
            return [d for d in candidates if d in present]
        got = self._collection.get(ids=candidates, include=[])
        return list(got["ids"])

    def count_indexed(self) -> int:
        """Number of indexable elements currently loaded (0 if empty or unbuilt)."""
        return len(self._elements or [])

    def _persist(self, elements: list[Element]) -> None:
        enc = self.embedder.encode([e.text for e in elements])
        self._collection.upsert(
            ids=[e.doc_id for e in elements],
            embeddings=enc.dense.tolist(),
            documents=[e.text for e in elements],
            metadatas=[_to_chroma_meta(e) for e in elements],
        )

    def load(self) -> "HybridIndex":
        """Rehydrate in-memory arrays + BM25 from the Chroma collection."""
        if self._collection is None:
            return self
        got = self._collection.get(include=["embeddings", "documents", "metadatas"])
        ids = got["ids"]
        if not ids:
            self._elements = []
            self._dense = None
            self._bm25 = None
            return self
        elements = [
            _from_chroma(i, d, m)
            for i, d, m in zip(ids, got["documents"], got["metadatas"])
        ]
        self._elements = elements
        self._dense = np.asarray(got["embeddings"], dtype=np.float32)
        self._bm25 = BM25Okapi([_tokenize(e.text) for e in elements])
        return self

    def search(
        self,
        query: str,
        *,
        k_each: int = 20,
        k_final: int = 10,
        mode: str = "hybrid",
        rrf_k: int = 60,
    ) -> list[tuple[Element, float]]:
        """Retrieval with three modes.

        ``mode='hybrid'`` (default) fuses dense + BM25 via RRF (``rrf_k``).
        ``mode='dense'`` returns top-``k_final`` by cosine only.
        ``mode='sparse'`` returns top-``k_final`` by BM25 only.
        Modes exist so Phase-5 ablations can isolate each leg's contribution.
        """
        if not self._elements or self._dense is None or self._bm25 is None:
            return []

        n = len(self._elements)
        k_each = min(k_each, n)

        if mode == "dense":
            q_dense = self.embedder.encode([query]).dense[0]
            dense_sims = cosine(q_dense, self._dense)
            top = np.argsort(-dense_sims)[:k_final]
            return [(self._elements[int(i)], float(dense_sims[int(i)])) for i in top]

        if mode == "sparse":
            bm25_scores = self._bm25.get_scores(_tokenize(query))
            top = np.argsort(-bm25_scores)[:k_final]
            return [(self._elements[int(i)], float(bm25_scores[int(i)])) for i in top]

        if mode != "hybrid":
            raise ValueError(
                f"Unknown retrieval mode: {mode!r} (expected 'hybrid'|'dense'|'sparse')"
            )

        q_dense = self.embedder.encode([query]).dense[0]
        dense_sims = cosine(q_dense, self._dense)
        dense_top = np.argsort(-dense_sims)[:k_each]
        dense_results = [Scored(str(i), float(dense_sims[i])) for i in dense_top]

        bm25_scores = self._bm25.get_scores(_tokenize(query))
        sparse_top = np.argsort(-bm25_scores)[:k_each]
        sparse_results = [Scored(str(i), float(bm25_scores[i])) for i in sparse_top]

        fused = reciprocal_rank_fusion(
            dense_results, sparse_results, k=rrf_k, top_n=k_final
        )
        return [(self._elements[int(s.doc_id)], s.score) for s in fused]
