"""Central configuration for Prism.

All defaults for models, paths, and retrieval/generation parameters live here so
that CLI, library, and tests share a single source of truth. Every field has an
env-var override via `PrismConfig.from_env()`, letting deployments retune
without code edits. The dataclass is frozen because config drift mid-request is
a common source of hard-to-diagnose bugs; callers wanting a variant should use
`dataclasses.replace(cfg, ...)`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class PrismConfig:
    embedder_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    caption_model: str = "Qwen/Qwen2-VL-2B-Instruct"

    generation_backend: str = "stub"
    generation_model: str = "gpt-4o-mini"

    persist_dir: Path = Path("./chroma_db")
    figure_crops_dir: Path = Path("./figure_crops")
    caption_cache_dir: Path = Path(".caption_cache")
    collection_name: str = "prism"

    target_tokens: int = 400
    overlap_tokens: int = 50
    k_each: int = 20
    k_retrieve: int = 10
    k_final: int = 5

    max_context_chars: int = 12000
    max_answer_tokens: int = 512
    min_rerank_score: float = 0.0

    retrieval_mode: str = "hybrid"
    use_reranker: bool = True
    rrf_k: int = 60

    @classmethod
    def from_env(cls) -> "PrismConfig":
        """Build a config using PRISM_* env overrides; unset vars fall back to defaults."""
        base = cls()
        return replace(
            base,
            embedder_model=os.environ.get("PRISM_EMBEDDER_MODEL", base.embedder_model),
            reranker_model=os.environ.get("PRISM_RERANKER_MODEL", base.reranker_model),
            caption_model=os.environ.get("PRISM_CAPTION_MODEL", base.caption_model),
            generation_backend=os.environ.get("PRISM_GENERATION_BACKEND", base.generation_backend),
            generation_model=os.environ.get("PRISM_GENERATION_MODEL", base.generation_model),
            persist_dir=Path(os.environ.get("PRISM_PERSIST_DIR", str(base.persist_dir))),
            figure_crops_dir=Path(
                os.environ.get("PRISM_FIGURE_CROPS_DIR", str(base.figure_crops_dir))
            ),
            caption_cache_dir=Path(
                os.environ.get("PRISM_CAPTION_CACHE", str(base.caption_cache_dir))
            ),
            collection_name=os.environ.get("PRISM_COLLECTION_NAME", base.collection_name),
            target_tokens=int(os.environ.get("PRISM_TARGET_TOKENS", base.target_tokens)),
            overlap_tokens=int(os.environ.get("PRISM_OVERLAP_TOKENS", base.overlap_tokens)),
            k_each=int(os.environ.get("PRISM_K_EACH", base.k_each)),
            k_retrieve=int(os.environ.get("PRISM_K_RETRIEVE", base.k_retrieve)),
            k_final=int(os.environ.get("PRISM_K_FINAL", base.k_final)),
            max_context_chars=int(
                os.environ.get("PRISM_MAX_CONTEXT_CHARS", base.max_context_chars)
            ),
            max_answer_tokens=int(
                os.environ.get("PRISM_MAX_ANSWER_TOKENS", base.max_answer_tokens)
            ),
            min_rerank_score=float(
                os.environ.get("PRISM_MIN_RERANK_SCORE", base.min_rerank_score)
            ),
            retrieval_mode=os.environ.get("PRISM_RETRIEVAL_MODE", base.retrieval_mode),
            use_reranker=_parse_bool(
                os.environ.get("PRISM_USE_RERANKER"), base.use_reranker
            ),
            rrf_k=int(os.environ.get("PRISM_RRF_K", base.rrf_k)),
        )


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
