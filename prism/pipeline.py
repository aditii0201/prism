"""Prism retrieval pipeline: parse -> (caption figures) -> chunk -> index -> retrieve -> rerank -> generate.

Single entry point for both library callers and the CLI (``prism.ingest`` is a
thin wrapper around ``PrismPipeline.ingest``). Persistence is opt-in via
``persist_dir``; without it the index lives in memory (unit tests, experiments).

Usage (on a machine with HF access; GPU recommended):

    from prism.pipeline import PrismPipeline
    p = PrismPipeline(persist_dir="./chroma_db")
    p.ingest("report.pdf")
    ans = p.ask("What was Q4 revenue?")
    print(ans.text)
    for cit in ans.citations:
        print(cit)
"""
from __future__ import annotations

from pathlib import Path

from .chunk import chunk_elements
from .config import PrismConfig
from .generate import Answer, LLMBackend, answer as _answer
from .index import HybridIndex
from .parse import Element, parse_pdf
from .timing import TimingRecorder


class PrismPipeline:
    def __init__(
        self,
        *,
        figure_crop_dir: str | Path | None = None,
        persist_dir: str | Path | None = None,
        config: PrismConfig | None = None,
    ) -> None:
        from .embed import BGEM3Embedder

        self.config = config or PrismConfig()
        self.figure_crop_dir = Path(figure_crop_dir or self.config.figure_crops_dir)
        self.persist_dir = (
            Path(persist_dir) if persist_dir is not None else None
        )
        self.embedder = BGEM3Embedder()
        self.index = HybridIndex(
            self.embedder,
            persist_dir=self.persist_dir,
            collection_name=self.config.collection_name,
        )
        self._reranker = None
        self.timings = TimingRecorder()

    def reset_timings(self) -> None:
        self.timings = TimingRecorder()

    def ingest(
        self,
        pdf_path: str | Path,
        *,
        caption_figures: bool = True,
        target_tokens: int | None = None,
        overlap_tokens: int | None = None,
    ) -> tuple[int, int]:
        """Parse -> caption -> chunk -> upsert. Returns ``(fresh, already_present)``.

        Idempotent when a ``persist_dir`` is set: chunk doc_ids are deterministic
        (see chunk.py) and any already in the collection are skipped.
        Without a ``persist_dir`` the index is rebuilt from scratch on every
        call and ``already_present`` is always 0.
        """
        elements = parse_pdf(pdf_path, export_figure_crops_to=self.figure_crop_dir)
        if caption_figures:
            elements = self._caption_figures(elements)

        tt = target_tokens if target_tokens is not None else self.config.target_tokens
        ot = overlap_tokens if overlap_tokens is not None else self.config.overlap_tokens
        chunks = chunk_elements(elements, target_tokens=tt, overlap_tokens=ot)
        indexable = [c for c in chunks if c.text.strip()]
        if not indexable:
            return 0, 0

        if self.persist_dir is None:
            self.index.build(indexable)
            return len(indexable), 0

        already = set(self.index.existing_ids(c.doc_id for c in indexable))
        fresh = [c for c in indexable if c.doc_id not in already]
        if fresh:
            self.index.upsert(fresh)
        return len(fresh), len(already)

    def _caption_figures(self, elements: list[Element]) -> list[Element]:
        from .caption import caption_image

        for e in elements:
            if e.modality == "figure" and not e.text.strip():
                img_path = e.meta.get("image_path")
                if img_path:
                    e.text = caption_image(img_path)
        return elements

    def query(
        self,
        question: str,
        *,
        k_each: int | None = None,
        k_retrieve: int | None = None,
        k_final: int | None = None,
        mode: str | None = None,
        rrf_k: int | None = None,
        use_reranker: bool | None = None,
    ) -> list[tuple[Element, float]]:
        """Retrieve (via ``mode``) and optionally rerank. Returns top ``k_final``.

        Ablation levers are optional overrides of the corresponding ``config``
        fields — ``mode`` (hybrid|dense|sparse), ``rrf_k`` (fusion decay), and
        ``use_reranker`` (skip cross-encoder entirely when False). None values
        mean "fall back to config".
        """
        cfg = self.config
        ke = k_each if k_each is not None else cfg.k_each
        kr = k_retrieve if k_retrieve is not None else cfg.k_retrieve
        kf = k_final if k_final is not None else cfg.k_final
        m = mode if mode is not None else cfg.retrieval_mode
        rk = rrf_k if rrf_k is not None else cfg.rrf_k
        use_rr = use_reranker if use_reranker is not None else cfg.use_reranker

        if use_rr:
            if self._reranker is None:
                from .rerank import CrossEncoderReranker

                self._reranker = CrossEncoderReranker()
            with self.timings.time("retrieve"):
                candidates = self.index.search(
                    question, k_each=ke, k_final=kr, mode=m, rrf_k=rk
                )
            with self.timings.time("rerank"):
                return self._reranker.rerank(question, candidates, top_k=kf)

        with self.timings.time("retrieve"):
            return self.index.search(
                question, k_each=ke, k_final=kf, mode=m, rrf_k=rk
            )

    def ask(
        self,
        question: str,
        *,
        backend: LLMBackend | None = None,
        k_each: int | None = None,
        k_retrieve: int | None = None,
        k_final: int | None = None,
        mode: str | None = None,
        rrf_k: int | None = None,
        use_reranker: bool | None = None,
    ) -> Answer:
        """Retrieve (with optional levers), rerank, and generate a grounded Answer."""
        contexts = self.query(
            question,
            k_each=k_each,
            k_retrieve=k_retrieve,
            k_final=k_final,
            mode=mode,
            rrf_k=rrf_k,
            use_reranker=use_reranker,
        )
        with self.timings.time("generate"):
            return _answer(question, contexts, config=self.config, backend=backend)
