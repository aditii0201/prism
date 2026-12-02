"""FastAPI surface: /health, /query, /ingest.

Models are loaded once at startup via the lifespan context manager and stashed
on ``app.state.pipeline``. Tests inject a stub pipeline into ``app.state``
before instantiating a ``TestClient``, bypassing the real BGE-M3 + Chroma
initialisation.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile

from prism.config import PrismConfig

from .models import (
    CitationOut,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)


def _verify_ingest_token(x_prism_ingest_token: str | None = Header(default=None)) -> None:
    expected = os.environ.get("PRISM_INGEST_TOKEN")
    if not expected:
        return
    if x_prism_ingest_token != expected:
        raise HTTPException(status_code=401, detail="invalid or missing X-Prism-Ingest-Token")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not getattr(app.state, "pipeline", None):
        from prism.pipeline import PrismPipeline

        cfg = PrismConfig.from_env()
        persist_dir = os.environ.get("PRISM_PERSIST_DIR") or "./chroma_db"
        app.state.pipeline = PrismPipeline(persist_dir=persist_dir, config=cfg)
        app.state.persist_dir = str(persist_dir)
    yield


app = FastAPI(title="Prism", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    pipeline = request.app.state.pipeline
    cfg = pipeline.config
    count_fn = getattr(pipeline.index, "count_indexed", None)
    if callable(count_fn):
        n_indexed = count_fn()
    else:
        n_indexed = len(getattr(pipeline.index, "_elements", []) or [])
    return HealthResponse(
        status="ok",
        persist_dir=getattr(request.app.state, "persist_dir", None),
        collection=cfg.collection_name,
        backend=cfg.generation_backend,
        n_indexed=n_indexed,
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, request: Request) -> QueryResponse:
    pipeline = request.app.state.pipeline
    ans = pipeline.ask(
        req.question,
        backend=req.backend,
        k_each=req.k_each,
        k_retrieve=req.k_retrieve,
        k_final=req.k_final,
        mode=req.mode,
        rrf_k=req.rrf_k,
        use_reranker=req.use_reranker,
    )
    scores_by_doc: dict[str, float] = {
        elem.doc_id: float(score) for elem, score in ans.contexts
    }
    citations = [
        CitationOut(
            doc_id=c.doc_id,
            modality=c.modality,
            page=c.page,
            image_path=c.image_path,
            score=scores_by_doc.get(c.doc_id),
        )
        for c in ans.citations
    ]
    return QueryResponse(text=ans.text, refused=ans.refused, citations=citations)


@app.post(
    "/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(_verify_ingest_token)],
)
async def ingest(request: Request, file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf uploads are supported")

    pipeline = request.app.state.pipeline
    safe_name = Path(file.filename).name
    content = await file.read()
    sha = hashlib.sha256(content).hexdigest()[:12]
    with tempfile.TemporaryDirectory(prefix="prism_ingest_") as tmpdir:
        pdf_path = Path(tmpdir) / f"{sha}_{safe_name}"
        pdf_path.write_bytes(content)
        fresh, already = await asyncio.to_thread(pipeline.ingest, pdf_path)

    return IngestResponse(filename=file.filename, fresh=fresh, already=already)
