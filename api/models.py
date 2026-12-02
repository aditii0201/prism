"""Pydantic request/response schemas for the FastAPI surface.

Kept separate from ``api/main.py`` so tests can import the schemas without
triggering the FastAPI lifespan (which builds a real PrismPipeline).
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    backend: Optional[str] = None
    k_each: Optional[int] = Field(None, ge=1)
    k_retrieve: Optional[int] = Field(None, ge=1)
    k_final: Optional[int] = Field(None, ge=1)
    mode: Optional[str] = None
    rrf_k: Optional[int] = Field(None, ge=1)
    use_reranker: Optional[bool] = None


class CitationOut(BaseModel):
    doc_id: str
    modality: str
    page: Optional[int] = None
    image_path: Optional[str] = None
    score: Optional[float] = None


class QueryResponse(BaseModel):
    text: str
    refused: bool
    citations: list[CitationOut]


class IngestResponse(BaseModel):
    filename: str
    fresh: int
    already: int


class HealthResponse(BaseModel):
    status: str
    persist_dir: Optional[str] = None
    collection: str
    backend: str
    n_indexed: int = 0
