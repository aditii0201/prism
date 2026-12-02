"""Token-aware chunking. Tables/figures pass through (tables must stay whole so
numeric cells keep their row context; captions are already short).

Uses ``tiktoken`` (cl100k_base) as the sole tokenizer so chunk boundaries are
deterministic across environments; without this, ``::chunk::i`` doc_ids drift
between machines and idempotent upserts break.
"""
from __future__ import annotations

import tiktoken

from .parse import Element


_ENC = tiktoken.get_encoding("cl100k_base")


def _split(text: str, target: int, overlap: int) -> list[str]:
    if overlap >= target:
        raise ValueError("overlap_tokens must be < target_tokens")
    tokens = _ENC.encode(text)
    if len(tokens) <= target:
        return [text]
    step = max(1, target - overlap)
    out: list[str] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + target]
        if not window:
            break
        out.append(_ENC.decode(window))
        if start + target >= len(tokens):
            break
    return out


def chunk_elements(
    elements: list[Element],
    *,
    target_tokens: int = 400,
    overlap_tokens: int = 50,
) -> list[Element]:
    """Split text elements into overlapping chunks; pass tables/figures through.

    Chunk elements get doc_ids of the form ``<parent_id>::chunk::<i>`` and record
    their parent + position in ``meta`` for provenance. Page and modality are
    carried across.
    """
    out: list[Element] = []
    for e in elements:
        if e.modality != "text":
            out.append(e)
            continue
        parts = _split(e.text, target_tokens, overlap_tokens)
        if len(parts) == 1:
            out.append(e)
            continue
        for i, part in enumerate(parts):
            out.append(
                Element(
                    doc_id=f"{e.doc_id}::chunk::{i}",
                    modality="text",
                    text=part,
                    page=e.page,
                    meta={**e.meta, "parent_id": e.doc_id, "chunk_ix": i},
                )
            )
    return out
