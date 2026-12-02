"""Grounded generation over reranked chunks.

Public contract: `answer(question, contexts, *, config, backend) -> Answer`.

Refuses when contexts are empty or the top rerank score falls below
`config.min_rerank_score`. Every non-refusal Answer carries a Citation per
context so callers can render provenance (source doc_id, modality, PDF page,
figure crop path) beside the text.

Backend selection is env-driven via `config.generation_backend` so tests and CI
default to the `stub` backend and never hit an external LLM. Real backends
(`openai`, `anthropic`) are lazy-imported inside their factories to keep the
module cheap to import.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .config import PrismConfig
from .parse import Element


REFUSAL_TEXT = (
    "I don't have relevant information in the indexed documents to answer that."
)


CONTEXT_MARKER = "--- CONTEXT ---"
QUESTION_MARKER = "--- QUESTION ---"
ANSWER_MARKER = "--- ANSWER ---"


_OPENAI_DEFAULT_MODEL = "gpt-4o-mini"


def _require_explicit_model(backend: str, model: str | None, example: str) -> str:
    if model in (None, "", _OPENAI_DEFAULT_MODEL):
        raise ValueError(
            f"PRISM_GENERATION_BACKEND={backend!r} requires PRISM_GENERATION_MODEL "
            f"(e.g. {example!r}); got {model!r}. The default {_OPENAI_DEFAULT_MODEL!r} "
            f"is only valid for the openai backend."
        )
    return model


@dataclass(frozen=True)
class Citation:
    doc_id: str
    modality: str
    page: int | None
    image_path: str | None = None


@dataclass
class Answer:
    text: str
    citations: list[Citation]
    refused: bool
    contexts: list[tuple[Element, float]] = field(default_factory=list)


LLMBackend = Callable[[str], str]


SYSTEM_PROMPT = (
    "You are a document-grounded assistant. Answer ONLY using the provided context "
    "chunks. If the answer is not in the context, respond exactly: "
    f'"{REFUSAL_TEXT}"\n'
    "Cite each factual claim by the chunk id in square brackets, e.g. [doc.pdf::text::3]. "
    "Do not invent citations or use outside knowledge."
)

TABLE_HINT = (
    "One or more context chunks are tables in markdown. For numeric questions, "
    "extract exact values from the table cells; do not approximate or round "
    "unless the user explicitly asks."
)


def answer(
    question: str,
    contexts: list[tuple[Element, float]],
    *,
    config: PrismConfig | None = None,
    backend: LLMBackend | None = None,
) -> Answer:
    """Generate a grounded answer with citations, or refuse if evidence is insufficient."""
    cfg = config or PrismConfig()

    if not contexts:
        return Answer(text=REFUSAL_TEXT, citations=[], refused=True, contexts=[])

    top_score = max(score for _, score in contexts)
    if top_score < cfg.min_rerank_score:
        return Answer(text=REFUSAL_TEXT, citations=[], refused=True, contexts=contexts)

    prompt = build_prompt(question, contexts, max_chars=cfg.max_context_chars)
    llm = backend or _resolve_backend(cfg.generation_backend, cfg)
    text = llm(prompt)

    citations = [_to_citation(elem) for elem, _ in contexts]
    return Answer(
        text=text.strip(),
        citations=citations,
        refused=False,
        contexts=contexts,
    )


def build_prompt(
    question: str,
    contexts: list[tuple[Element, float]],
    *,
    max_chars: int,
) -> str:
    """Assemble the grounded-generation prompt; truncates context bodies to fit `max_chars`."""
    has_table = any(e.modality == "table" for e, _ in contexts)
    parts = [SYSTEM_PROMPT]
    if has_table:
        parts.append(TABLE_HINT)
    parts.append(f"\n{CONTEXT_MARKER}")

    used = 0
    for elem, score in contexts:
        header = (
            f"[{elem.doc_id} | modality={elem.modality} | "
            f"page={elem.page} | score={score:.3f}]"
        )
        remaining = max_chars - used - len(header) - 2
        if remaining <= 0:
            break
        body = elem.text
        if len(body) > remaining:
            body = body[:remaining] + "\u2026"
        parts.append(f"{header}\n{body}")
        used += len(header) + len(body) + 2

    parts.append(f"\n{QUESTION_MARKER}")
    parts.append(question)
    parts.append(f"\n{ANSWER_MARKER}")
    return "\n".join(parts)


def _to_citation(elem: Element) -> Citation:
    return Citation(
        doc_id=elem.doc_id,
        modality=elem.modality,
        page=elem.page,
        image_path=elem.meta.get("image_path"),
    )


def _resolve_backend(name: str, cfg: PrismConfig) -> LLMBackend:
    if name == "stub":
        return _stub_backend
    if name == "openai":
        return _make_openai_backend(cfg)
    if name == "anthropic":
        return _make_anthropic_backend(cfg)
    if name == "grok":
        return _make_grok_backend(cfg)
    if name == "groq":
        return _make_groq_backend(cfg)
    raise ValueError(f"Unknown generation backend: {name!r}")


def _stub_backend(prompt: str) -> str:
    ctx_block = prompt.split(CONTEXT_MARKER, 1)[-1].split(QUESTION_MARKER, 1)[0].strip()
    lines = ctx_block.split("\n", 2)
    preview = lines[1][:200] if len(lines) >= 2 else ""
    return f"[stub-answer] Based on retrieved context: {preview}"


def _make_openai_backend(cfg: PrismConfig) -> LLMBackend:
    def _call(prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI()
        resp = client.chat.completions.create(
            model=cfg.generation_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=cfg.max_answer_tokens,
            temperature=0.0,
        )
        return resp.choices[0].message.content or ""

    return _call


def _make_anthropic_backend(cfg: PrismConfig) -> LLMBackend:
    def _call(prompt: str) -> str:
        from anthropic import Anthropic

        client = Anthropic()
        msg = client.messages.create(
            model=cfg.generation_model,
            max_tokens=cfg.max_answer_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if hasattr(b, "text"))

    return _call


def _make_grok_backend(cfg: PrismConfig) -> LLMBackend:
    model = _require_explicit_model("grok", cfg.generation_model, "grok-4-latest")

    def _call(prompt: str) -> str:
        import os
        from openai import OpenAI

        client = OpenAI(
            api_key=os.environ.get("XAI_API_KEY"),
            base_url="https://api.x.ai/v1",
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=cfg.max_answer_tokens,
            temperature=0.0,
        )
        return resp.choices[0].message.content or ""

    return _call


def _make_groq_backend(cfg: PrismConfig) -> LLMBackend:
    model = _require_explicit_model(
        "groq", cfg.generation_model, "llama-3.3-70b-versatile"
    )

    def _call(prompt: str) -> str:
        import os
        from openai import OpenAI

        client = OpenAI(
            api_key=os.environ.get("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=cfg.max_answer_tokens,
            temperature=0.0,
        )
        return resp.choices[0].message.content or ""

    return _call
