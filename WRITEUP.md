# Prism — Multimodal Hybrid RAG for PDFs

**One line.** Parse-aware hybrid retrieval over text, tables, and figures in complex PDFs, with cross-encoder rerank, grounded LLM answers, and a modality-stratified eval harness. FastAPI + Streamlit + Docker.

## The problem

RAG demos over plain-text corpora are cheap; PDFs with tables and figures wreck them. A revenue number lives in a table, not a paragraph — dense embeddings blur it, keyword search finds it but can't rank it, and figures need captioning before any retriever can see them. Prism ships the specific pipeline that handles all three modalities end-to-end and quantifies where each retrieval knob actually buys you accuracy.

## Architecture

```
PDF ─▶ Docling parse ─▶ chunk (tiktoken cl100k_base, deterministic)
                          │
                          ▼
      BGE-M3 dense + BM25 sparse ─(RRF)─▶ bge-reranker-v2-m3 ─▶ generate.py
                          │                                        │
                          ▼                                        ▼
                   Chroma persist                          [doc_id] citations + refusal
```

Alternate path: **ColPali** (`prism/colpali.py`) treats each page as an image via PaliGemma multivectors — dispatched from the ablation runner via `retriever: colpali` for a head-to-head against parse-then-embed.

## Key design decisions

**Deterministic chunking.** `chunk.py` requires tiktoken with no word-count fallback. Idempotent upserts to Chroma depend on stable chunk IDs — a word fallback would produce different chunks on machines without tiktoken and break `existing_ids()` dedup.

**Deny-list metadata persistence.** `HybridIndex` reserves only `modality` / `page` and round-trips any scalar in `element.meta` through Chroma. Adding a new ablation dimension (caption source, section title, chunk_of_N) doesn't require a schema migration.

**Sub-chunk match rule.** A retrieved `report.pdf::text::5::chunk::2` counts as a hit for gold ID `report.pdf::text::5` iff `meta['parent_id'] == gold_id`; multiple sub-chunks of the same parent count as one hit. Written into `BUILD_PLAN.md:126` before authoring the gold set to avoid retroactive metric games.

**Refusal is LLM-driven.** `min_rerank_score = 0.0` by default. The system prompt tells the LLM to refuse when contexts are irrelevant; we only refuse deterministically on empty contexts. Cross-encoder scores are model-dependent — calibrating a threshold bakes in dataset artifacts.

**Cached-results eval loop.** `eval/generate_results.py` produces `results.jsonl` once; `eval/report.py` scores against gold in seconds without touching model weights. Decouples model latency from metric iteration.

## What shipped

- Six phases (parse → serving → eval → experiments → ColPali) against `BUILD_PLAN.md`.
- **153 tests green** (147 unittest + 6 fusion) — every stage covered with stub embedders/rerankers so CI needs zero weights.
- FastAPI (`api/`) with async ingest via `asyncio.to_thread`, optional `PRISM_INGEST_TOKEN` header gate, content-hashed upload paths (`sha256[:12]_filename.pdf`) so two same-named PDFs don't collide, `/health.n_indexed` for corpus visibility.
- Streamlit UI (`ui/`) with per-request retrieval-mode / rrf_k / rerank levers in the sidebar.
- Dockerfile + docker-compose (persistent Chroma + shared HF model cache); UI depends on API `service_healthy` with a 180 s cold-start window for BGE-M3.
- Ablation runner (`eval/ablations.py`) — one `PrismPipeline` built, config mutated per entry, `{name}.timings.json` + `comparison.md` + `comparison.json` per sweep, ColPali-only override keys enforced.
- ColPali retriever with build / load / search / persistence + a force-overwrite guard.

## Live-run numbers

Docling paper (arXiv 2408.09869v3), 12-question gold set, `demo/`:

| config | table hit@k | text hit@k | overall recall@k |
|---|---|---|---|
| hybrid + rerank | **1.000** | 0.571 | **0.750** |
| hybrid, no rerank | 0.400 | 0.571 | 0.500 |
| dense only | 1.000 | 0.429 | 0.688 |
| sparse only | 0.400 | 0.286 | 0.375 |

Cross-encoder rerank is the single largest lever — recovers table hit@k from 40 % to 100 % without giving up text. Latency: 45 ms p50 retrieve (dense-only); 100 ms p50 retrieve + 1.6 s p50 rerank (hybrid+rerank). Full sweep artifacts in `demo/ablation_results/`.

**Head-to-head vs. ColPali (vision-native)** on `demo/gold_head2head.jsonl` — same 12 questions, dual gold alternates (`::text::N` / `::table::N` + `::page::N`) so both retrievers score under the same match rule:

| retriever | table hit@k | text hit@k | overall recall@k |
|---|---|---|---|
| Hybrid (BM25 + BGE-M3 + reranker) | 1.000 | 0.571 | 0.375 |
| ColPali (ColSmol-500M page-images) | 1.000 | **1.000** | **0.500** |

Both retrievers hit tables 100 %. ColPali's page-level vision retrieval ignores chunk boundaries so it wins on text hit@k; hybrid pulls chunk-parented text and misses when the gold answer straddles the chunker. Recipe + interpretation in `demo/README.md § Live head-to-head numbers`.

## Known scoped debt

- **ColPali live head-to-head** now runs from an isolated `.venv-colpali` (Python 3.12 + colpali-engine 0.3.17) driving `vidore/colSmol-500M` via `ColIdefics3` — the ~500M distill fits inside the 20 GiB MPS ceiling that ColPali-v1.3 (3B) blew through on the transformers ≥ 5.3 loss regression. Isolating the venv sidesteps the FlagEmbedding 1.4 / transformers < 5 conflict on the hybrid side.
- Multi-worker uvicorn deploys can point `HybridIndex` at a standalone chromadb server via `PRISM_CHROMA_MODE=http`; `docker-compose.chroma-server.yml` layers the service alongside `api` + `ui` so SQLite locks don't race.
- `PrismConfig` is a single 20-field frozen dataclass. Splitting into `Retrieval` / `Generation` / `Ingest` gets painful past 30 fields — declined for now on YAGNI.
- `HybridIndex` is a god-class (persistence + retrieval + state). `DenseRetriever` / `SparseRetriever` / `HybridRetriever` split is cheap now, expensive later — declined until a second dense/sparse composition materializes.

Each was surfaced by an Oracle self-audit; the two remaining are declined-YAGNI splits, not blockers.
