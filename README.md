# Prism — Multimodal Hybrid RAG

[![CI](https://github.com/aditibaghel0201/Prism/actions/workflows/ci.yml/badge.svg)](https://github.com/aditibaghel0201/Prism/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Parse → hybrid retrieve → rerank → grounded answer with citations, over complex
PDFs (text, tables, figures). Ships with an eval harness and a FastAPI +
Streamlit + Docker serving stack.

Every library was chosen by cloning the repo and inspecting the actual API —
not from memory. 153 tests across `tests/` cover the whole slice with stubs so
CI doesn't need model weights.

## Pipeline

```
PDF ─▶ parse.py (Docling)               layout-aware: text | tables(md) | figure crops
        │
        ├─ figures ─▶ caption.py (VLM)  Qwen2-VL local OR stub; SHA256-tagged cache
        │
        ▼
      chunk.py                          tiktoken cl100k_base, deterministic
        ▼
      index.py                          BGE-M3 dense + BM25 sparse (RRF-fused)
        │                                        └── + Chroma persistence
        ▼
      rerank.py (bge-reranker-v2-m3)     cross-encoder, joint (query, chunk) scoring
        ▼
      generate.py                        LLM answer + [doc_id] citations + refusal
```

## Component provenance (all verified by cloning)

| Stage | Library | Verified entry point |
|-------|---------|----------------------|
| Parse + tables + figure crops | **Docling** | `DocumentConverter().convert(src).document` → `.texts`, `.tables`, `.pictures` |
| Dense **and** sparse embedding | **BGE-M3** via FlagEmbedding | `FlagAutoModel.from_finetuned("BAAI/bge-m3")`, `encode(..., return_dense=True, return_sparse=True)` → `dense_vecs`, `lexical_weights` |
| Sparse BM25 leg | **rank-bm25** | `BM25Okapi(...).get_scores(...)` |
| Cross-encoder rerank | **bge-reranker-v2-m3** via FlagEmbedding | `FlagAutoReranker.from_finetuned(...)`, `.compute_score([[q, passage], ...])` |
| Fusion | *(ours)* | `fusion.reciprocal_rank_fusion` — unit-tested |
| Figure captioning | **Qwen2-VL** via transformers | `Qwen2VLForConditionalGeneration.from_pretrained(...)` — soft-imported |

## Library quickstart

```bash
pip install -r requirements.txt

# fast logic tests (no model weights needed)
PYTHONPATH=. python3 -m unittest discover tests -v
PYTHONPATH=. python3 tests/test_fusion.py

# end-to-end on a real PDF (BGE-M3 + reranker + Docling weights download from HF)
python3 - << 'PY'
from prism.pipeline import PrismPipeline
p = PrismPipeline(persist_dir="./chroma_db")
fresh, already = p.ingest("data/your_report.pdf")
print(f"indexed {fresh} new chunks, {already} already present")

ans = p.ask("What was Q4 revenue?")
print(ans.text)
for c in ans.citations:
    print(f"  [{c.modality} p.{c.page}] {c.doc_id}")
PY
```

## Docker quickstart

```bash
# Build once, then bring up API (:8000) + Streamlit UI (:8501)
docker compose up --build

# Point the UI browser at http://localhost:8501
# API OpenAPI docs at http://localhost:8000/docs

# Optional: pick a real LLM backend (default: stub)
export PRISM_GENERATION_BACKEND=openai
export OPENAI_API_KEY=sk-...
docker compose up
```

Volumes `chroma_db`, `figure_crops`, and `hf_cache` persist across restarts, so
weights aren't re-downloaded and the corpus survives `docker compose down`.

### Multi-worker safety (Chroma server)

The default compose file runs the API with Chroma's `PersistentClient` (SQLite),
which is safe for a single-worker uvicorn but not `--workers > 1`. For horizontal
scale, layer the override that swaps in a standalone Chroma server:

```bash
docker compose -f docker-compose.yml -f docker-compose.chroma-server.yml up
```

The api container gets `PRISM_CHROMA_MODE=http` + `PRISM_CHROMA_HOST=chroma`;
the `chroma` service runs `chromadb/chroma` on its own volume. The same env
vars work outside Docker — see `prism/index.py` docstring.

### ColPali head-to-head (isolated venv)

ColPali live numbers ship from an isolated `.venv-colpali` (Python 3.12 +
`colpali-engine` 0.3.17 driving `vidore/colSmol-500M` via `ColIdefics3`) because
`colpali-engine` needs `transformers>=5.3` while `FlagEmbedding` needs `<5`. The
smaller ColSmol distill fits in the 20 GiB MPS ceiling that ColPali-v1.3 (3B)
exhausted. See `demo/README.md` § Live head-to-head numbers for the recipe and
real numbers on the Docling paper.

## What's real vs. what's yours to finish

**Done and tested here** (153 tests):
- RRF + weighted fusion (`fusion.py`).
- Token-aware chunking (`chunk.py`, tiktoken cl100k_base — deterministic across
  environments so idempotent upsert actually works).
- Hybrid retrieval + **Chroma persistence** (`index.py`, in-memory OR persistent
  via `persist_dir=...`; arbitrary scalar metadata round-trips).
- Figure captioning (`caption.py`, Qwen2-VL local or `stub` for CI; cache keyed
  by `(backend, model, image_bytes)` so stub runs don't poison later real runs).
- Grounded generation (`generate.py`) — LLM answer + `[doc_id]` citations +
  refusal on empty context (the LLM also refuses via the system prompt).
- Unified ingest (`pipeline.py::ingest`, wrapped by the `prism.ingest` CLI):
  parse → caption → chunk → embed → upsert, idempotent when a `persist_dir` is
  set.
- Eval harness (`eval/`) — modality-stratified retrieval + numeric-exactness +
  optional RAGAS + optional LLM-judge vs. human agreement (Cohen's kappa).
- FastAPI backend (`api/`) with lifespan-loaded pipeline, `POST /ingest`,
  `POST /query`, `GET /health`.
- Streamlit UI (`ui/`) — PDF upload, question box, answers with source crops
  beside citations.
- Dockerfile + docker-compose (persistent Chroma + shared HF model cache).

**Runs on your machine (weights come from Hugging Face, unreachable in the build
sandbox):** Docling parsing, BGE-M3 embedding, cross-encoder reranking, Qwen2-VL
captioning. Code is written against the verified APIs; the model-backed path is
exercised end-to-end with stub embedders/rerankers in tests, and needs a real
PDF + weights for the live DoD.

**Deliberate seams (next steps):**
- Ablation runner over hybrid vs. dense-only vs. BM25-only, rerank on/off, RRF
  `k` sweep, with/without figure captions — `eval/ablations.py` handles all
  four levers today; live numbers pending a real corpus + gold set.
- ColPali vision-native retrieval is shipped as an alternate retriever
  (`prism/colpali.py`); ablation configs can dispatch on `retriever: "colpali"`
  for a head-to-head against parse-then-embed. Weights (~5 GB) are downloaded
  lazily on first build. See `demo/README.md`.

## Evaluation (`eval/`)

Modality-stratified retrieval + numeric-exactness + optional RAGAS + optional
LLM-judge vs. human agreement (Cohen's kappa). Live pipeline runs are decoupled
from the eval loop — you generate a cached `results.jsonl` once with your
pipeline, and iterate the eval as often as you want.

**Gold set** (`gold.jsonl`, one row per QA):
```json
{"id": "q001", "question": "What was Q4 revenue?", "answer": "$42.5M",
 "modality": "table", "gold_ids": ["report.pdf::table::0"],
 "numeric": {"value": 42.5, "tol_abs": 0.1}}
```
`gold_ids` reference **parent** elements (no `::chunk::N` suffix) — the sub-chunk
match rule at `BUILD_PLAN.md`:126 handles chunk-vs-parent recall accounting.

**Generate cached results** from a live pipeline (once per config):
```bash
python -m eval.generate_results \
    --gold gold.jsonl --out results.jsonl \
    --persist-dir ./chroma_db [--backend stub|openai|anthropic] [--k-final N]
```

**Score** (fast; no model weights):
```bash
python -m eval.report --gold gold.jsonl --results results.jsonl
# optional:
#   --ragas                          # requires `pip install ragas datasets`
#   --judge-labels judge.jsonl --human-labels human.jsonl   # both required for kappa
```

Prints per-modality `n / recall@k / hit@k / numeric_accuracy`, optionally the 4
RAGAS means, and — if both label files are provided — the raw agreement +
Cohen's kappa between judge and human labels.
