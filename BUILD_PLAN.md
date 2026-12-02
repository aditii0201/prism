# Prism — Full Build Plan

Multimodal hybrid RAG over complex PDFs (text, tables, figures). This plan starts
from what already exists (a tested retrieval slice) and takes it to the deployed,
evaluated system: layout-aware parsing → figure captioning → hybrid retrieval →
cross-encoder reranking → grounded generation with source crops → modality-
stratified evaluation → containerized FastAPI + Streamlit app.

Every library in the stack was chosen by cloning and inspecting the repo, not
from memory. Phases are ordered so each one produces something demoable.

---

## Where things stand (Phase 0 — done)

- Verified the stack by cloning repos: Docling, MinerU, ColPali, M3DocRAG,
  FlagEmbedding (BGE-M3 + reranker), UniDoc-Bench.
- Built and **unit-tested** the retrieval core: `parse → hybrid retrieve → rerank`.
  - `fusion.py` (RRF + weighted) — 6/6 tests pass, incl. a real BM25 end-to-end.
  - `parse.py`, `embed.py`, `index.py`, `rerank.py`, `pipeline.py` — written
    against verified APIs; all compile; package imports without torch.
- Deliberate seams left open: figure captioning, Chroma persistence, generation,
  serving, evaluation.

**Definition of done (met):** hybrid retrieval logic proven in tests; model-backed
modules wired against real APIs.

---

## The one decision to make first: parse-then-embed vs. vision-native

Your resume describes **parse-then-embed** (Docling → text/tables/captions →
index). The ColPali/M3DocRAG line of work argues for **vision-native** (embed page
images directly, skip parsing). This is the most interview-defensible thing in the
project, so decide it deliberately:

- **Recommendation: build parse-then-embed as the spine** (matches your resume,
  gives clean table markdown for numeric eval, and is cheaper to run), **and add a
  vision-native retrieval path as an experiment in Phase 6**. That way your
  evaluation can *compare* the two — which is a stronger story than picking one
  blind.

Keep this in mind as you build: `index.py` is written so a second retriever
(ColPali) can slot in beside the BGE-M3 + BM25 legs later.

---

## Phase 1 — Complete the core retrieval pipeline

Goal: ingest a real corpus end to end and get sensible reranked chunks back,
persisted across restarts.

1. **Chunking** (`chunk.py`, new). Current `parse.py` emits one element per text
   item; real documents need token-aware chunking with overlap. Chunk text by
   ~300–500 tokens with ~50 overlap; keep each table as a single chunk (don't
   split a table); keep each figure caption as its own chunk. Carry `page` and
   `modality` through.
2. **Figure captioning** (`caption.py`, the existing seam). Send each figure crop
   to a VLM (Qwen2-VL locally, or a hosted vision model). Store the caption as the
   figure element's `text` so it becomes indexable. Cache captions by image hash.
3. **Chroma persistence** (swap the in-memory array in `index.py`). Store BGE-M3
   dense vectors + metadata (doc_id, modality, page, source crop path) in a
   persistent Chroma collection. Keep BM25 in-process (rebuild on load) or persist
   the tokenized corpus.
4. **Ingestion CLI** (`ingest.py`, new). `python -m prism.ingest ./corpus/*.pdf`
   → parse, caption, embed, upsert to Chroma. Idempotent (skip already-ingested).

**Definition of done:** ingest a 20–50 page multi-table/figure PDF; a query
returns reranked chunks spanning all three modalities; index survives a restart.

**Risks:** VLM captioning is the slow/expensive step — batch it and cache hard.
Table markdown from Docling can be noisy on merged cells — spot-check a few.

---

## Phase 2 — Grounded generation with source crops

Goal: turn retrieval into answers, with the source table/figure shown alongside —
the headline feature from your resume.

1. **Answer module** (`generate.py`, new). Reranked chunks + question → LLM answer.
   Prompt template that (a) instructs the model to answer only from context, (b)
   cite which chunk(s) it used, (c) say "not in the documents" when unsupported.
2. **Provenance** — return, with each answer, the source chunk's `modality`,
   `page`, and for tables/figures the **image crop path** already captured in
   `parse.py`. This is what the Streamlit UI will render next to the answer.
3. **Table QA path** — when the top chunk is a table, pass the table markdown and
   nudge the model toward exact numeric extraction. This feeds the numeric-
   exactness eval in Phase 3.
4. **Config** — one place for model names, top-k values, RRF `k`, temperature.

**Definition of done:** ask a question whose answer lives in a table → get the
correct number *and* the cropped table image; ask an unanswerable question → get a
clean refusal.

**Risks:** grounding/faithfulness — the model may answer from priors. Phase 3's
faithfulness metric is how you catch this; don't skip ahead without it.

---

## Phase 3 — Evaluation harness (build early, not last)

Goal: measurable, modality-stratified quality. This is a differentiator and maps
directly to your resume's eval claims.

1. **Gold set** — 40–80 QA pairs over your corpus, each tagged by modality (text /
   table / figure) and with a reference answer + reference source chunk. Either
   hand-author or adapt a slice of **UniDoc-Bench** (note its CC-BY-NC license).
2. **RAGAS metrics** (`eval/ragas_eval.py`) — faithfulness, answer relevance,
   context precision, context recall. Reuse the pattern from UniDoc-Bench's
   `evaluation_ragas.py` (which you cloned and confirmed uses these exact metrics).
3. **Numeric-exactness** (`eval/numeric.py`) — for table/number answers, exact or
   tolerance-based match against the reference number, separate from RAGAS.
4. **Modality-stratified report** — break every metric down by text / table /
   figure so you can see *where* the system is weak (usually figures).
5. **LLM-judge validation** — on a subset, collect a few human labels and measure
   agreement (e.g. Cohen's κ) between the LLM judge and humans. This substantiates
   the resume line "validated the LLM judge against human labels."

**Definition of done:** one command prints a table of metrics per modality plus
judge-vs-human agreement on the validation subset.

**Risks:** LLM-judge bias/variance — fix the judge model + prompt, report
agreement honestly, don't cherry-pick.

### Sub-chunk match rule (recall accounting)

Gold-set entries reference a parent element by its parse-time `doc_id` (e.g.
`report.pdf::text::12`). At retrieval time, that element may have been split by
`chunk_elements` into `report.pdf::text::12::chunk::0`, `...::chunk::1`, …
The rule for computing context recall / hit@k against these gold ids:

- **A retrieved chunk counts as a hit for a gold parent id iff its `doc_id`
  equals the gold id, OR its `meta["parent_id"]` equals the gold id.**
- Multiple retrieved sub-chunks of the same parent count as **one** hit, not N
  (any-sub-chunk semantics). This avoids inflating recall by simply retrieving
  overlapping windows of the same source paragraph.
- Tables and figures are never split (see `chunk.py`), so their gold ids match
  exactly with no parent-id resolution.

Rationale: strict "must retrieve exactly this doc_id" penalises any tuning of
`target_tokens` / `overlap_tokens` even when the correct content was retrieved;
"every sub-chunk of the same parent is a separate hit" rewards splitting a
paragraph into more chunks. Any-sub-chunk with dedup captures "we found the
right source" without either distortion.

---

## Phase 4 — Serving: FastAPI + Streamlit + Docker

Goal: the containerized app your resume describes.

1. **FastAPI backend** (`api/`) — `POST /ingest` (upload PDF), `POST /query`
   (question → answer + provenance + crop paths), `GET /health`. Load models once
   at startup.
2. **Streamlit frontend** (`ui/`) — upload a PDF, ask a question, render the answer
   with the **source table/figure crop shown beside it** and page number.
3. **Dockerfile** — one image for the app; mount a volume for the Chroma store and
   model cache so weights aren't re-downloaded.
4. **docker-compose** — app + persistent Chroma; env-configurable model names.

**Definition of done:** `docker compose up`, open the UI, upload a PDF, ask a
question, see the answer with its source crop — all from the container.

**Risks:** image size and model download time. Use a model-cache volume; consider
a hosted model for generation to keep the image lean.

---

## Phase 5 — Experiments & hardening (the resume's "controlled experiments")

Goal: the ablations that make table/figure accuracy claims credible.

1. **Ablations**, each measured on the Phase 3 harness:
   - hybrid vs. dense-only vs. BM25-only (does fusion actually help?)
   - rerank vs. no-rerank (how much does the cross-encoder buy you?)
   - RRF `k` and top-k sweeps
   - with vs. without figure captions (isolates figure-QA lift)
2. **Vision-native comparison** — ColPali retriever shipped in
   `prism/colpali.py`; `eval/ablations.py` dispatches on `retriever: "colpali"`
   so it can be run head-to-head with parse-then-embed on the same gold set.
   Live numbers ship via an isolated `.venv-colpali`; see `demo/README.md`
   § Live head-to-head numbers.
3. **Latency/cost** — measure per-stage latency; batch embeddings; cache captions
   and query embeddings.
4. **Polish** — README with architecture diagram, a short demo (GIF or Loom), and
   a one-page writeup of the eval results and the parse-vs-vision finding.

**Definition of done:** a results table showing each component's contribution, a
head-to-head parse-vs-vision code path, and a clean demo. The parse-vs-vision
*live* number ships via an isolated `.venv-colpali` (Python 3.12 +
`colpali-engine` 0.3.17 + ColSmol-500M via ColIdefics3) driving
`demo/colpali_live_run.py`; see `demo/README.md` § Live head-to-head numbers
for the recipe and real numbers. The retriever contract itself is covered by
7 mocked tests in `tests/test_colpali.py` (build/load/search + force-overwrite
guard).

---

## Suggested milestone sequence

| Milestone | Phases | Demoable outcome |
|-----------|--------|------------------|
| M1 — Retriever complete | 1 | Ingest a real PDF; get reranked multimodal chunks, persisted |
| M2 — It answers | 2 | Correct answer + source crop for a table question |
| M3 — It's measured | 3 | Per-modality metrics + judge-vs-human agreement |
| M4 — It's an app | 4 | `docker compose up` → working UI with source crops |
| M5 — It's proven | 5 | Ablation table + parse-vs-vision comparison + demo |

Ship M1→M2→M3 before touching M4. Evaluation (M3) before serving (M4) is
deliberate: you want to know it works before you wrap it in a UI.

---

## Final target module layout

```
prism/
  prism/
    parse.py        ✅ Docling → modality-tagged elements
    chunk.py        ⬜ token-aware chunking (Phase 1)
    caption.py      ⬜ VLM figure captioning (Phase 1)
    embed.py        ✅ BGE-M3 dense + sparse
    index.py        ✅→⬜ hybrid retrieve; add Chroma persistence (Phase 1)
    rerank.py       ✅ cross-encoder
    generate.py     ⬜ grounded answer + provenance (Phase 2)
    pipeline.py     ✅→⬜ extend through generation
    ingest.py       ⬜ corpus ingestion CLI (Phase 1)
    config.py       ⬜ central config (Phase 2)
  eval/
    ragas_eval.py   ⬜ RAGAS metrics (Phase 3)
    numeric.py      ⬜ numeric-exactness (Phase 3)
    report.py       ⬜ modality-stratified report + judge validation (Phase 3)
  api/              ⬜ FastAPI (Phase 4)
  ui/               ⬜ Streamlit (Phase 4)
  tests/            ✅ test_fusion.py (add per-module tests as you go)
  Dockerfile        ⬜ (Phase 4)
  docker-compose.yml ⬜ (Phase 4)
```

✅ built & tested · ✅→⬜ exists, needs extension · ⬜ to build

---

## Guiding principles

- **Verify, don't assume** — the habit that got the stack right (cloning repos,
  reading source) applies to your own code too: test each module as you add it.
- **Evaluate before you serve** — M3 before M4.
- **Keep tables as markdown** end to end so numbers survive for exact-match eval.
- **Cache the expensive stuff** — figure captions and embeddings.
- **Make the fork a feature** — parse-then-embed vs. vision-native, compared with
  data, is the strongest thing you can say about this project in an interview.
