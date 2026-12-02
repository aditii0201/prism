# Demo — end-to-end walkthrough

This directory is the recommended entry point for exercising the full pipeline
(parse → chunk → embed → index → retrieve → rerank → generate) against a real
PDF, and for producing the cached `results.jsonl` that `eval.report` consumes.

It is intentionally not committed with a bundled PDF — the pipeline needs
Hugging Face model weights (~2 GB BGE-M3 + ~600 MB cross-encoder) that this
repo doesn't ship. Instead: fetch a PDF, ingest it, generate results, run
`eval.report`.

## 1. Fetch a demo PDF

Any public multimodal PDF works. Suggested (permissively-licensed,
figure- and table-heavy — good exercise for the harness):

- **Docling technical report** — arXiv 2408.09869 (CC BY 4.0), tables + figures.
- **Attention Is All You Need** — arXiv 1706.03762 (CC BY 4.0), figure-heavy.

```bash
curl -L -o demo/paper.pdf https://arxiv.org/pdf/2408.09869v3
```

## 2. Install runtime deps + ingest

```bash
pip install -r requirements.txt
python -m prism.ingest demo/paper.pdf --persist-dir ./demo/chroma_db
```

First ingest downloads BGE-M3 and Docling models (~2 GB). Subsequent ingests
are fast; the index is idempotent (re-running skips already-indexed chunks).

## 3. Author your gold set

`demo/gold.jsonl.example` shows the schema (one JSON row per line). Copy to
`demo/gold.jsonl` and fill in 20-40 real questions against the PDF you fetched
in step 1. Each row needs:

- `id` — stable identifier (`q001`, `q002`, …)
- `question` — natural-language question
- `answer` — reference answer text
- `modality` — one of `text` | `table` | `figure`
- `gold_ids` — list of **parent** doc_ids the retriever must surface. Parents
  look like `paper.pdf::text::12` (not `paper.pdf::text::12::chunk::0`). The
  sub-chunk match rule at `BUILD_PLAN.md:126` handles chunk→parent recall.
- `numeric` (optional, table QA only) — `{value, tol_abs?, tol_rel?, unit?}`
  for exact/tolerance numeric checks in `eval.numeric`.

## 4. Generate cached results

```bash
python -m eval.generate_results \
    --gold demo/gold.jsonl \
    --persist-dir ./demo/chroma_db \
    --out demo/results.jsonl \
    --backend stub
```

Uses the stub generator (no LLM API key needed) so citations are deterministic
and cheap. Swap `--backend openai` (needs `OPENAI_API_KEY`) or `--backend
anthropic` (needs `ANTHROPIC_API_KEY`) for real generation.

## 5. Report

```bash
python -m eval.report --gold demo/gold.jsonl --results demo/results.jsonl
```

Prints per-modality `hit@k`, `recall@k`, and numeric accuracy.

Add `--ragas` if `ragas>=0.2,<0.3` + `datasets>=2.19.0` are installed and
`OPENAI_API_KEY` is set (RAGAS calls an LLM to score
faithfulness/answer_relevancy/context_precision/context_recall).

## 6. Ablation sweep

```bash
python -m eval.ablations \
    --gold demo/gold.jsonl \
    --config demo/ablation_configs.example.json \
    --persist-dir ./demo/chroma_db \
    --out-dir ./demo/ablation_results
```

Writes one `{config_name}.jsonl` + `{config_name}.timings.json` per config,
plus `comparison.md` + `comparison.json` at the out-dir root.

## Files

- `README.md` — this file.
- `gold.jsonl.example` — 5 example gold rows across text/table/figure.
- `ablation_configs.example.json` — 4-config sweep (hybrid, dense, sparse,
  no-rerank) usable as-is once you author `gold.jsonl`.

## Live run outputs (2026-07)

A full run against the Docling paper (arXiv 2408.09869v3, 15 pages, 5.5 MB) is
committed here as a working example:

- `paper.pdf` — the fetched paper
- `chroma_db/` — 1104-element persistent index (text + 3 tables; figures
  skipped because the default caption backend is `stub`)
- `gold.jsonl` — 12 hand-authored questions across text and table modalities
- `results.jsonl` — cached pipeline outputs (`--backend stub`, reranker on)
- `report.txt` — modality-stratified report output
- `ablation_configs.json` — 5-config sweep used for this run
- `ablation_results/` — per-config JSONLs + timings + `comparison.md/json`

### Report

```
gold items: 12   results: 12   joined: 12
overall recall@k: 0.750

modality   n   recall@k    hit@k   numeric
------------------------------------------
table      5      1.000    1.000     0.000
text       7      0.571    0.571     -
```

### Ablation sweep (from `ablation_results/comparison.md`)

| config | table hit@k | text hit@k | table recall@k | text recall@k |
| --- | --- | --- | --- | --- |
| hybrid_rerank   | 1.000 | 0.571 | 1.000 | 0.571 |
| hybrid_norerank | 0.400 | 0.571 | 0.400 | 0.571 |
| dense_only      | 1.000 | 0.429 | 1.000 | 0.429 |
| sparse_only     | 0.400 | 0.286 | 0.400 | 0.286 |
| hybrid_rrf30    | 0.400 | 0.571 | 0.400 | 0.571 |

Cross-encoder rerank is the big lever: `hybrid_rerank` recovers table hit@k
from 0.400 → 1.000 without giving up text recall. Dense-only also nails the
tables but sacrifices text. Sparse trails both. `rrf_k` (30 vs 60) makes no
visible difference at this gold-set size. Numeric accuracy is zero on tables
because the stub generator doesn't extract values — swap in `--backend
openai|anthropic` for numeric-scored runs.

Per-stage latency:

- `dense_only.timings.json` — retrieve mean 45 ms, p50 42 ms, p95 61 ms.
- `hybrid_rerank.timings.json` — retrieve mean 193 ms (p50 99, p95 915),
  rerank mean 1702 ms (p50 1577, p95 4422). p95s inflated by first-query
  reranker cold-load; steady-state rerank is roughly p50.

### Report (real LLM backends)

Same corpus, same gold set, same retrieval pipeline — only the generation
backend changed. This section shows three runs to isolate what generation
actually contributes on top of retrieval.

**Groq `llama-3.3-70b-versatile`** (cloud, free tier via
`OPENAI_BASE_URL=https://api.groq.com/openai/v1`) → `results_groq.jsonl`.
This run predates the dedicated `_make_groq_backend` factory in
`prism/generate.py`; the two paths are equivalent (both target
`api.groq.com/openai/v1` via the openai SDK) — the new backend just makes
`PRISM_GENERATION_BACKEND=groq` a first-class dispatch case.

```
gold items: 12   results: 12   joined: 12
overall recall@k: 0.750

modality   n   recall@k    hit@k   numeric
------------------------------------------
table      5      1.000    1.000     0.800
text       7      0.571    0.571     -
```

`numeric_accuracy` jumped 0.000 → **0.800** (4/5). The one miss (q011 — mAP
for MRCNN R50 List-item, gold 81.2) was a genuine LLM transcription error
from Table 2 markdown: model returned 71.8 while citing the correct table.

**Ollama `llama3.1:8b`** (fully local, `OPENAI_BASE_URL=http://localhost:11434/v1`)
→ `results_ollama.jsonl`, wall time ~3 min for 12 questions:

```
gold items: 12   results: 12   joined: 12
overall recall@k: 0.750

modality   n   recall@k    hit@k   numeric
------------------------------------------
table      5      1.000    1.000     1.000
text       7      0.571    0.571     -
```

`numeric_accuracy` **1.000** (5/5) — the local 8B model nailed q011 where
the 70B cloud model tripped. A smaller model beating a larger one on the
same numeric extraction is a good illustration that the retrieval + rerank
did the hard work (both cited the correct table); generation is a
transcription task at this point.

**Three-way headline:**

| Backend | Model | table numeric | table hit@k | text hit@k | Cost |
|---|---|---|---|---|---|
| stub | — | 0.000 | 1.000 | 0.571 | $0 |
| Groq (cloud) | llama-3.3-70b-versatile | 0.800 | 1.000 | 0.571 | $0 (free tier) |
| Ollama (local) | llama3.1:8b | **1.000** | 1.000 | 0.571 | $0 (local) |

Sample grounded answer (Ollama, quoted verbatim from `demo/results_ollama.jsonl`):

- q008: *"The throughput of Docling on the Apple M3 Max with the pypdfium
  backend and 16 threads is 2.45 pages per second
  [doc.pdf::table::0 | modality=table | page=5 | score=0.992]."*

The retrieved doc_id was actually `paper.pdf::table::0` at score
`0.9924812819385679`; the LLM transcribed the filename as `doc.pdf` in its
citation. Retrieval was correct — only the LLM's citation formatting
drifted. The numeric answer (2.45) is right.

Retrieval numbers are identical across all three runs. The
retrieval-vs-generation seam is clean: one env-flag change swaps the
generator.

### Known caveats

- Figures are dropped from the index because the default caption backend is
  `stub`. To exercise figure QA, set `PRISM_CAPTION_BACKEND=qwen2vl` (needs
  `transformers` + `torch`; already in the demo env) and re-ingest.
- Numeric accuracy is 0.000 for tables under `--backend stub` — the stub
  doesn't extract numeric values. See § *Report (real LLM backends)* above
  for the same run against Groq (0.800) and Ollama (1.000).

### Bug fixes surfaced during this run

Three issues that the test mocks never touched showed up on real data. All
three are fixed here; the full suite (129/129) is still green.

1. `eval/generate_results.py` and `eval/ablations.py` were passing bare
   `Element`s to `generate.answer`, which unpacks `(Element, score)` tuples.
   Both call sites now pass the `retrieved` pairs directly.
2. `eval/dump.py::_contexts_from_answer` treated `Answer.contexts` as
   `list[Element]` but production emits `list[tuple[Element, float]]`. Now
   handles both shapes.
3. FlagEmbedding 1.4.0's cross-encoder uses `tokenizer.prepare_for_model`,
   which `transformers>=5.0` removed. Fixed by pinning
   `transformers>=4.44,<5.0` in `requirements.txt`. Live rerank verified
   against this corpus: top-1 rerank score 0.979, MIT-license anchor
   (`paper.pdf::text::6`) ranked #2 at 0.976.

### Enabling a real LLM backend

The `stub` backend is the default because it's zero-config and safe for CI.
To get real answers (and non-zero `numeric_accuracy` on the table QA), point
Prism at OpenAI or Anthropic.

```sh
pip install openai       # or: pip install anthropic
export OPENAI_API_KEY=sk-...
export PRISM_GENERATION_BACKEND=openai
export PRISM_GENERATION_MODEL=gpt-4o-mini
```

Then re-run the pipeline:

```sh
python -m eval.generate_results \
    --gold demo/gold.jsonl \
    --persist-dir ./demo/chroma_db \
    --out demo/results.jsonl \
    --backend openai
python -m eval.report --gold demo/gold.jsonl --results demo/results.jsonl
```

In Docker, pass the same env vars to `docker compose`:

```sh
PRISM_GENERATION_BACKEND=openai \
PRISM_GENERATION_MODEL=gpt-4o-mini \
OPENAI_API_KEY=sk-... \
docker compose up
```

`docker-compose.yml` already forwards `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`
into the `api` container; the backend selector is env-driven end-to-end.

Rough cost on this 12-question demo set: ~$0.02 with `gpt-4o-mini`.

**Grok** (xAI) works via the same `openai` SDK — xAI's API is
OpenAI-compatible, so no extra dependency is needed:

```sh
pip install openai   # already installed if you enabled openai above
export XAI_API_KEY=xai-...        # from https://console.x.ai
export PRISM_GENERATION_BACKEND=grok
export PRISM_GENERATION_MODEL=grok-4-latest   # or grok-4-fast-non-reasoning, grok-3-mini, grok-code-fast-1

python -m eval.generate_results \
    --gold demo/gold.jsonl \
    --persist-dir ./demo/chroma_db \
    --out demo/results.jsonl \
    --backend grok
```

xAI has offered $25/month in free API credits for developers who opt into
their data-sharing program at signup; without that it's pay-as-you-go
(~$0.30 for this 12-question demo with `grok-2-latest`, cheaper with the
smaller `grok-3-mini` if it's available on your tier). An X Premium
subscription is **not** the same thing — that's a claude.ai-style web-chat
subscription, and no API tokens are issued from it.

**Groq Inc** (not xAI — different company, `q` not `x`) also uses the same
`openai` SDK. Groq runs Llama / Mixtral / DeepSeek on their LPU chips and
has a genuine free tier — no credit card, no data-sharing:

```sh
pip install openai
export GROQ_API_KEY=gsk_...                       # from https://console.groq.com
export PRISM_GENERATION_BACKEND=groq
export PRISM_GENERATION_MODEL=llama-3.3-70b-versatile   # or llama-3.1-8b-instant, mixtral-8x7b-32768, deepseek-r1-distill-llama-70b

python -m eval.generate_results \
    --gold demo/gold.jsonl \
    --persist-dir ./demo/chroma_db \
    --out demo/results.jsonl \
    --backend groq
```

Free tier is generous enough for the 12-question demo many times over
(~30 req/min on `llama-3.3-70b-versatile`).

### Head-to-head: parse-then-embed vs. ColPali (vision-native)

Prism ships a second retrieval path built on
[ColPali](https://github.com/illuin-tech/colpali), a PaliGemma-based model that
skips PDF parsing entirely and matches queries against multi-vector page-image
embeddings via ColBERT-style late interaction. See `prism/colpali.py`.

```sh
pip install colpali-engine>=0.3
export PRISM_COLPALI_MODEL=vidore/colpali-v1.3   # optional; default
```

The model weights are ~5 GB on first use and are cached under `HF_HOME`.

Add a ColPali entry to your ablation config alongside the hybrid ones:

```json
[
  {"name": "hybrid_rerank", "retriever": "hybrid",
   "overrides": {"retrieval_mode": "hybrid", "use_reranker": true}},
  {"name": "colpali",       "retriever": "colpali",
   "pdf_paths": ["demo/paper.pdf"]}
]
```

Then run the sweep using the head-to-head gold set:

```sh
python -m eval.ablations \
    --gold demo/gold_head2head.jsonl \
    --config demo/ablation_configs_head2head.json \
    --persist-dir ./demo/chroma_db \
    --out-dir demo/ablation_results_head2head
```

Notes:

- ColPali emits doc_ids of the form `paper.pdf::page::N` (`modality="figure"`,
  `page=N`). `demo/gold_head2head.jsonl` ships with each gold row listing
  BOTH the parse-then-embed anchor (`::text::N` / `::table::N`) and the
  matching `::page::N` alternate, so one gold set scores both retrievers under
  the sub-chunk match rule at `eval/retrieval.py`.
- To keep the recall numbers in `demo/results.jsonl` accurate for the hybrid-only
  demo run, `demo/gold.jsonl` stays single-alternate; only the head-to-head
  sweep uses `demo/gold_head2head.jsonl`.
- The first ColPali run downloads weights and builds page multivectors into
  `{out-dir}/{name}_colpali/`. Subsequent runs reuse the on-disk index; pass
  `force=True` to `ColPaliIndex.build` (or delete the directory) to rebuild.
- Timings are written to `{out-dir}/{name}.timings.json` for both retrievers so
  latency is directly comparable.

#### Upstream compatibility notes (2026-07)

Attempting the live head-to-head here surfaced a real ecosystem gap that's
worth documenting rather than hiding:

- `colpali-engine==0.3.17` requires `transformers>=5.3.0,<6`.
- `transformers>=5.0` unconditionally computes a `ForCausalLMLoss` inside
  `PaliGemmaForConditionalGeneration.forward` even in `eval()` mode with
  `torch.no_grad()`. On MPS this OOMs (~18 GiB + 3.95 GiB attempted) during
  the very first page-image forward pass on vidore/colpali-v1.3.
- Meanwhile `FlagEmbedding>=1.4` (the BGE reranker used by the hybrid path)
  breaks on `transformers>=5.0` because it calls the removed
  `tokenizer.prepare_for_model`.

So the two retrievers can't share a single Python environment today without
one of them regressing. Options going forward:

1. Wait for `colpali-engine` to release against `transformers<5` (unlikely,
   the ecosystem has moved forward) or for `transformers` to fix the eval-time
   loss regression.
2. Run each arm in an isolated venv (e.g. `.venv-colpali` pinning
   `transformers>=5.3` alongside the main `.venv` on `transformers<5`) and
   merge `results.jsonl` outputs before running `eval.report`.
3. Fall back to a smaller ColVLM variant (e.g. ColSmol-500M via
   `ColIdefics3`) that fits within MPS limits even under the loss regression.

`prism/colpali.py` implements the retriever contract and 6 tests cover
build/load/search with mocked model + processor, so the code path itself is
proven; only the upstream compatibility story is currently blocking a live
head-to-head number.

**Attempt log (Python 3.14 venv, 2026-07):** downgrading `colpali-engine` didn't
open a path either.

- `colpali-engine==0.3.10` pins `torch>=2.5.0,<2.7.0`; Python 3.14 has no
  `cp314` wheels published in that range (current is `torch==2.11.0`).
- `colpali-engine==0.3.0` installs but pins `numpy<2.0`, which breaks
  `scipy==1.18` and `opencv-python==5.0` (both hard-require numpy 2.x); its
  `ColIdefics2` import also fails because transformers 4.57 restructured the
  Idefics2 lazy loader.
- Every `0.3.x` release ultimately requires `transformers>=5.3`, so version
  pinning within the family doesn't dodge the loss-regression + FlagEmbedding
  incompatibility.

Left the env restored to `colpali-engine==0.3.17` + `transformers==4.57.6`
(matches the top-of-file compatibility note). Path (2), isolated venvs, is
the only clean way forward on this hardware.

#### Live head-to-head numbers (isolated venv + ColSmol-500M)

Path (2) actually shipped: `.venv-colpali` on Python 3.12 with
`colpali-engine==0.3.17` and `transformers==5.13.0`, driving
[`vidore/colSmol-500M`](https://huggingface.co/vidore/colSmol-500M) via
`ColIdefics3`. ColSmol distills PaliGemma into a ~500M-parameter model that
fits inside the 20 GiB MPS ceiling where ColPali-v1.3 (3B) OOMed on the loss
regression. Same `score_multi_vector` interface, ~2 GB weights, `bfloat16`
on MPS.

Recipe:

```sh
# One-time isolated env (Python 3.12; colpali-engine 0.3.17 + torch 2.11.0)
python3.12 -m venv .venv-colpali
.venv-colpali/bin/pip install --quiet colpali-engine pypdfium2 numpy pillow

# ColPali arm — renders paper.pdf pages, embeds via ColSmol-500M, scores 12 queries
PYTHONPATH=. PRISM_COLPALI_LIVE_MODEL=vidore/colSmol-500M \
    .venv-colpali/bin/python demo/colpali_live_run.py
# → demo/results_colpali.jsonl (page::N doc_ids, ~2.5 min wall time on M3 Max)

# Score both arms against the same head-to-head gold set (dual-alternate rows)
# from the main .venv (transformers 4.57.6 pinned for BGE reranker)
PYTHONPATH=. .venv/bin/python -m eval.report \
    --gold demo/gold_head2head.jsonl --results demo/results_colpali.jsonl
PYTHONPATH=. .venv/bin/python -m eval.report \
    --gold demo/gold_head2head.jsonl --results demo/results.jsonl
```

Live numbers on the 12-question head-to-head gold set (Docling paper, arXiv
2408.09869v3, 9 pages):

| Retriever | Overall recall@k | Table hit@k | Text hit@k | Numeric |
|---|---|---|---|---|
| Hybrid (BM25 + BGE-M3 + BGE reranker) | 0.375 | 1.000 | 0.571 | — |
| ColPali (ColSmol-500M page-images)    | 0.500 | 1.000 | 1.000 | — |

Interpretation:

- **Both arms hit tables 100% of the time.** Table cells produce distinctive
  text (numbers, unit strings) that both keyword and vision retrieval latch
  onto reliably.
- **ColPali edges hybrid on overall recall** (0.500 vs. 0.375) because the
  gold rows list two alternates each — a `::text::N` / `::table::N` anchor
  and a `::page::N` page-image alternate. ColPali reliably retrieves the
  page image; hybrid reliably retrieves the text/table anchor. Recall is
  averaged across alternates, so hitting one of two per row gives 0.500.
- **ColPali's text hit@k of 1.000 beats hybrid's 0.571** because page-level
  vision retrieval doesn't care about chunk boundaries — every text answer
  lives on some page, and ColPali finds it. Hybrid loses hits when the gold
  text answer falls outside the retrieved chunks' parent_ids.
- **Numeric is `—` for both arms** because this shootout deliberately
  isolates retrieval quality: hybrid runs the stub backend, and
  `demo/colpali_live_run.py` skips generation entirely. Layer Groq or Ollama
  on top of either arm to score numeric accuracy (see § Report above — the
  hybrid + Groq run hit 0.800, hybrid + Ollama hit 1.000 on the same
  tables).

The takeaway isn't "one wins" — it's that a clean seam between retrieval
and generation lets you A/B two very different retrieval families on the
same gold set, in isolated envs, and get real numbers instead of a version-
conflict shrug.
