# demo/ablation_configs_head2head.json

Config file for `eval.ablations` demonstrating a head-to-head sweep between the
hybrid retriever and ColPali on the same gold set. Two entries:

- `hybrid_rerank` (retriever=hybrid, RRF k=60 with cross-encoder rerank)
- `colpali` (retriever=colpali, indexes `demo/paper.pdf`)

## When to use this

Only useful if you have a Python env where `colpali-engine` and `FlagEmbedding`
coexist — which does not work on Python 3.14 today (see `demo/README.md`
§ Upstream compatibility notes for the three-way `colpali-engine` /
`transformers` / `FlagEmbedding` version conflict).

## What we actually use for live head-to-head numbers

The live head-to-head shipped in this repo uses an **isolated venv** approach
instead:

- `.venv-colpali` (Python 3.12 + `colpali-engine` 0.3.17) drives
  `demo/colpali_live_run.py` → writes `demo/results_colpali.jsonl`.
- Main `.venv` (Python 3.14 + `FlagEmbedding` + hybrid stack) generates
  `demo/results.jsonl` for the hybrid arm.
- Both results are scored against `demo/gold_head2head.jsonl` via
  `eval.report` and compared.

See `demo/README.md` § Live head-to-head numbers for the reproducible recipe
and the actual numbers.

Keep this config file around for the day the upstream ecosystem unblocks a
single-venv sweep.
