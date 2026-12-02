"""Run PrismPipeline over a gold set and write results.jsonl.

The eval loop reads a cached results file rather than calling the pipeline
live — see ``eval.report``. This module is the canonical way to produce that
cache so every ablation config emits the same row shape (via ``eval.dump``).

CLI::

    python -m eval.generate_results \\
        --gold gold.jsonl --out results.jsonl \\
        --persist-dir ./chroma_db \\
        [--backend stub|openai|anthropic] [--k-each N] [--k-retrieve N] [--k-final N]

Assumes the corpus has already been ingested into ``--persist-dir`` via
``python -m prism.ingest`` — this loop only retrieves + answers.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from prism.config import PrismConfig
from prism.generate import answer as generate_answer
from prism.pipeline import PrismPipeline

from .dump import dump_result_row
from .gold_set import load_gold_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.generate_results")
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--persist-dir", required=True, type=Path)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--backend", default=None,
                        help="stub | openai | anthropic (default: config)")
    parser.add_argument("--k-each", type=int, default=None)
    parser.add_argument("--k-retrieve", type=int, default=None)
    parser.add_argument("--k-final", type=int, default=None)
    parser.add_argument("--mode", default=None,
                        choices=["hybrid", "dense", "sparse"],
                        help="retrieval mode (default: config)")
    parser.add_argument("--rrf-k", type=int, default=None,
                        help="RRF decay parameter for hybrid fusion")
    parser.add_argument("--no-rerank", action="store_true",
                        help="skip cross-encoder reranker")
    args = parser.parse_args(argv)

    gold = load_gold_jsonl(args.gold)
    cfg = PrismConfig.from_env()
    overrides: dict = {}
    if args.backend:
        overrides["generation_backend"] = args.backend
    if args.collection:
        overrides["collection_name"] = args.collection
    if args.k_each is not None:
        overrides["k_each"] = args.k_each
    if args.k_retrieve is not None:
        overrides["k_retrieve"] = args.k_retrieve
    if args.k_final is not None:
        overrides["k_final"] = args.k_final
    if args.mode is not None:
        overrides["retrieval_mode"] = args.mode
    if args.rrf_k is not None:
        overrides["rrf_k"] = args.rrf_k
    if args.no_rerank:
        overrides["use_reranker"] = False
    if overrides:
        cfg = replace(cfg, **overrides)

    pipeline = PrismPipeline(persist_dir=args.persist_dir, config=cfg)

    written = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for g in gold:
            retrieved = pipeline.query(g.question)
            ans = generate_answer(g.question, retrieved, config=cfg)
            row = dump_result_row(g.id, g.question, ans, retrieved)
            f.write(json.dumps(row) + "\n")
            written += 1

    print(f"[done] {written} results -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
