"""Ingest CLI: thin wrapper around ``PrismPipeline.ingest``.

Usage:
    python -m prism.ingest [flags] file1.pdf file2.pdf ...

The pipeline handles parse -> caption -> chunk -> embed -> upsert; this module
only translates argparse flags into ``PrismConfig`` overrides so CLI and library
share a single ingest implementation.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .config import PrismConfig
from .pipeline import PrismPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="prism.ingest")
    parser.add_argument("pdfs", nargs="+", type=Path)
    parser.add_argument("--persist-dir", type=Path, default=None)
    parser.add_argument("--figure-crops-dir", type=Path, default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--no-captions", action="store_true")
    parser.add_argument("--target-tokens", type=int, default=None)
    parser.add_argument("--overlap-tokens", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = PrismConfig.from_env()
    overrides = {}
    if args.persist_dir is not None:
        overrides["persist_dir"] = args.persist_dir
    if args.figure_crops_dir is not None:
        overrides["figure_crops_dir"] = args.figure_crops_dir
    if args.collection is not None:
        overrides["collection_name"] = args.collection
    if args.target_tokens is not None:
        overrides["target_tokens"] = args.target_tokens
    if args.overlap_tokens is not None:
        overrides["overlap_tokens"] = args.overlap_tokens
    if overrides:
        cfg = replace(cfg, **overrides)

    persist_dir = cfg.persist_dir if args.persist_dir is None else args.persist_dir
    pipeline = PrismPipeline(persist_dir=persist_dir, config=cfg)

    total_fresh = 0
    total_skipped = 0
    for pdf in args.pdfs:
        if not pdf.exists():
            print(f"[skip] {pdf}: not found", file=sys.stderr)
            continue
        fresh, already = pipeline.ingest(
            pdf, caption_figures=not args.no_captions
        )
        total_fresh += fresh
        total_skipped += already
        print(f"[ingest] {pdf.name}: +{fresh} new, {already} already present")

    print(
        f"[done] {total_fresh} indexed, {total_skipped} skipped, "
        f"persist_dir={persist_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
