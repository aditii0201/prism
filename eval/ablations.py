"""Phase-5 ablation runner: sweep a config matrix, print a comparison table.

Reads a JSON config file (list of ``{name, overrides}``), applies each override
onto ``PrismConfig.from_env()``, runs the retrieval + generation loop against
the same gold set, and prints a markdown table comparing per-modality hit@k
and recall@k across configs.

Allowed override keys are whitelisted so a typo never silently ignores a lever.
Assumes the corpus is already ingested into ``--persist-dir`` (see
``prism.ingest``).

CLI::

    python -m eval.ablations --gold gold.jsonl --config configs.json \\
        --persist-dir ./chroma_db --out-dir ./ablation_results/

Config JSON shape::

    [
      {"name": "hybrid+rerank",  "overrides": {"retrieval_mode": "hybrid"}},
      {"name": "dense-only",     "overrides": {"retrieval_mode": "dense"}},
      {"name": "sparse-only",    "overrides": {"retrieval_mode": "sparse"}},
      {"name": "no-rerank",      "overrides": {"use_reranker": false}}
    ]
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
from prism.timing import TimingRecorder

from .dump import dump_result_row
from .gold_set import load_gold_jsonl
from .report import ModalitySummary, load_results_jsonl, summarise_by_modality


_ALLOWED_KEYS = frozenset({
    "retrieval_mode", "use_reranker", "rrf_k",
    "k_each", "k_retrieve", "k_final",
    "generation_backend", "min_rerank_score",
    "target_tokens", "overlap_tokens",
})

_ALLOWED_RETRIEVERS = frozenset({"hybrid", "colpali"})

_COLPALI_ALLOWED_KEYS = frozenset({"k_final", "generation_backend"})


def _apply_overrides(cfg: PrismConfig, overrides: dict) -> PrismConfig:
    unknown = set(overrides) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(
            f"unknown config keys: {sorted(unknown)}. "
            f"Allowed: {sorted(_ALLOWED_KEYS)}"
        )
    return replace(cfg, **overrides)


def _validate_colpali_overrides(entry: dict) -> None:
    overrides = entry.get("overrides", {})
    ignored = set(overrides) - _COLPALI_ALLOWED_KEYS
    if ignored:
        raise ValueError(
            f"config {entry['name']!r} (retriever=colpali) has overrides "
            f"that ColPali ignores: {sorted(ignored)}. "
            f"Allowed for colpali: {sorted(_COLPALI_ALLOWED_KEYS)}"
        )


def _run_config(gold, out_path: Path, pipeline: PrismPipeline) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        for g in gold:
            retrieved = pipeline.query(g.question)
            ans = generate_answer(g.question, retrieved, config=pipeline.config)
            row = dump_result_row(g.id, g.question, ans, retrieved)
            f.write(json.dumps(row) + "\n")


def _open_colpali_index(entry: dict, out_dir: Path):
    from prism.colpali import ColPaliIndex, is_available

    if not is_available():
        raise RuntimeError(
            f"config {entry['name']!r} requests retriever='colpali' but "
            "colpali-engine is not installed. See requirements.txt."
        )
    index_dir = Path(entry.get("colpali_index_dir") or out_dir / f"{entry['name']}_colpali")
    model_name = entry.get("colpali_model")
    kwargs: dict = {"index_dir": index_dir}
    if model_name:
        kwargs["model_name"] = model_name
    index = ColPaliIndex(**kwargs)
    if not index._page_refs:
        pdf_paths_raw = entry.get("pdf_paths")
        if not pdf_paths_raw:
            raise ValueError(
                f"config {entry['name']!r} needs 'pdf_paths' on first build"
            )
        pdf_paths = [Path(p) for p in pdf_paths_raw]
        crops_dir = Path(entry.get("colpali_crops_dir") or index_dir / "page_crops")
        index.build(pdf_paths, crops_dir=crops_dir)
    return index


def _run_colpali_config(gold, out_path: Path, entry: dict, cfg: PrismConfig, out_dir: Path) -> TimingRecorder:
    timings = TimingRecorder()
    index = _open_colpali_index(entry, out_dir)
    k_final = cfg.k_final
    with open(out_path, "w", encoding="utf-8") as f:
        for g in gold:
            with timings.time("retrieve"):
                retrieved = index.search(g.question, k_final=k_final)
            with timings.time("generate"):
                ans = generate_answer(g.question, retrieved, config=cfg)
            row = dump_result_row(g.id, g.question, ans, retrieved)
            f.write(json.dumps(row) + "\n")
    return timings


def _summarise_run(name: str, summaries: list[ModalitySummary]) -> dict:
    return {
        "config": name,
        "modalities": {
            s.modality: {
                "n": s.n,
                "recall@k": s.recall_at_k,
                "hit@k": s.hit_at_k,
                "numeric": s.numeric_accuracy,
            }
            for s in summaries
        },
    }


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def build_comparison_markdown(rows: list[dict]) -> str:
    """Return the sweep comparison as a markdown table (also used for stdout + on-disk artifact)."""
    modalities = sorted({m for r in rows for m in r["modalities"]})
    header = ["config"]
    for m in modalities:
        header.append(f"{m} hit@k")
    for m in modalities:
        header.append(f"{m} recall@k")
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    for r in rows:
        cells = [r["config"]]
        for m in modalities:
            cells.append(_fmt(r["modalities"].get(m, {}).get("hit@k")))
        for m in modalities:
            cells.append(_fmt(r["modalities"].get(m, {}).get("recall@k")))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def print_comparison(rows: list[dict]) -> None:
    print(build_comparison_markdown(rows))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.ablations")
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--persist-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    configs = json.loads(args.config.read_text())
    if not isinstance(configs, list):
        raise ValueError("--config must be a JSON list of {name, overrides}")

    gold = load_gold_jsonl(args.gold)
    base_cfg = PrismConfig.from_env()
    pipeline: PrismPipeline | None = None
    rows: list[dict] = []
    for entry in configs:
        name = entry["name"]
        retriever = entry.get("retriever", "hybrid")
        if retriever not in _ALLOWED_RETRIEVERS:
            raise ValueError(
                f"config {name!r} has unknown retriever {retriever!r}. "
                f"Allowed: {sorted(_ALLOWED_RETRIEVERS)}"
            )
        if retriever == "colpali":
            _validate_colpali_overrides(entry)
        cfg = _apply_overrides(base_cfg, entry.get("overrides", {}))
        out_path = args.out_dir / f"{name}.jsonl"
        print(f"[run] {name} (retriever={retriever}) -> {out_path}", file=sys.stderr)

        if retriever == "hybrid":
            if pipeline is None:
                pipeline = PrismPipeline(persist_dir=args.persist_dir, config=cfg)
            pipeline.config = cfg
            pipeline.reset_timings()
            _run_config(gold, out_path, pipeline)
            timings_summary = pipeline.timings.summary()
        else:
            timings = _run_colpali_config(gold, out_path, entry, cfg, args.out_dir)
            timings_summary = timings.summary()

        timings_path = args.out_dir / f"{name}.timings.json"
        timings_path.write_text(json.dumps(timings_summary, indent=2))
        results = load_results_jsonl(out_path)
        summaries = summarise_by_modality(gold, results)
        rows.append(_summarise_run(name, summaries))

    markdown = build_comparison_markdown(rows)
    print(markdown)
    (args.out_dir / "comparison.md").write_text(markdown + "\n", encoding="utf-8")
    (args.out_dir / "comparison.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
