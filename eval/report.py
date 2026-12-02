"""Modality-stratified evaluation report — the Phase 3 DoD entry point.

Reads a gold set and a pre-computed results JSONL (question -> answer +
retrieved contexts), then prints per-modality metrics and (optionally)
judge-vs-human Cohen's kappa on a labelled subset.

Live pipeline runs are deferred: the CLI consumes cached results so eval is
fast and reproducible. Generate the cache once with your pipeline; iterate the
eval as often as you want.

Results JSONL row shape::

    {
      "id":         "q001",
      "answer":     "$42.5M",           # model's predicted answer
      "contexts":   ["Q4 revenue was $42.5M...", "..."],
      "retrieved":  [                    # for retrieval scoring
        {"doc_id": "report.pdf::table::0::chunk::0",
         "meta":   {"parent_id": "report.pdf::table::0"}}
      ]
    }

CLI::

    python -m eval.report --gold gold.jsonl --results results.jsonl \\
        [--judge-labels judge.jsonl] [--human-labels human.jsonl] [--ragas]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from .gold_set import GoldItem, iter_by_modality, load_gold_jsonl
from .judge import agreement_report, load_labels
from .numeric import numeric_match
from .retrieval import per_modality_retrieval, recall_at_k


@dataclass(frozen=True)
class RunResult:
    id: str
    answer: str
    contexts: list[str]
    retrieved: list[dict]


def load_results_jsonl(path: str | Path) -> dict[str, RunResult]:
    """Read cached pipeline outputs keyed by id. Last write wins on duplicates."""
    out: dict[str, RunResult] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            out[str(row["id"])] = RunResult(
                id=str(row["id"]),
                answer=str(row.get("answer", "")),
                contexts=list(row.get("contexts", [])),
                retrieved=list(row.get("retrieved", [])),
            )
    return out


@dataclass(frozen=True)
class ModalitySummary:
    modality: str
    n: int
    recall_at_k: float
    hit_at_k: float
    numeric_accuracy: float | None


def summarise_by_modality(
    gold: list[GoldItem], results: dict[str, RunResult]
) -> list[ModalitySummary]:
    """Per-modality retrieval + numeric-exactness aggregation over the joined set.

    ``numeric_accuracy`` is ``None`` when the modality has no items with a
    ``numeric`` gold value — the metric doesn't apply and 0.0 would misread as
    "0% correct".
    """
    by_mod = iter_by_modality(gold)
    scored_pairs = [
        (g, results[g.id].retrieved)
        for g in gold
        if g.id in results
    ]
    ret_scores = {s.modality: s for s in per_modality_retrieval(scored_pairs)}
    out: list[ModalitySummary] = []
    for modality, items in sorted(by_mod.items()):
        with_num = [(results[g.id].answer, g.numeric) for g in items if g.id in results and g.numeric is not None]
        num_acc: float | None = (
            sum(1 for pred, gold_n in with_num if numeric_match(pred, gold_n)) / len(with_num)
            if with_num
            else None
        )
        n_present = sum(1 for g in items if g.id in results)
        rs = ret_scores.get(modality)
        out.append(
            ModalitySummary(
                modality=modality,
                n=n_present,
                recall_at_k=rs.recall_at_k if rs else 0.0,
                hit_at_k=rs.hit_at_k if rs else 0.0,
                numeric_accuracy=num_acc,
            )
        )
    return out


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"


def _print_table(rows: list[ModalitySummary]) -> None:
    header = f"{'modality':<10} {'n':>4} {'recall@k':>10} {'hit@k':>8} {'numeric':>9}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.modality:<10} {r.n:>4} {r.recall_at_k:>10.3f} {r.hit_at_k:>8.3f} "
            f"{_fmt(r.numeric_accuracy):>9}"
        )


def _run_ragas_if_asked(
    gold: list[GoldItem], results: dict[str, RunResult]
) -> dict | None:
    from .ragas_eval import evaluate_rows, is_available

    if not is_available():
        print("[skip] RAGAS not installed; --ragas ignored.", file=sys.stderr)
        return None
    rows = [
        {
            "question": g.question,
            "answer": results[g.id].answer,
            "contexts": results[g.id].contexts,
            "ground_truth": g.answer,
        }
        for g in gold
        if g.id in results
    ]
    return evaluate_rows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.report")
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--judge-labels", type=Path, default=None)
    parser.add_argument("--human-labels", type=Path, default=None)
    parser.add_argument("--ragas", action="store_true")
    args = parser.parse_args(argv)

    gold = load_gold_jsonl(args.gold)
    results = load_results_jsonl(args.results)

    missing = [g.id for g in gold if g.id not in results]
    if missing:
        print(
            f"warning: {len(missing)}/{len(gold)} gold ids missing from results "
            f"(first: {missing[:3]})",
            file=sys.stderr,
        )

    scored_pairs = [(g, results[g.id].retrieved) for g in gold if g.id in results]
    overall_recall: float | None = (
        sum(recall_at_k(g.gold_ids, r) for g, r in scored_pairs) / len(scored_pairs)
        if scored_pairs
        else None
    )

    print(f"gold items: {len(gold)}   results: {len(results)}   joined: {len(scored_pairs)}")
    print(f"overall recall@k: {_fmt(overall_recall)}\n")

    _print_table(summarise_by_modality(gold, results))

    if args.ragas:
        ragas = _run_ragas_if_asked(gold, results)
        if ragas is not None:
            print("\nRAGAS (means):")
            for k, v in ragas.items():
                if k == "per_row":
                    continue
                print(f"  {k:<20} {_fmt(v) if v == v else '-'}")

    if args.judge_labels and args.human_labels:
        judge = load_labels(args.judge_labels)
        human = load_labels(args.human_labels)
        agreement = agreement_report(judge, human)
        print(
            f"\njudge-vs-human: n={agreement.n_aligned}  "
            f"raw={agreement.raw_agreement:.3f}  kappa={agreement.kappa:.3f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
