"""LLM-judge validation: binary correctness judgement + Cohen's kappa vs humans.

Two-phase workflow:
  1. Run the judge over a subset of the gold set to produce judge labels
     (0/1 = incorrect/correct). Use ``judge_correctness`` per item.
  2. Hand-label the same subset; store as ``{id: 0|1}`` JSONL.
  3. Compute ``cohen_kappa`` between judge labels and human labels.

Judge labels file format (one JSON object per line)::

    {"id": "q001", "label": 1}
    {"id": "q002", "label": 0}

Cohen's kappa is implemented in pure Python so ``sklearn`` doesn't join our
dependency tree.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .gold_set import GoldItem

LLMBackend = Callable[[str], str]


JUDGE_PROMPT = (
    "You are a strict grader. Given a question, a reference answer, and a "
    "predicted answer, respond with exactly YES if the predicted answer is "
    "correct (semantically matches the reference), or exactly NO otherwise.\n\n"
    "Question: {question}\n"
    "Reference: {reference}\n"
    "Predicted: {predicted}\n\n"
    "Reply with YES or NO only."
)


def judge_correctness(
    item: GoldItem, predicted: str, backend: LLMBackend
) -> int:
    """Ask ``backend`` if ``predicted`` matches ``item.answer``. Returns 1/0."""
    prompt = JUDGE_PROMPT.format(
        question=item.question, reference=item.answer, predicted=predicted
    )
    reply = backend(prompt).strip().upper()
    return 1 if reply.startswith("YES") else 0


def judge_all(
    items: list[GoldItem], predictions: dict[str, str], backend: LLMBackend
) -> dict[str, int]:
    """Judge every item that has a prediction. Missing predictions -> label 0."""
    labels: dict[str, int] = {}
    for it in items:
        pred = predictions.get(it.id, "")
        labels[it.id] = judge_correctness(it, pred, backend) if pred else 0
    return labels


def save_labels(path: str | Path, labels: dict[str, int]) -> None:
    """Write labels as JSONL, one row per id, in insertion order."""
    with open(path, "w", encoding="utf-8") as f:
        for id_, label in labels.items():
            f.write(json.dumps({"id": id_, "label": int(label)}) + "\n")


def load_labels(path: str | Path) -> dict[str, int]:
    """Read a labels JSONL; last write wins on duplicate ids."""
    out: dict[str, int] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            out[str(row["id"])] = int(row["label"])
    return out


def _align(a: dict[str, int], b: dict[str, int]) -> tuple[list[int], list[int]]:
    common = sorted(set(a) & set(b))
    return [a[i] for i in common], [b[i] for i in common]


def cohen_kappa(a: dict[str, int], b: dict[str, int]) -> float:
    """Cohen's kappa on the intersection of ids in ``a`` and ``b``.

    Kappa = (p_o - p_e) / (1 - p_e), where p_o is observed agreement and p_e is
    the chance-agreement baseline computed from each rater's marginal
    distribution. Returns 0.0 if fewer than 2 aligned items or if p_e == 1.
    """
    labels_a, labels_b = _align(a, b)
    n = len(labels_a)
    if n < 2:
        return 0.0
    categories = sorted(set(labels_a) | set(labels_b))
    idx = {c: i for i, c in enumerate(categories)}
    cm = [[0] * len(categories) for _ in categories]
    for x, y in zip(labels_a, labels_b):
        cm[idx[x]][idx[y]] += 1
    p_o = sum(cm[i][i] for i in range(len(categories))) / n
    row_marg = [sum(row) / n for row in cm]
    col_marg = [sum(cm[i][j] for i in range(len(categories))) / n for j in range(len(categories))]
    p_e = sum(r * c for r, c in zip(row_marg, col_marg))
    if p_e >= 1.0:
        return 0.0
    return (p_o - p_e) / (1.0 - p_e)


@dataclass(frozen=True)
class AgreementReport:
    n_aligned: int
    raw_agreement: float
    kappa: float


def agreement_report(judge: dict[str, int], human: dict[str, int]) -> AgreementReport:
    """Raw agreement + Cohen's kappa on the id intersection of the two label maps."""
    j, h = _align(judge, human)
    if not j:
        return AgreementReport(n_aligned=0, raw_agreement=0.0, kappa=0.0)
    raw = sum(1 for x, y in zip(j, h) if x == y) / len(j)
    return AgreementReport(
        n_aligned=len(j), raw_agreement=raw, kappa=cohen_kappa(judge, human)
    )
