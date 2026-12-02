"""Gold-set schema and JSONL loader.

A gold item pairs a question with its reference answer AND the parse-time
``doc_id``(s) of the source element(s) that contain the answer. Retrieval is
scored against those doc_ids using the sub-chunk match rule in BUILD_PLAN.md
(any-sub-chunk with dedup), so gold_ids MUST reference parent elements, not
chunk suffixes like ``::chunk::2``.

JSONL row shape (one JSON object per line)::

    {
      "id": "q001",
      "question": "What was Q4 2024 revenue?",
      "answer": "$42.5M",
      "modality": "table",             # text | table | figure
      "gold_ids": ["report.pdf::table::0"],
      "numeric": {                     # optional; used by eval.numeric
        "value": 42.5,
        "tol_abs": 0.1,
        "tol_rel": null,
        "unit": "M"
      }
    }
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

Modality = Literal["text", "table", "figure"]
_ALLOWED_MODALITIES: frozenset[str] = frozenset({"text", "table", "figure"})


@dataclass(frozen=True)
class NumericAnswer:
    value: float
    tol_abs: float | None = None
    tol_rel: float | None = None
    unit: str | None = None


@dataclass(frozen=True)
class GoldItem:
    id: str
    question: str
    answer: str
    modality: Modality
    gold_ids: tuple[str, ...]
    numeric: NumericAnswer | None = None
    meta: dict = field(default_factory=dict)


def _parse_numeric(raw: dict) -> NumericAnswer:
    if "value" not in raw:
        raise ValueError("numeric.value is required when 'numeric' is set")
    return NumericAnswer(
        value=float(raw["value"]),
        tol_abs=float(raw["tol_abs"]) if raw.get("tol_abs") is not None else None,
        tol_rel=float(raw["tol_rel"]) if raw.get("tol_rel") is not None else None,
        unit=raw.get("unit"),
    )


def _parse_row(row: dict, *, lineno: int) -> GoldItem:
    for required in ("id", "question", "answer", "modality", "gold_ids"):
        if required not in row:
            raise ValueError(f"line {lineno}: missing '{required}'")
    if row["modality"] not in _ALLOWED_MODALITIES:
        raise ValueError(
            f"line {lineno}: modality must be one of {sorted(_ALLOWED_MODALITIES)}, "
            f"got {row['modality']!r}"
        )
    gold_ids = row["gold_ids"]
    if not isinstance(gold_ids, list) or not gold_ids:
        raise ValueError(f"line {lineno}: gold_ids must be a non-empty list")
    for gid in gold_ids:
        if "::chunk::" in gid:
            raise ValueError(
                f"line {lineno}: gold_id {gid!r} references a chunk suffix; "
                "gold_ids must be parent doc_ids (see BUILD_PLAN sub-chunk match rule)"
            )
    numeric = _parse_numeric(row["numeric"]) if row.get("numeric") else None
    return GoldItem(
        id=str(row["id"]),
        question=str(row["question"]),
        answer=str(row["answer"]),
        modality=row["modality"],
        gold_ids=tuple(gold_ids),
        numeric=numeric,
        meta=dict(row.get("meta") or {}),
    )


def load_gold_jsonl(path: str | Path) -> list[GoldItem]:
    """Parse a gold-set JSONL file. Raises ValueError on the first bad row."""
    items: list[GoldItem] = []
    seen: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            item = _parse_row(row, lineno=lineno)
            if item.id in seen:
                raise ValueError(f"line {lineno}: duplicate id {item.id!r}")
            seen.add(item.id)
            items.append(item)
    return items


def iter_by_modality(items: Iterable[GoldItem]) -> dict[str, list[GoldItem]]:
    """Group items by modality; empty modalities are omitted."""
    out: dict[str, list[GoldItem]] = {}
    for it in items:
        out.setdefault(it.modality, []).append(it)
    return out
