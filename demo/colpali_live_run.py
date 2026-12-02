"""ColPali live head-to-head runner (isolated venv only).

Runs in .venv-colpali (Python 3.12 + transformers>=5.3 + colpali-engine 0.3.17)
where the main .venv can't go without breaking FlagEmbedding. Renders demo PDF
pages, embeds them via a small ColVLM, scores each gold query, and writes a
results.jsonl compatible with eval/report.py in the main .venv.

Model choice via PRISM_COLPALI_LIVE_MODEL env, default vidore/colSmol-500M
(fits in MPS 20 GiB; ColPali-v1.3 OOMs there). Uses ColIdefics3 for the
Idefics3-family models and ColPali for the paligemma family; auto-detects by
substring.

Output row shape matches eval/dump.py dump_result_row: id, question, answer
(empty here, retrieval-only), contexts, retrieved [{doc_id, score, meta}].
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pypdfium2
import torch
from PIL import Image  # noqa: F401 (imported for side-effect: pypdfium wants it)


REPO_ROOT = Path(__file__).resolve().parent.parent
GOLD_PATH = REPO_ROOT / "demo" / "gold_head2head.jsonl"
PDF_PATH = REPO_ROOT / "demo" / "paper.pdf"
OUT_PATH = REPO_ROOT / "demo" / "results_colpali.jsonl"

MODEL_NAME = os.environ.get("PRISM_COLPALI_LIVE_MODEL", "vidore/colSmol-500M")
RENDER_SCALE = float(os.environ.get("PRISM_COLPALI_RENDER_SCALE", "1.5"))
BATCH_SIZE = int(os.environ.get("PRISM_COLPALI_BATCH_SIZE", "2"))
K_FINAL = int(os.environ.get("PRISM_COLPALI_K_FINAL", "5"))


def _select_device() -> str:
    if os.environ.get("PRISM_COLPALI_FORCE_CPU") == "1":
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_model_and_processor(name: str, device: str):
    lname = name.lower()
    if "idefics" in lname or "smol" in lname:
        from colpali_engine.models import ColIdefics3 as ModelCls
        from colpali_engine.models import ColIdefics3Processor as ProcCls
    elif "modernvbert" in lname:
        from colpali_engine.models import ColModernVBert as ModelCls
        from colpali_engine.models import ColModernVBertProcessor as ProcCls
    elif "qwen" in lname:
        from colpali_engine.models import ColQwen2_5 as ModelCls
        from colpali_engine.models import ColQwen2_5_Processor as ProcCls
    else:
        from colpali_engine.models import ColPali as ModelCls
        from colpali_engine.models import ColPaliProcessor as ProcCls

    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    model = ModelCls.from_pretrained(name, torch_dtype=dtype, device_map=device).eval()
    proc = ProcCls.from_pretrained(name)
    return model, proc


def _render_pages(pdf_path: Path, scale: float):
    doc = pypdfium2.PdfDocument(str(pdf_path))
    try:
        for i in range(len(doc)):
            page = doc.get_page(i)
            try:
                pil = page.render(scale=scale).to_pil()
                yield i + 1, pil
            finally:
                page.close()
    finally:
        doc.close()


def _embed_pages(model, proc, device: str, pages: list):
    embeddings = []
    n = len(pages)
    for start in range(0, n, BATCH_SIZE):
        batch_pages = pages[start : start + BATCH_SIZE]
        batch = proc.process_images([p for _, p in batch_pages]).to(device)
        with torch.no_grad():
            embs = model(**batch)
        for local_i, emb in enumerate(embs):
            page_no, _ = batch_pages[local_i]
            embeddings.append((page_no, emb.detach().cpu()))
        print(f"  embed pages {start + 1}-{start + len(batch_pages)} of {n}", file=sys.stderr)
    return embeddings


def _load_gold(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(json.loads(line))
    return rows


def _score_queries(model, proc, device: str, queries: list, page_embs, k_final: int):
    page_nos = [p for p, _ in page_embs]
    doc_stack = [e for _, e in page_embs]
    all_hits: list[list[tuple[int, float]]] = []
    for start in range(0, len(queries), BATCH_SIZE):
        batch_qs = queries[start : start + BATCH_SIZE]
        batch = proc.process_queries(batch_qs).to(device)
        with torch.no_grad():
            q_embs = model(**batch)
        stacked = [d.to(device) for d in doc_stack]
        scores = proc.score_multi_vector(q_embs, stacked)
        scores_cpu = scores.detach().cpu()
        for row in scores_cpu:
            row_np = row.numpy() if hasattr(row, "numpy") else row
            paired = list(zip(page_nos, [float(x) for x in row_np]))
            paired.sort(key=lambda t: t[1], reverse=True)
            all_hits.append(paired[:k_final])
        print(
            f"  scored queries {start + 1}-{start + len(batch_qs)} of {len(queries)}",
            file=sys.stderr,
        )
    return all_hits


def main() -> int:
    if not GOLD_PATH.exists():
        print(f"missing gold file: {GOLD_PATH}", file=sys.stderr)
        return 1
    if not PDF_PATH.exists():
        print(f"missing pdf: {PDF_PATH}", file=sys.stderr)
        return 1

    device = _select_device()
    print(f"[colpali-live] model={MODEL_NAME} device={device}", file=sys.stderr)

    gold = _load_gold(GOLD_PATH)
    print(f"[colpali-live] gold rows: {len(gold)}", file=sys.stderr)

    model, proc = _load_model_and_processor(MODEL_NAME, device)

    print("[colpali-live] rendering pages...", file=sys.stderr)
    pages = list(_render_pages(PDF_PATH, RENDER_SCALE))
    print(f"[colpali-live] rendered {len(pages)} pages", file=sys.stderr)

    print("[colpali-live] embedding pages...", file=sys.stderr)
    page_embs = _embed_pages(model, proc, device, pages)

    print("[colpali-live] scoring queries...", file=sys.stderr)
    hits_per_query = _score_queries(
        model, proc, device, [g["question"] for g in gold], page_embs, K_FINAL
    )

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for g, hits in zip(gold, hits_per_query):
            retrieved = [
                {
                    "doc_id": f"{PDF_PATH.name}::page::{page_no}",
                    "score": score,
                    "meta": {"retriever": "colpali", "page": page_no},
                }
                for page_no, score in hits
            ]
            row = {
                "id": g["id"],
                "question": g["question"],
                "answer": "",
                "contexts": [],
                "retrieved": retrieved,
            }
            f.write(json.dumps(row) + "\n")

    print(f"[colpali-live] wrote {len(gold)} rows -> {OUT_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
