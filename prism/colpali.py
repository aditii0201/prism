"""Vision-native retrieval via ColPali (page-image multivectors, late interaction).

This is the counterpart to :class:`prism.index.HybridIndex`: rather than parsing
PDFs into text/table/figure chunks and indexing them with BGE-M3 + BM25, ColPali
treats each page as a single image and stores a *multi-vector* embedding for it.
Retrieval compares a query multivector to page multivectors via ColBERT-style
late interaction (MaxSim), implemented by ``processor.score_multi_vector``.

The class exists so that eval/ablations.py can run parse-then-embed and
vision-native head to head on the same gold set.

Design decisions
----------------
* Model + processor are loaded once per ``model_name`` via an ``lru_cache`` to
  avoid the ~5 GB reload cost when many test configs share the same weights.
* Persistence: page multivectors are ``torch.save``d as one tensor per page
  under ``{index_dir}/pages/``, alongside a ``metadata.json`` mapping
  index-position to (doc_id, page, pdf_source). Chroma isn't used because the
  multivectors are variable-length and Chroma only handles fixed-dim vectors.
* Elements returned from :meth:`ColPaliIndex.search` use ``modality='figure'``
  and stash the rendered page's file path in ``meta['image_path']`` so the
  existing UI/Streamlit provenance rendering just works.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from .parse import Element

DEFAULT_COLPALI_MODEL = os.environ.get("PRISM_COLPALI_MODEL", "vidore/colpali-v1.3")
DEFAULT_RENDER_SCALE = float(os.environ.get("PRISM_COLPALI_RENDER_SCALE", "2.0"))


def is_available() -> bool:
    """Cheap check: returns True iff colpali_engine + pypdfium2 are importable."""
    return find_spec("colpali_engine") is not None and find_spec("pypdfium2") is not None


@lru_cache(maxsize=2)
def _load_model_and_processor(model_name: str) -> tuple[Any, Any, str]:
    if not is_available():
        raise RuntimeError(
            "colpali_engine not installed. Run `pip install colpali-engine` "
            "and re-try. See demo/README.md for the full walkthrough."
        )
    import torch
    from colpali_engine.models import ColPali, ColPaliProcessor
    from colpali_engine.utils.torch_utils import get_torch_device

    device = get_torch_device("auto")
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    model = ColPali.from_pretrained(
        model_name, torch_dtype=dtype, device_map=device
    ).eval()
    processor = ColPaliProcessor.from_pretrained(model_name)
    return model, processor, str(device)


def _render_pdf_pages(pdf_path: Path, *, scale: float) -> list[Any]:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    pages: list[Any] = []
    try:
        for i in range(len(doc)):
            page = doc.get_page(i)
            try:
                bitmap = page.render(scale=scale)
                pages.append(bitmap.to_pil())
            finally:
                page.close()
    finally:
        doc.close()
    return pages


@dataclass
class _PageRef:
    idx: int
    doc_id: str
    page: int
    pdf_source: str
    image_path: str | None = None


class ColPaliIndex:
    """Vision-native page index. Alternative to :class:`HybridIndex`."""

    def __init__(
        self,
        *,
        index_dir: str | Path,
        model_name: str = DEFAULT_COLPALI_MODEL,
        render_scale: float = DEFAULT_RENDER_SCALE,
        batch_size: int = 4,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self.render_scale = render_scale
        self.batch_size = batch_size
        self._page_refs: list[_PageRef] = []
        self._embeddings: list[Any] = []
        if (self.index_dir / "metadata.json").exists():
            self.load()

    def _mem_model(self) -> tuple[Any, Any, str]:
        return _load_model_and_processor(self.model_name)

    def build(
        self,
        pdf_paths: list[Path],
        *,
        crops_dir: Path | None = None,
        force: bool = False,
    ) -> int:
        """Rasterize + encode each PDF page; refuses to overwrite an existing index unless ``force=True``."""
        import torch

        model, processor, device = self._mem_model()
        pages_dir = self.index_dir / "pages"
        existing = list(pages_dir.glob("*.pt")) if pages_dir.exists() else []
        if existing and not force:
            raise FileExistsError(
                f"{self.index_dir} already contains {len(existing)} page tensors. "
                "Pass force=True to rebuild, or delete the directory manually."
            )
        pages_dir.mkdir(parents=True, exist_ok=True)
        for old in existing:
            old.unlink()
        (self.index_dir / "metadata.json").unlink(missing_ok=True)

        self._page_refs = []
        self._embeddings = []
        idx = 0
        for pdf in pdf_paths:
            images = _render_pdf_pages(pdf, scale=self.render_scale)
            doc_stem = pdf.stem
            for start in range(0, len(images), self.batch_size):
                batch = images[start : start + self.batch_size]
                inputs = processor.process_images(batch).to(device)
                with torch.no_grad():
                    embs = model(**inputs)
                for local_i, emb in enumerate(embs):
                    page_no = start + local_i + 1
                    img_path = None
                    if crops_dir is not None:
                        crops_dir.mkdir(parents=True, exist_ok=True)
                        img_path = str(crops_dir / f"{doc_stem}_p{page_no}.png")
                        batch[local_i].save(img_path)
                    ref = _PageRef(
                        idx=idx,
                        doc_id=f"{pdf.name}::page::{page_no}",
                        page=page_no,
                        pdf_source=str(pdf),
                        image_path=img_path,
                    )
                    self._page_refs.append(ref)
                    tensor_path = pages_dir / f"{idx:06d}.pt"
                    torch.save(emb.detach().cpu(), tensor_path)
                    self._embeddings.append(emb.detach().cpu())
                    idx += 1

        self._persist_metadata()
        return len(self._page_refs)

    def _persist_metadata(self) -> None:
        payload = [
            {
                "idx": r.idx,
                "doc_id": r.doc_id,
                "page": r.page,
                "pdf_source": r.pdf_source,
                "image_path": r.image_path,
            }
            for r in self._page_refs
        ]
        (self.index_dir / "metadata.json").write_text(json.dumps(payload, indent=2))

    def load(self) -> int:
        """Rehydrate ``_page_refs`` + ``_embeddings`` from ``index_dir``. Returns count."""
        import torch

        meta_path = self.index_dir / "metadata.json"
        pages_dir = self.index_dir / "pages"
        if not meta_path.exists() or not pages_dir.exists():
            self._page_refs = []
            self._embeddings = []
            return 0
        payload = json.loads(meta_path.read_text())
        self._page_refs = [
            _PageRef(
                idx=row["idx"],
                doc_id=row["doc_id"],
                page=row["page"],
                pdf_source=row["pdf_source"],
                image_path=row.get("image_path"),
            )
            for row in payload
        ]
        self._embeddings = [
            torch.load(pages_dir / f"{r.idx:06d}.pt", map_location="cpu")
            for r in self._page_refs
        ]
        return len(self._page_refs)

    def search(self, query: str, *, k_final: int = 5) -> list[tuple[Element, float]]:
        """Encode ``query``, score against every page multivector, return top ``k_final``."""
        if not self._embeddings:
            return []
        import torch

        model, processor, device = self._mem_model()
        with torch.no_grad():
            q_inputs = processor.process_queries([query]).to(device)
            q_emb = model(**q_inputs)
        stacked = [e.to(device) for e in self._embeddings]
        scores = processor.score_multi_vector(q_emb, stacked)
        row = scores[0].detach().cpu()
        k = min(k_final, row.shape[0])
        top = torch.topk(row, k=k)
        results: list[tuple[Element, float]] = []
        for rank in range(k):
            i = int(top.indices[rank].item())
            ref = self._page_refs[i]
            elem = Element(
                doc_id=ref.doc_id,
                modality="figure",
                text="",
                page=ref.page,
                meta={
                    "pdf_source": ref.pdf_source,
                    "image_path": ref.image_path,
                    "retriever": "colpali",
                },
            )
            results.append((elem, float(top.values[rank].item())))
        return results
