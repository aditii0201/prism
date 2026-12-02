"""Layout-aware parsing with Docling: PDF -> modality-tagged elements.

Docling's `DocumentConverter.convert()` returns a `DoclingDocument` that already
separates body text, tables, and pictures. We flatten that into a list of
`Element`s tagged by modality, because Prism is modality-aware: tables and
figures are handled differently downstream (tables kept as structured
markdown; figures sent to a VLM for captioning before indexing).

Verified against the cloned docling source:
  - docling.document_converter.DocumentConverter.convert()  -> ConversionResult
  - result.document.tables    : list[TableItem]
  - result.document.pictures  : list[PictureItem]
  - result.document.export_to_markdown()
  - TableItem.export_to_markdown(doc) / .get_image(doc)
  - PictureItem.get_image(doc)  -> PIL.Image | None

Runs on your machine (first call downloads Docling layout/table models from HF).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Modality = Literal["text", "table", "figure"]


@dataclass
class Element:
    """One parsed unit of a document, tagged by modality."""
    doc_id: str            # unique id, e.g. "report.pdf::table::2"
    modality: Modality
    text: str              # text, table-as-markdown, or (later) figure caption
    page: int | None = None
    meta: dict = field(default_factory=dict)  # e.g. {"image_path": "..."} for figures


def _page_of(item) -> int | None:
    prov = getattr(item, "prov", None) or []
    if not prov:
        return None
    return getattr(prov[0], "page_no", None)


def parse_pdf(
    path: str | Path,
    *,
    export_figure_crops_to: str | Path | None = None,
) -> list[Element]:
    """Parse a PDF into modality-tagged elements.

    Args:
        path: path to the PDF (Docling also accepts URLs).
        export_figure_crops_to: if given, figure images are saved here and the
            filepath is recorded in `element.meta["image_path"]`. Those crops are
            what you later pass to a VLM in caption.py.

    Returns:
        A list of Elements. Figures are returned with `text=""` and an
        `image_path` in meta — they are NOT yet indexable until captioned.
    """
    # Imported here so the module imports cleanly even before docling is installed.
    from docling.document_converter import DocumentConverter

    src = str(path)
    stem = Path(src).name
    doc = DocumentConverter().convert(src).document

    elements: list[Element] = []

    # --- Body text: one element per top-level text item ---
    for i, item in enumerate(getattr(doc, "texts", []) or []):
        txt = (getattr(item, "text", "") or "").strip()
        if txt:
            elements.append(
                Element(
                    doc_id=f"{stem}::text::{i}",
                    modality="text",
                    text=txt,
                    page=_page_of(item),
                )
            )

    # --- Tables: keep as markdown so numbers survive for numeric-exact eval ---
    for i, table in enumerate(getattr(doc, "tables", []) or []):
        try:
            md = table.export_to_markdown(doc)
        except TypeError:  # older/newer signature without the doc arg
            md = table.export_to_markdown()
        md = (md or "").strip()
        if md:
            elements.append(
                Element(
                    doc_id=f"{stem}::table::{i}",
                    modality="table",
                    text=md,
                    page=_page_of(table),
                )
            )

    # --- Figures: export crop now, caption later (caption.py) ---
    if export_figure_crops_to is not None:
        out_dir = Path(export_figure_crops_to)
        out_dir.mkdir(parents=True, exist_ok=True)
    for i, pic in enumerate(getattr(doc, "pictures", []) or []):
        meta: dict = {}
        if export_figure_crops_to is not None:
            img = pic.get_image(doc)
            if img is not None:
                img_path = Path(export_figure_crops_to) / f"{stem}_figure_{i}.png"
                img.save(img_path)
                meta["image_path"] = str(img_path)
        elements.append(
            Element(
                doc_id=f"{stem}::figure::{i}",
                modality="figure",
                text="",            # filled in by caption.py
                page=_page_of(pic),
                meta=meta,
            )
        )

    return elements
