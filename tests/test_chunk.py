import unittest

from prism.chunk import chunk_elements
from prism.parse import Element


def _text_elem(text: str, *, page: int = 3, doc_id: str = "doc.pdf::text::0") -> Element:
    return Element(doc_id=doc_id, modality="text", text=text, page=page, meta={})


class ChunkElementsTests(unittest.TestCase):
    def test_short_text_passes_through_unchanged(self):
        e = _text_elem("hello world")
        out = chunk_elements([e], target_tokens=400, overlap_tokens=50)
        self.assertEqual(len(out), 1)
        self.assertIs(out[0], e)

    def test_long_text_splits_with_overlap_and_preserves_page(self):
        long_text = " ".join(f"word{i}" for i in range(1200))
        e = _text_elem(long_text, page=7)
        out = chunk_elements([e], target_tokens=400, overlap_tokens=50)
        self.assertGreater(len(out), 1)
        for i, chunk in enumerate(out):
            self.assertEqual(chunk.modality, "text")
            self.assertEqual(chunk.page, 7)
            self.assertEqual(chunk.doc_id, f"doc.pdf::text::0::chunk::{i}")
            self.assertEqual(chunk.meta["parent_id"], "doc.pdf::text::0")
            self.assertEqual(chunk.meta["chunk_ix"], i)

    def test_table_never_splits(self):
        big_table = "| h |\n|---|\n" + "\n".join(f"| row {i} |" for i in range(2000))
        e = Element(doc_id="d::table::0", modality="table", text=big_table, page=2)
        out = chunk_elements([e], target_tokens=100, overlap_tokens=10)
        self.assertEqual(len(out), 1)
        self.assertIs(out[0], e)

    def test_figure_element_passes_through(self):
        e = Element(
            doc_id="d::figure::0",
            modality="figure",
            text="a captioned figure describing sales trends",
            page=5,
            meta={"image_path": "x.png"},
        )
        out = chunk_elements([e], target_tokens=100, overlap_tokens=10)
        self.assertEqual(len(out), 1)
        self.assertIs(out[0], e)

    def test_overlap_ge_target_raises(self):
        e = _text_elem(" ".join(f"w{i}" for i in range(1000)))
        with self.assertRaises(ValueError):
            chunk_elements([e], target_tokens=10, overlap_tokens=10)

    def test_chunks_cover_the_source_text(self):
        words = [f"w{i}" for i in range(1200)]
        e = _text_elem(" ".join(words))
        out = chunk_elements([e], target_tokens=400, overlap_tokens=50)
        joined = " ".join(c.text for c in out)
        for probe in (words[0], words[500], words[-1]):
            self.assertIn(probe, joined)


if __name__ == "__main__":
    unittest.main()
