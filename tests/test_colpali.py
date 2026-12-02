from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np


class _FakeTensor:
    def __init__(self, data):
        self._data = np.asarray(data, dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def to(self, _device):
        return self

    def numpy(self):
        return self._data

    def item(self):
        return float(self._data)

    def __iter__(self):
        return iter(_FakeTensor(x) for x in self._data)

    def __getitem__(self, i):
        return _FakeTensor(self._data[i])

    @property
    def shape(self):
        return self._data.shape


class _FakeModel:
    def __init__(self, embeddings_by_batch):
        self._queue = list(embeddings_by_batch)

    def eval(self):
        return self

    def __call__(self, **_inputs):
        return self._queue.pop(0)


class _FakeBatch(dict):
    def to(self, _device):
        return self


class _FakeProcessor:
    def process_images(self, images):
        return _FakeBatch(_kind="images", n=len(images))

    def process_queries(self, queries):
        return _FakeBatch(_kind="queries", n=len(queries))

    def score_multi_vector(self, q_emb, doc_embs):
        scores = [self._score(q_emb, d) for d in doc_embs]
        return _FakeTensor([scores])

    @staticmethod
    def _score(q_emb, d_emb):
        q = q_emb._data.reshape(-1, q_emb._data.shape[-1])[0]
        d = d_emb._data.reshape(-1, d_emb._data.shape[-1])[0]
        return float(np.dot(q, d))


def _install_fake_colpali_engine():
    fake_models = SimpleNamespace(
        ColPali=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel([])),
        ColPaliProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeProcessor()),
    )
    fake_torch_utils = SimpleNamespace(get_torch_device=lambda _: "cpu")
    fake_utils = SimpleNamespace(torch_utils=fake_torch_utils)
    fake_engine = SimpleNamespace(models=fake_models, utils=fake_utils)
    return {
        "colpali_engine": fake_engine,
        "colpali_engine.models": fake_models,
        "colpali_engine.utils": fake_utils,
        "colpali_engine.utils.torch_utils": fake_torch_utils,
    }


class _FakePdfPage:
    def __init__(self, w=64, h=64, colour=(255, 255, 255)):
        self.w, self.h, self.colour = w, h, colour

    def render(self, scale=2.0):
        return _FakeBitmap(self)

    def close(self):
        pass


class _FakeBitmap:
    def __init__(self, page):
        self._page = page

    def to_pil(self):
        from PIL import Image
        return Image.new("RGB", (self._page.w, self._page.h), self._page.colour)


class _FakePdfDocument:
    def __init__(self, *_args, **_kwargs):
        self._pages = [_FakePdfPage(colour=(255, 0, 0)), _FakePdfPage(colour=(0, 255, 0))]

    def __len__(self):
        return len(self._pages)

    def get_page(self, i):
        return self._pages[i]

    def close(self):
        pass


class ColPaliIsAvailableTests(unittest.TestCase):
    def test_returns_false_when_engine_missing(self):
        from prism import colpali
        with mock.patch("prism.colpali.find_spec", return_value=None):
            self.assertFalse(colpali.is_available())

    def test_returns_true_when_both_present(self):
        from prism import colpali
        with mock.patch("prism.colpali.find_spec", return_value=object()):
            self.assertTrue(colpali.is_available())


class ColPaliIndexTests(unittest.TestCase):
    def setUp(self):
        from prism import colpali
        colpali._load_model_and_processor.cache_clear()
        self.tmp = Path(tempfile.mkdtemp(prefix="prism_colpali_"))
        self.fake_pdf = self.tmp / "paper.pdf"
        self.fake_pdf.write_bytes(b"%PDF-1.4 not a real pdf")
        self.fake_modules = _install_fake_colpali_engine()
        self.sys_patch = mock.patch.dict(sys.modules, self.fake_modules)
        self.sys_patch.start()
        self.torch_stub = SimpleNamespace(
            bfloat16="bfloat16",
            float32="float32",
            no_grad=lambda: _DummyCtx(),
            save=lambda obj, path: Path(path).write_bytes(
                json.dumps(obj._data.tolist()).encode()
            ),
            load=lambda path, map_location=None: _FakeTensor(
                json.loads(Path(path).read_bytes().decode())
            ),
            topk=_fake_topk,
        )
        self.torch_module_patch = mock.patch.dict(sys.modules, {"torch": self.torch_stub})
        self.torch_module_patch.start()
        self.pdfium_stub = SimpleNamespace(PdfDocument=_FakePdfDocument)
        self.pdfium_module_patch = mock.patch.dict(sys.modules, {"pypdfium2": self.pdfium_stub})
        self.pdfium_module_patch.start()
        self.avail_patch = mock.patch("prism.colpali.find_spec", return_value=object())
        self.avail_patch.start()

    def tearDown(self):
        self.avail_patch.stop()
        self.pdfium_module_patch.stop()
        self.torch_module_patch.stop()
        self.sys_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _mk_model(self, per_page_vectors):
        emb = _FakeTensor(per_page_vectors)
        return _FakeModel([emb])

    def test_build_writes_metadata_and_page_tensors(self):
        from prism import colpali

        page_vecs = [[[1.0, 0.0]], [[0.0, 1.0]]]
        self.fake_modules["colpali_engine.models"].ColPali.from_pretrained = (
            lambda *a, **k: self._mk_model(page_vecs)
        )
        index_dir = self.tmp / "colpali_index"
        idx = colpali.ColPaliIndex(index_dir=index_dir, batch_size=8)
        n = idx.build([self.fake_pdf])
        self.assertEqual(n, 2)
        meta = json.loads((index_dir / "metadata.json").read_text())
        self.assertEqual(len(meta), 2)
        self.assertEqual(meta[0]["doc_id"], "paper.pdf::page::1")
        self.assertEqual(meta[1]["doc_id"], "paper.pdf::page::2")
        self.assertTrue((index_dir / "pages" / "000000.pt").exists())
        self.assertTrue((index_dir / "pages" / "000001.pt").exists())

    def test_load_rehydrates_from_disk(self):
        from prism import colpali

        page_vecs = [[[1.0, 0.0]], [[0.0, 1.0]]]
        self.fake_modules["colpali_engine.models"].ColPali.from_pretrained = (
            lambda *a, **k: self._mk_model(page_vecs)
        )
        index_dir = self.tmp / "colpali_index"
        idx1 = colpali.ColPaliIndex(index_dir=index_dir)
        idx1.build([self.fake_pdf])
        idx2 = colpali.ColPaliIndex(index_dir=index_dir)
        self.assertEqual(len(idx2._page_refs), 2)
        self.assertEqual(len(idx2._embeddings), 2)

    def test_search_returns_top_k_elements_with_figure_modality(self):
        from prism import colpali

        page_vecs = [[[1.0, 0.0]], [[0.0, 1.0]]]
        query_vec = _FakeTensor([[[0.0, 1.0]]])
        self.fake_modules["colpali_engine.models"].ColPali.from_pretrained = (
            lambda *a, **k: _FakeModel([_FakeTensor(page_vecs), query_vec])
        )
        index_dir = self.tmp / "colpali_index"
        idx = colpali.ColPaliIndex(index_dir=index_dir)
        idx.build([self.fake_pdf])
        results = idx.search("green page please", k_final=2)
        self.assertEqual(len(results), 2)
        top_elem, top_score = results[0]
        self.assertEqual(top_elem.modality, "figure")
        self.assertEqual(top_elem.page, 2)
        self.assertEqual(top_elem.doc_id, "paper.pdf::page::2")
        self.assertGreater(top_score, results[1][1])

    def test_search_returns_empty_on_empty_index(self):
        from prism import colpali

        idx = colpali.ColPaliIndex(index_dir=self.tmp / "empty_index")
        self.assertEqual(idx.search("anything"), [])

    def test_build_refuses_to_overwrite_without_force(self):
        from prism import colpali

        page_vecs = [[[1.0, 0.0]], [[0.0, 1.0]]]
        self.fake_modules["colpali_engine.models"].ColPali.from_pretrained = (
            lambda *a, **k: self._mk_model(page_vecs)
        )
        index_dir = self.tmp / "colpali_index"
        idx = colpali.ColPaliIndex(index_dir=index_dir)
        idx.build([self.fake_pdf])
        idx2 = colpali.ColPaliIndex(index_dir=index_dir)
        with self.assertRaises(FileExistsError):
            idx2.build([self.fake_pdf])
        colpali._load_model_and_processor.cache_clear()
        self.fake_modules["colpali_engine.models"].ColPali.from_pretrained = (
            lambda *a, **k: self._mk_model(page_vecs)
        )
        idx2.build([self.fake_pdf], force=True)


class _DummyCtx:
    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


def _fake_topk(t, k):
    arr = np.asarray(t._data, dtype=np.float32)
    order = np.argsort(-arr)[:k]
    return SimpleNamespace(
        values=_FakeTensor(arr[order].tolist()),
        indices=_FakeTensor(order.astype(np.int64).tolist()),
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
