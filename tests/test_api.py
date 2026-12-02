from __future__ import annotations

import io
import os
import unittest
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest import mock

try:
    from fastapi.testclient import TestClient
    HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    HAS_FASTAPI = False


@dataclass
class _Elem:
    doc_id: str
    modality: str = "text"
    page: int | None = None
    text: str = ""
    meta: dict = field(default_factory=dict)


class _Citation:
    def __init__(self, doc_id, modality, page=None, image_path=None):
        self.doc_id = doc_id
        self.modality = modality
        self.page = page
        self.image_path = image_path


class _Answer:
    def __init__(self, text, citations, refused, contexts):
        self.text = text
        self.citations = citations
        self.refused = refused
        self.contexts = contexts


class _StubPipeline:
    def __init__(self):
        self.config = mock.MagicMock()
        self.config.collection_name = "prism_test"
        self.config.generation_backend = "stub"
        self.index = SimpleNamespace(_elements=[])
        self.ingest_calls: list = []
        self.ask_calls: list = []
        self.ingest_return = (3, 1)
        self.ask_return = None

    def ingest(self, path, **kwargs):
        self.ingest_calls.append((path, kwargs))
        return self.ingest_return

    def ask(self, question, **kwargs):
        self.ask_calls.append((question, kwargs))
        if self.ask_return is not None:
            return self.ask_return
        elem = _Elem(doc_id="doc.pdf::text::0", modality="text", page=1, text="ctx")
        return _Answer(
            text="answer text",
            citations=[
                _Citation(doc_id="doc.pdf::text::0", modality="text", page=1),
            ],
            refused=False,
            contexts=[(elem, 0.87)],
        )


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        from api.main import app

        self.app = app
        self.pipeline = _StubPipeline()
        self.app.state.pipeline = self.pipeline
        self.app.state.persist_dir = "/tmp/prism_test_chroma"
        self.client = TestClient(self.app)

    def tearDown(self):
        self.app.state.pipeline = None

    def test_health_returns_ok(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["collection"], "prism_test")
        self.assertEqual(body["backend"], "stub")
        self.assertEqual(body["persist_dir"], "/tmp/prism_test_chroma")

    def test_query_returns_answer_with_citations_and_scores(self):
        r = self.client.post("/query", json={"question": "What is X?"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["text"], "answer text")
        self.assertFalse(body["refused"])
        self.assertEqual(len(body["citations"]), 1)
        c = body["citations"][0]
        self.assertEqual(c["doc_id"], "doc.pdf::text::0")
        self.assertEqual(c["modality"], "text")
        self.assertEqual(c["page"], 1)
        self.assertAlmostEqual(c["score"], 0.87)

    def test_query_forwards_k_and_backend(self):
        self.client.post(
            "/query",
            json={
                "question": "Q?",
                "k_final": 7,
                "backend": "openai",
            },
        )
        _, kwargs = self.pipeline.ask_calls[0]
        self.assertEqual(kwargs["k_final"], 7)
        self.assertEqual(kwargs["backend"], "openai")

    def test_query_refusal_passes_through(self):
        self.pipeline.ask_return = _Answer(
            text="I don't have relevant information.",
            citations=[],
            refused=True,
            contexts=[],
        )
        r = self.client.post("/query", json={"question": "Q?"})
        body = r.json()
        self.assertTrue(body["refused"])
        self.assertEqual(body["citations"], [])

    def test_query_rejects_empty_question(self):
        r = self.client.post("/query", json={"question": ""})
        self.assertEqual(r.status_code, 422)

    def test_ingest_processes_pdf(self):
        r = self.client.post(
            "/ingest",
            files={"file": ("report.pdf", io.BytesIO(b"%PDF-1.4 fake"), "application/pdf")},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["filename"], "report.pdf")
        self.assertEqual(body["fresh"], 3)
        self.assertEqual(body["already"], 1)
        self.assertEqual(len(self.pipeline.ingest_calls), 1)

    def test_ingest_rejects_non_pdf(self):
        r = self.client.post(
            "/ingest",
            files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        self.assertEqual(r.status_code, 400)

    def test_query_forwards_new_levers(self):
        self.client.post(
            "/query",
            json={
                "question": "Q?",
                "mode": "dense",
                "rrf_k": 30,
                "use_reranker": False,
            },
        )
        _, kwargs = self.pipeline.ask_calls[0]
        self.assertEqual(kwargs["mode"], "dense")
        self.assertEqual(kwargs["rrf_k"], 30)
        self.assertFalse(kwargs["use_reranker"])

    def test_health_reports_n_indexed(self):
        self.pipeline.index._elements = ["e1", "e2", "e3"]
        r = self.client.get("/health")
        self.assertEqual(r.json()["n_indexed"], 3)

    def test_ingest_requires_token_when_env_set(self):
        with mock.patch.dict(os.environ, {"PRISM_INGEST_TOKEN": "secret123"}):
            r = self.client.post(
                "/ingest",
                files={"file": ("r.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf")},
            )
            self.assertEqual(r.status_code, 401)
            r2 = self.client.post(
                "/ingest",
                files={"file": ("r.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf")},
                headers={"X-Prism-Ingest-Token": "secret123"},
            )
            self.assertEqual(r2.status_code, 200)

    def test_ingest_preserves_uploaded_filename_on_disk(self):
        self.client.post(
            "/ingest",
            files={"file": ("paper.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf")},
        )
        path, _ = self.pipeline.ingest_calls[-1]
        self.assertRegex(path.name, r"^[0-9a-f]{12}_paper\.pdf$")

    def test_ingest_content_hash_prefix_avoids_collision(self):
        self.client.post(
            "/ingest",
            files={"file": ("report.pdf", io.BytesIO(b"%PDF-1.4 alpha"), "application/pdf")},
        )
        self.client.post(
            "/ingest",
            files={"file": ("report.pdf", io.BytesIO(b"%PDF-1.4 beta"), "application/pdf")},
        )
        path_a, _ = self.pipeline.ingest_calls[-2]
        path_b, _ = self.pipeline.ingest_calls[-1]
        self.assertNotEqual(path_a.name, path_b.name)
        self.assertTrue(path_a.name.endswith("_report.pdf"))
        self.assertTrue(path_b.name.endswith("_report.pdf"))


if __name__ == "__main__":
    unittest.main()
