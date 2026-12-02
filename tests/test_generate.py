from __future__ import annotations

import unittest
from dataclasses import replace

from prism.config import PrismConfig
from prism.generate import (
    REFUSAL_TEXT,
    Answer,
    Citation,
    answer,
    build_prompt,
)
from prism.parse import Element


def _text_elem(doc_id: str, text: str, page: int | None = 1) -> Element:
    return Element(doc_id=doc_id, modality="text", text=text, page=page)


def _table_elem(doc_id: str, markdown: str, page: int | None = 2) -> Element:
    return Element(doc_id=doc_id, modality="table", text=markdown, page=page)


def _figure_elem(doc_id: str, caption: str, image_path: str, page: int | None = 3) -> Element:
    return Element(
        doc_id=doc_id,
        modality="figure",
        text=caption,
        page=page,
        meta={"image_path": image_path},
    )


class RefusalTests(unittest.TestCase):
    def test_empty_contexts_refuses(self) -> None:
        result = answer("What was revenue?", [])
        self.assertTrue(result.refused)
        self.assertEqual(result.text, REFUSAL_TEXT)
        self.assertEqual(result.citations, [])

    def test_below_threshold_refuses(self) -> None:
        elem = _text_elem("d::text::0", "unrelated content")
        cfg = replace(PrismConfig(), min_rerank_score=0.5)
        result = answer("What was revenue?", [(elem, 0.01)], config=cfg)
        self.assertTrue(result.refused)
        self.assertEqual(result.text, REFUSAL_TEXT)

    def test_at_threshold_does_not_refuse(self) -> None:
        elem = _text_elem("d::text::0", "revenue was 42")
        cfg = replace(PrismConfig(), min_rerank_score=0.5)
        result = answer("What was revenue?", [(elem, 0.5)], config=cfg)
        self.assertFalse(result.refused)


class CitationTests(unittest.TestCase):
    def test_text_citation_carries_provenance(self) -> None:
        elem = _text_elem("d::text::5", "revenue was 42 million", page=7)
        result = answer("q?", [(elem, 0.8)])
        self.assertEqual(len(result.citations), 1)
        c = result.citations[0]
        self.assertEqual(c.doc_id, "d::text::5")
        self.assertEqual(c.modality, "text")
        self.assertEqual(c.page, 7)
        self.assertIsNone(c.image_path)

    def test_figure_citation_carries_image_path(self) -> None:
        elem = _figure_elem("d::figure::0", "bar chart of revenue", "/crops/f0.png", page=4)
        result = answer("q?", [(elem, 0.7)])
        self.assertEqual(result.citations[0].image_path, "/crops/f0.png")
        self.assertEqual(result.citations[0].modality, "figure")
        self.assertEqual(result.citations[0].page, 4)

    def test_multiple_citations_preserve_order(self) -> None:
        e0 = _text_elem("d::text::0", "alpha", page=1)
        e1 = _text_elem("d::text::1", "beta", page=2)
        e2 = _table_elem("d::table::0", "| c |\n|---|\n| v |", page=3)
        result = answer("q?", [(e0, 0.9), (e1, 0.8), (e2, 0.7)])
        self.assertEqual([c.doc_id for c in result.citations],
                         ["d::text::0", "d::text::1", "d::table::0"])
        self.assertEqual([c.modality for c in result.citations],
                         ["text", "text", "table"])


class PromptTests(unittest.TestCase):
    def test_table_context_adds_table_hint(self) -> None:
        elem = _table_elem("d::table::0", "| col |\n|---|\n| 42 |")
        prompt = build_prompt("q?", [(elem, 0.8)], max_chars=5000)
        self.assertIn("tables in markdown", prompt)

    def test_no_table_context_omits_table_hint(self) -> None:
        elem = _text_elem("d::text::0", "just prose")
        prompt = build_prompt("q?", [(elem, 0.8)], max_chars=5000)
        self.assertNotIn("tables in markdown", prompt)

    def test_prompt_includes_question_and_all_context_ids(self) -> None:
        e0 = _text_elem("d::text::0", "alpha content")
        e1 = _text_elem("d::text::1", "beta content")
        prompt = build_prompt("What is alpha?", [(e0, 0.9), (e1, 0.8)], max_chars=5000)
        self.assertIn("What is alpha?", prompt)
        self.assertIn("d::text::0", prompt)
        self.assertIn("d::text::1", prompt)
        self.assertIn("alpha content", prompt)
        self.assertIn("beta content", prompt)

    def test_context_truncation_respects_max_chars(self) -> None:
        big = _text_elem("d::text::0", "x" * 10_000)
        prompt = build_prompt("q?", [(big, 0.9)], max_chars=500)
        self.assertLess(len(prompt), 1200)
        self.assertIn("…", prompt)


class BackendTests(unittest.TestCase):
    def test_stub_backend_produces_non_empty_answer(self) -> None:
        elem = _text_elem("d::text::0", "revenue was 42 million in Q4")
        result = answer("What was revenue?", [(elem, 0.9)])
        self.assertFalse(result.refused)
        self.assertTrue(result.text)
        self.assertIn("stub-answer", result.text)

    def test_custom_backend_receives_prompt_and_returns_text(self) -> None:
        captured = {}

        def fake_backend(prompt: str) -> str:
            captured["prompt"] = prompt
            return "the answer is 42 [d::text::0]"

        elem = _text_elem("d::text::0", "revenue was 42")
        result = answer("What was revenue?", [(elem, 0.9)], backend=fake_backend)
        self.assertFalse(result.refused)
        self.assertEqual(result.text, "the answer is 42 [d::text::0]")
        self.assertIn("What was revenue?", captured["prompt"])
        self.assertIn("d::text::0", captured["prompt"])

    def test_unknown_backend_raises(self) -> None:
        elem = _text_elem("d::text::0", "revenue was 42")
        cfg = replace(PrismConfig(), generation_backend="does-not-exist")
        with self.assertRaises(ValueError):
            answer("q?", [(elem, 0.9)], config=cfg)


class AnswerContextTests(unittest.TestCase):
    def test_answer_carries_contexts_for_provenance_display(self) -> None:
        e0 = _text_elem("d::text::0", "alpha")
        e1 = _figure_elem("d::figure::0", "chart", "/crops/f0.png")
        contexts = [(e0, 0.9), (e1, 0.6)]
        result = answer("q?", contexts)
        self.assertEqual(len(result.contexts), 2)
        self.assertIs(result.contexts[0][0], e0)
        self.assertIs(result.contexts[1][0], e1)


class OpenAIBackendTests(unittest.TestCase):
    def test_openai_backend_calls_chat_completions(self) -> None:
        import sys
        from types import SimpleNamespace
        import unittest.mock as um
        from prism.generate import _make_openai_backend

        captured: dict = {}

        def fake_create(**kwargs):
            captured.update(kwargs)
            msg = SimpleNamespace(content="license: MIT [paper.pdf::text::6]")
            choice = SimpleNamespace(message=msg)
            return SimpleNamespace(choices=[choice])

        class FakeClient:
            def __init__(self, *a, **kw):
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=fake_create)
                )

        fake_openai_mod = SimpleNamespace(OpenAI=FakeClient)
        with um.patch.dict(sys.modules, {"openai": fake_openai_mod}):
            cfg = replace(
                PrismConfig(), generation_model="gpt-4o-mini", max_answer_tokens=256
            )
            call = _make_openai_backend(cfg)
            out = call("PROMPT")

        self.assertEqual(out, "license: MIT [paper.pdf::text::6]")
        self.assertEqual(captured["model"], "gpt-4o-mini")
        self.assertEqual(captured["max_tokens"], 256)
        self.assertEqual(captured["temperature"], 0.0)
        self.assertEqual(
            captured["messages"], [{"role": "user", "content": "PROMPT"}]
        )

    def test_openai_backend_returns_empty_string_on_none_content(self) -> None:
        import sys
        from types import SimpleNamespace
        import unittest.mock as um
        from prism.generate import _make_openai_backend

        def fake_create(**_):
            msg = SimpleNamespace(content=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        class FakeClient:
            def __init__(self, *a, **kw):
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=fake_create)
                )

        with um.patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=FakeClient)}):
            call = _make_openai_backend(PrismConfig())
            self.assertEqual(call("PROMPT"), "")


class AnthropicBackendTests(unittest.TestCase):
    def test_anthropic_backend_calls_messages_create(self) -> None:
        import sys
        from types import SimpleNamespace
        import unittest.mock as um
        from prism.generate import _make_anthropic_backend

        captured: dict = {}

        def fake_create(**kwargs):
            captured.update(kwargs)
            block0 = SimpleNamespace(text="license: MIT ")
            block1 = SimpleNamespace(text="[paper.pdf::text::6]")
            return SimpleNamespace(content=[block0, block1])

        class FakeClient:
            def __init__(self, *a, **kw):
                self.messages = SimpleNamespace(create=fake_create)

        fake_anthropic_mod = SimpleNamespace(Anthropic=FakeClient)
        with um.patch.dict(sys.modules, {"anthropic": fake_anthropic_mod}):
            cfg = replace(
                PrismConfig(),
                generation_model="claude-3-5-haiku",
                max_answer_tokens=512,
            )
            call = _make_anthropic_backend(cfg)
            out = call("PROMPT")

        self.assertEqual(out, "license: MIT [paper.pdf::text::6]")
        self.assertEqual(captured["model"], "claude-3-5-haiku")
        self.assertEqual(captured["max_tokens"], 512)
        self.assertEqual(
            captured["messages"], [{"role": "user", "content": "PROMPT"}]
        )

    def test_anthropic_backend_ignores_non_text_blocks(self) -> None:
        import sys
        from types import SimpleNamespace
        import unittest.mock as um
        from prism.generate import _make_anthropic_backend

        class NonTextBlock:
            pass

        def fake_create(**_):
            return SimpleNamespace(
                content=[SimpleNamespace(text="hello"), NonTextBlock()]
            )

        class FakeClient:
            def __init__(self, *a, **kw):
                self.messages = SimpleNamespace(create=fake_create)

        with um.patch.dict(
            sys.modules, {"anthropic": SimpleNamespace(Anthropic=FakeClient)}
        ):
            call = _make_anthropic_backend(PrismConfig())
            self.assertEqual(call("PROMPT"), "hello")


class GrokBackendTests(unittest.TestCase):
    def test_grok_backend_uses_xai_base_url_and_key(self) -> None:
        import os
        import sys
        from types import SimpleNamespace
        import unittest.mock as um
        from prism.generate import _make_grok_backend

        captured: dict = {}

        def fake_create(**kwargs):
            captured.update(kwargs)
            msg = SimpleNamespace(content="grok reply")
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        class FakeClient:
            def __init__(self, *, api_key=None, base_url=None):
                captured["api_key"] = api_key
                captured["base_url"] = base_url
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=fake_create)
                )

        with um.patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=FakeClient)}):
            with um.patch.dict(os.environ, {"XAI_API_KEY": "xai-testkey"}):
                cfg = replace(
                    PrismConfig(),
                    generation_model="grok-3-mini",
                    max_answer_tokens=128,
                )
                call = _make_grok_backend(cfg)
                self.assertEqual(call("PROMPT"), "grok reply")

        self.assertEqual(captured["api_key"], "xai-testkey")
        self.assertEqual(captured["base_url"], "https://api.x.ai/v1")
        self.assertEqual(captured["model"], "grok-3-mini")
        self.assertEqual(captured["max_tokens"], 128)
        self.assertEqual(captured["temperature"], 0.0)

    def test_grok_backend_raises_when_model_is_openai_default(self) -> None:
        from prism.generate import _make_grok_backend

        # Default PrismConfig.generation_model is 'gpt-4o-mini' — an OpenAI model
        # accidentally forwarded to xAI would return a confusing 404. Fail loud.
        with self.assertRaises(ValueError) as ctx:
            _make_grok_backend(PrismConfig())
        msg = str(ctx.exception)
        self.assertIn("grok", msg)
        self.assertIn("grok-4-latest", msg)

        with self.assertRaises(ValueError):
            _make_grok_backend(replace(PrismConfig(), generation_model=""))


class GroqBackendTests(unittest.TestCase):
    def test_groq_backend_uses_groq_base_url_and_key(self) -> None:
        import os
        import sys
        from types import SimpleNamespace
        import unittest.mock as um
        from prism.generate import _make_groq_backend

        captured: dict = {}

        def fake_create(**kwargs):
            captured.update(kwargs)
            msg = SimpleNamespace(content="llama reply")
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        class FakeClient:
            def __init__(self, *, api_key=None, base_url=None):
                captured["api_key"] = api_key
                captured["base_url"] = base_url
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=fake_create)
                )

        with um.patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=FakeClient)}):
            with um.patch.dict(os.environ, {"GROQ_API_KEY": "gsk-testkey"}):
                cfg = replace(
                    PrismConfig(),
                    generation_model="llama-3.1-8b-instant",
                    max_answer_tokens=128,
                )
                call = _make_groq_backend(cfg)
                self.assertEqual(call("PROMPT"), "llama reply")

        self.assertEqual(captured["api_key"], "gsk-testkey")
        self.assertEqual(captured["base_url"], "https://api.groq.com/openai/v1")
        self.assertEqual(captured["model"], "llama-3.1-8b-instant")
        self.assertEqual(captured["max_tokens"], 128)
        self.assertEqual(captured["temperature"], 0.0)

    def test_groq_backend_raises_when_model_is_openai_default(self) -> None:
        # PrismConfig.generation_model defaults to 'gpt-4o-mini' (truthy), so a
        # silent `or 'llama-3.3-70b-versatile'` fallback would ship the OpenAI
        # default to Groq and 404. The backend must fail loud instead.
        from prism.generate import _make_groq_backend

        with self.assertRaises(ValueError) as ctx:
            _make_groq_backend(PrismConfig())
        msg = str(ctx.exception)
        self.assertIn("groq", msg)
        self.assertIn("llama-3.3-70b-versatile", msg)

        with self.assertRaises(ValueError):
            _make_groq_backend(replace(PrismConfig(), generation_model=""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
