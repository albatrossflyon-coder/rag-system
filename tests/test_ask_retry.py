"""Regression tests for the sufficiency retry in api.main._ask (card 1588 rework).

The RAG router changed only how many search steps the first pass runs. The
retry that happens when the first answer has insufficient evidence is older
behavior and must keep working the same way when the router is off:

  1. The wider search uses 3x the retriever's own top_k, not settings.retrieval_top_k.
  2. The wider rerank is called with the reranker's default cap, not a router cap.
  3. retried and context_used are set as soon as the wider pass is made, even if
     that pass is not better than the first one.
  4. A resolution is recorded only when the wider pass has sufficient confidence.

No model call and no network: _ask is called with a fake stack and
_generate_and_check is patched to return controlled confidence states.
"""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Keep the import cheap and dependency-free, the same way tests/test_router.py does.
if "chromadb" not in sys.modules:
    _chromadb = types.ModuleType("chromadb")
    _chromadb.PersistentClient = lambda *args, **kwargs: None
    sys.modules["chromadb"] = _chromadb
if "fastembed" not in sys.modules:
    _fastembed = types.ModuleType("fastembed")
    _fastembed.TextEmbedding = type("TextEmbedding", (), {})
    sys.modules["fastembed"] = _fastembed

# api/main.py is a FastAPI module. Stub only the web framework pieces it needs
# when they are not installed, so importing _ask does not require a web server.
try:
    import fastapi  # noqa: F401
except ImportError:
    _fastapi = types.ModuleType("fastapi")

    class _FastAPI:
        def __init__(self, *args, **kwargs):
            pass

        def add_middleware(self, *args, **kwargs):
            pass

        def on_event(self, *args, **kwargs):
            return lambda function: function

        def post(self, *args, **kwargs):
            return lambda function: function

        def get(self, *args, **kwargs):
            return lambda function: function

    class _HTTPException(Exception):
        def __init__(self, status_code=500, detail=""):
            self.status_code = status_code
            self.detail = detail
            super().__init__(detail)

    _fastapi.FastAPI = _FastAPI
    _fastapi.HTTPException = _HTTPException
    sys.modules["fastapi"] = _fastapi
    sys.modules["fastapi.middleware"] = types.ModuleType("fastapi.middleware")
    _cors = types.ModuleType("fastapi.middleware.cors")
    _cors.CORSMiddleware = type("CORSMiddleware", (), {})
    sys.modules["fastapi.middleware.cors"] = _cors

try:
    import pydantic  # noqa: F401
except ImportError:
    _pydantic = types.ModuleType("pydantic")

    class _BaseModel:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    _pydantic.BaseModel = _BaseModel
    sys.modules["pydantic"] = _pydantic

import config.settings as settings_module

with mock.patch.object(settings_module.settings, "public_deployment", True), \
        mock.patch("src.pipeline.build_rag_stack", return_value=object()), \
        mock.patch("src.pipeline.bootstrap_corpus", return_value={}):
    import api.main as api_main


class _FakeRetriever:
    def __init__(self, top_k, batches):
        self.top_k = top_k
        self._batches = batches
        self.calls = []
        self.feedback_store = mock.Mock()

    def retrieve_hybrid(self, query, top_k=None):
        self.calls.append((query, top_k))
        return self._batches[len(self.calls) - 1]


class _FakeReranker:
    def __init__(self, batches):
        self._batches = batches
        self.calls = []

    def rerank(self, query, documents, top_k=3):
        self.calls.append({"query": query, "documents": documents, "top_k": top_k})
        return self._batches[len(self.calls) - 1]


class _FakeStack:
    def __init__(self, retriever, reranker):
        self.retriever = retriever
        self.reranker = reranker
        self.pipeline_state = {"ready": True, "rag_router_enabled": False}


class AskRetryTests(unittest.TestCase):
    QUERY = "What is the retry behavior?"

    def _ask(self, narrow_docs, wider_docs, wider_confidence):
        retriever = _FakeRetriever(top_k=7, batches=[narrow_docs, wider_docs])
        reranker = _FakeReranker(batches=[narrow_docs, wider_docs])
        stack = _FakeStack(retriever, reranker)

        def generate_and_check(_stack, _query, reranked):
            if reranked is wider_docs:
                return (
                    {"answer": "wider answer", "sources": ["wider-a.md", "wider-b.md"]},
                    {"checked": 1, "supported": 1, "citations": []},
                    wider_confidence,
                    [],
                )
            return (
                {"answer": "narrow answer", "sources": ["narrow.md"]},
                {"checked": 1, "supported": 1, "citations": []},
                "insufficient_evidence",
                [],
            )

        with mock.patch.object(api_main, "_generate_and_check", side_effect=generate_and_check):
            response = api_main._ask(stack, self.QUERY, top_k=4)
        return response, retriever, reranker

    def test_retry_triples_retriever_top_k_and_uses_default_rerank_cap(self):
        narrow_docs = [{"source": "narrow.md"}]
        wider_docs = [{"source": "wider.md"}]

        response, retriever, reranker = self._ask(
            narrow_docs, wider_docs, wider_confidence="insufficient_evidence"
        )

        self.assertEqual(retriever.calls, [(self.QUERY, None), (self.QUERY, 21)])
        self.assertEqual(len(reranker.calls), 2)
        self.assertEqual(reranker.calls[1]["query"], self.QUERY)
        self.assertEqual(reranker.calls[1]["documents"], wider_docs)
        # No router-specific cap: this is the reranker's own default.
        self.assertEqual(reranker.calls[1]["top_k"], 3)

        # Even a wider pass that stays insufficient is a genuine retry: the
        # clarifying question must be grounded in the wider context.
        self.assertTrue(response.retrieval_retried)
        self.assertEqual(response.action, "clarify")
        self.assertIn("wider.md", response.clarifying_question)

    def test_failed_wider_pass_is_not_recorded_as_a_resolution(self):
        narrow_docs = [{"source": "narrow.md"}]
        wider_docs = [{"source": "wider-a.md"}, {"source": "wider-b.md"}]

        response, retriever, _reranker = self._ask(
            narrow_docs, wider_docs, wider_confidence="insufficient_evidence"
        )

        self.assertTrue(response.retrieval_retried)
        self.assertEqual(response.action, "clarify")
        retriever.feedback_store.record_resolution.assert_not_called()

    def test_sufficient_wider_pass_is_recorded_and_used(self):
        narrow_docs = [{"source": "narrow.md"}]
        wider_docs = [{"source": "wider-a.md"}, {"source": "wider-b.md"}]

        response, retriever, _reranker = self._ask(
            narrow_docs, wider_docs, wider_confidence="high_confidence"
        )

        retriever.feedback_store.record_resolution.assert_called_once_with(
            self.QUERY, ["wider-a.md", "wider-b.md"]
        )
        self.assertTrue(response.retrieval_retried)
        self.assertEqual(response.action, "answer")
        self.assertEqual(response.answer, "wider answer")
        self.assertEqual(response.sources, ["wider-a.md", "wider-b.md"])
        self.assertEqual(response.confidence, "high_confidence")


if __name__ == "__main__":
    unittest.main(verbosity=2)
