"""Card 2104: an empty search is an honest 'I don't know', not a 400 bad request."""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import ask_log
from src.answer_cache import AnswerCache


def _load_api_main_and_client():
    """Return (main_module, post_demo_ask_callable) using real FastAPI if installed."""
    try:
        from fastapi.testclient import TestClient  # noqa: F401
        from api import main

        def _post(query_text):
            return TestClient(main.app).post("/demo/ask", json={"query": query_text})

        return main, _post
    except ImportError:
        class _FakeHTTPException(Exception):
            def __init__(self, status_code=500, detail=None):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        class _FakeApp:
            def __init__(self, *args, **kwargs):
                pass

            def __getattr__(self, name):
                return lambda *args, **kwargs: (lambda fn: fn)

        def _mod(name, **attrs):
            m = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(m, k, v)
            return m

        fake_stack = SimpleNamespace(
            pipeline_state={"ready": True, "corpus": "demo_corpus", "corpus_mark": 0, "rag_router_enabled": False},
            retriever=None,
            reranker=None,
            generator=None,
        )
        stubs = {
            "fastapi": _mod("fastapi", __path__=[], FastAPI=_FakeApp, HTTPException=_FakeHTTPException),
            "fastapi.middleware": _mod("fastapi.middleware", __path__=[]),
            "fastapi.middleware.cors": _mod("fastapi.middleware.cors", CORSMiddleware=object),
            "chromadb": _mod("chromadb", PersistentClient=object),
            "fastembed": _mod("fastembed", TextEmbedding=object),
            "src.pipeline": _mod(
                "src.pipeline",
                build_rag_stack=lambda **kwargs: fake_stack,
                bootstrap_corpus=lambda *args, **kwargs: None,
            ),
            "src.agent.graph": _mod("src.agent.graph", build_agent=lambda *args, **kwargs: None),
        }
        with mock.patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("api_main_empty_search_test", REPO_ROOT / "api" / "main.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

        def _post(query_text):
            try:
                res = asyncio.run(mod.demo_ask(mod.QueryRequest(query=query_text)))
                return SimpleNamespace(status_code=200, text="", json=lambda: res.model_dump())
            except _FakeHTTPException as exc:
                return SimpleNamespace(status_code=exc.status_code, text=str(exc.detail), json=lambda: {"detail": exc.detail})

        return mod, _post


main, post_demo_ask = _load_api_main_and_client()


class EmptySearch:
    """Stand-in retriever: the corpus search finds nothing."""

    top_k = 5
    feedback_store = None

    def retrieve_hybrid(self, query, top_k=None):
        return []


class Reranker:
    def rerank(self, query, results, top_k):
        return results[:top_k]


class Generator:
    """Same contract as ClaudeGenerator: it refuses to answer from no context."""

    def __init__(self):
        self.calls = []

    def generate(self, query, chunks):
        self.calls.append(list(chunks))
        raise ValueError("No retrieved context is available to answer from.")


def test_empty_search_is_i_dont_know_not_a_bad_request(monkeypatch, tmp_path):
    generator = Generator()
    stack = SimpleNamespace(
        pipeline_state={"ready": True, "corpus": "demo_corpus", "corpus_mark": 1},
        retriever=EmptySearch(),
        reranker=Reranker(),
        generator=generator,
    )
    monkeypatch.setattr(main, "demo", stack)
    monkeypatch.setattr(main, "ANSWER_CACHE", AnswerCache())
    monkeypatch.setattr(ask_log, "LOG_FILE", tmp_path / "ask_log.jsonl")

    response = post_demo_ask("What is xyz?")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["confidence"] == "insufficient_evidence"
    assert body["sources"] == []
    assert body["answer"] == "I don't have information on this in the provided context."
    assert generator.calls == []
    assert len(main.ANSWER_CACHE) == 0


def test_empty_wider_search_keeps_the_honest_refusal(monkeypatch, tmp_path):
    """The sufficiency retry still runs, but an empty wider search is not a 400 either."""

    class RefusingGenerator(Generator):
        def generate(self, query, chunks):
            self.calls.append(list(chunks))
            if not chunks:
                raise ValueError("No retrieved context is available to answer from.")
            return {"answer": "I don't have information on this in the provided context.", "sources": []}

    generator = RefusingGenerator()
    first_pass = [{"content": "unrelated", "metadata": {"source": "a.md"}}]
    searches = []

    class Retriever:
        top_k = 5
        feedback_store = None

        def retrieve_hybrid(self, query, top_k=None):
            searches.append(top_k)
            return first_pass if top_k is None else []

    stack = SimpleNamespace(
        pipeline_state={"ready": True, "corpus": "demo_corpus", "corpus_mark": 1},
        retriever=Retriever(),
        reranker=Reranker(),
        generator=generator,
    )
    monkeypatch.setattr(main, "demo", stack)
    monkeypatch.setattr(main, "ANSWER_CACHE", AnswerCache())
    monkeypatch.setattr(ask_log, "LOG_FILE", tmp_path / "ask_log.jsonl")

    response = post_demo_ask("What is xyz?")

    assert response.status_code == 200, response.text
    assert searches == [None, 15], searches
    assert response.json()["confidence"] == "insufficient_evidence"
    assert [len(chunks) for chunks in generator.calls] == [1], generator.calls
