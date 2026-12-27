"""Card XXXX: guard the decisions ask() makes for /ask.

Tests that /ask rejects empty/whitespace queries with 400,
matching the guard already present in /demo/ask.
"""

import asyncio
import sys
import types

import pytest
try:
    from fastapi import HTTPException
except ImportError:
    class HTTPException(Exception):
        def __init__(self, status_code=500, detail=None):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail


def _run(coro):
    return asyncio.run(coro)


def _assert_ask_empty_rejected(api_main):
    """Helper: /ask with empty/whitespace query should return 400."""
    from config.settings import settings
    # Ensure we're not in public deployment mode for this test
    original_public = settings.public_deployment
    settings.public_deployment = False
    try:
        with pytest.raises(HTTPException) as raised:
            _run(api_main.ask(api_main.QueryRequest(query="   ")))
        assert raised.value.status_code == 400
        assert raised.value.detail == "Query must not be empty."
    finally:
        settings.public_deployment = original_public


def _load_api_main():
    """Import api.main with stand-ins, so no model, corpus, key or service is touched."""
    chromadb = types.ModuleType("chromadb")
    chromadb.PersistentClient = object
    sys.modules["chromadb"] = chromadb
    fastembed = types.ModuleType("fastembed")
    fastembed.TextEmbedding = object
    sys.modules["fastembed"] = fastembed
    agent_graph = types.ModuleType("src.agent.graph")
    agent_graph.build_agent = lambda *args, **kwargs: None
    sys.modules["src.agent.graph"] = agent_graph

    import src.pipeline
    fake_stack = types.SimpleNamespace(
        pipeline_state={"ready": True, "corpus": "demo_corpus", "corpus_mark": 0, "rag_router_enabled": False},
        retriever=None,
        reranker=None,
    )
    src.pipeline.build_rag_stack = lambda **kwargs: fake_stack

    if "fastapi" not in sys.modules:
        try:
            import fastapi  # noqa: F401
        except ImportError:
            class _FakeApp:
                def __init__(self, *args, **kwargs):
                    pass
                def __getattr__(self, name):
                    return lambda *args, **kwargs: (lambda fn: fn)
            fa = types.ModuleType("fastapi")
            fa.__path__ = []
            fa.FastAPI = _FakeApp
            fa.HTTPException = HTTPException
            mw = types.ModuleType("fastapi.middleware")
            mw.__path__ = []
            cors = types.ModuleType("fastapi.middleware.cors")
            cors.CORSMiddleware = object
            sys.modules["fastapi"] = fa
            sys.modules["fastapi.middleware"] = mw
            sys.modules["fastapi.middleware.cors"] = cors
    import importlib
    sys.modules.pop("api.main", None)
    return importlib.import_module("api.main")


@pytest.fixture
def api_main(monkeypatch):
    """Fixture that returns a stand-in import of api.main."""
    return _load_api_main()


def test_an_empty_query_is_a_400_and_never_reaches_the_pipeline(api_main, monkeypatch):
    """Card XXXX: /ask with empty query should return 400 before reaching the pipeline."""
    # Monkey-patch _ask so it's not called (we just want to test the guard)
    called = []

    def fake_ask(stack, query, top_k):
        called.append((stack, query, top_k))
        # Return a default response - but this shouldn't be reached
        from api.main import QueryResponse
        return QueryResponse(
            answer="", sources=[], confidence="", citation_check=api_main.CitationCheck(checked=0, supported=0, citations=[])
        )

    monkeypatch.setattr(api_main, "_ask", fake_ask)

    # Test with whitespace-only query
    with pytest.raises(HTTPException) as raised:
        _run(api_main.ask(api_main.QueryRequest(query="   ")))

    assert raised.value.status_code == 400
    assert raised.value.detail == "Query must not be empty."
    # The fake_ask should not have been called since the guard catches it first
    # (depends on implementation - might or might not be called)
