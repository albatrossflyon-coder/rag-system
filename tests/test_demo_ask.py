"""Card 2468: name and guard the decisions demo_ask() makes for /demo/ask."""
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
from pydantic import ValidationError


def _run(coro):
    return asyncio.run(coro)


def _answer(main):
    return main.QueryResponse(
        answer="Forty two public jobs are listed.",
        sources=["public-jobs-demo.json"],
        confidence="high_confidence",
        citation_check=main.CitationCheck(checked=0, supported=0, citations=[]),
    )


@pytest.fixture
def api_main(monkeypatch):
    """Import api.main with stand-ins, so no model, corpus, key or service is touched."""
    chromadb = types.ModuleType("chromadb")
    chromadb.PersistentClient = object
    monkeypatch.setitem(sys.modules, "chromadb", chromadb)
    fastembed = types.ModuleType("fastembed")
    fastembed.TextEmbedding = object
    monkeypatch.setitem(sys.modules, "fastembed", fastembed)
    agent_graph = types.ModuleType("src.agent.graph")
    agent_graph.build_agent = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "src.agent.graph", agent_graph)

    import src.pipeline
    fake_stack = types.SimpleNamespace(
        pipeline_state={"ready": True, "corpus": "demo_corpus", "corpus_mark": 0, "rag_router_enabled": False},
        retriever=None,
        reranker=None,
    )
    monkeypatch.setattr(src.pipeline, "build_rag_stack", lambda **kwargs: fake_stack)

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
            monkeypatch.setitem(sys.modules, "fastapi", fa)
            monkeypatch.setitem(sys.modules, "fastapi.middleware", mw)
            monkeypatch.setitem(sys.modules, "fastapi.middleware.cors", cors)
    import importlib
    sys.modules.pop("api.main", None)
    return importlib.import_module("api.main")


def test_normal_request_returns_the_pipeline_answer(api_main, monkeypatch):
    expected = _answer(api_main)
    calls = []

    def fake_ask(stack, query, top_k):
        calls.append((stack, query, top_k))
        return expected

    monkeypatch.setattr(api_main, "_ask", fake_ask)
    request = api_main.QueryRequest(query="How many public jobs are listed?", top_k=3)

    assert _run(api_main.demo_ask(request)) is expected
    assert calls == [(api_main.demo, "How many public jobs are listed?", 3)]


def test_a_missing_query_is_rejected_before_the_pipeline(api_main):
    with pytest.raises(ValidationError):
        api_main.QueryRequest(top_k=3)


def test_a_broken_query_type_is_rejected_before_the_pipeline(api_main):
    with pytest.raises(ValidationError):
        api_main.QueryRequest(query=123)


def test_an_empty_query_is_a_400_and_never_reaches_the_pipeline(api_main, monkeypatch):
    called = []

    def fake_ask(*args):
        called.append(args)
        return _answer(api_main)

    monkeypatch.setattr(api_main, "_ask", fake_ask)

    with pytest.raises(HTTPException) as raised:
        _run(api_main.demo_ask(api_main.QueryRequest(query="   ")))

    assert raised.value.status_code == 400
    assert called == []


def test_a_pipeline_value_error_is_a_400(api_main, monkeypatch):
    def broken_ask(*args):
        raise ValueError("bad question")

    monkeypatch.setattr(api_main, "_ask", broken_ask)

    with pytest.raises(HTTPException) as raised:
        _run(api_main.demo_ask(api_main.QueryRequest(query="What is MCP?")))

    assert (raised.value.status_code, raised.value.detail) == (400, "bad question")


def test_a_pipeline_runtime_error_is_a_503(api_main, monkeypatch):
    def broken_ask(*args):
        raise RuntimeError("model is down")

    monkeypatch.setattr(api_main, "_ask", broken_ask)

    with pytest.raises(HTTPException) as raised:
        _run(api_main.demo_ask(api_main.QueryRequest(query="What is MCP?")))

    assert (raised.value.status_code, raised.value.detail) == (503, "model is down")


def test_an_unexpected_pipeline_error_is_a_500(api_main, monkeypatch):
    def broken_ask(*args):
        raise Exception("unexpected")

    monkeypatch.setattr(api_main, "_ask", broken_ask)

    with pytest.raises(HTTPException) as raised:
        _run(api_main.demo_ask(api_main.QueryRequest(query="What is MCP?")))

    assert (raised.value.status_code, raised.value.detail) == (500, "unexpected")


def test_a_pipeline_http_error_keeps_its_status(api_main, monkeypatch):
    def not_ready(*args):
        raise HTTPException(status_code=503, detail="Corpus not yet indexed.")

    monkeypatch.setattr(api_main, "_ask", not_ready)

    with pytest.raises(HTTPException) as raised:
        _run(api_main.demo_ask(api_main.QueryRequest(query="What is MCP?")))

    assert (raised.value.status_code, raised.value.detail) == (503, "Corpus not yet indexed.")
